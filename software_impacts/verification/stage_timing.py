"""Time per processing stage. Usage: python stage_timing.py <code dir> <checkpoint> <Celeb-DF v2 dir> <cuda|cpu> <videos> <out.json>"""
import sys, time, json, random
from pathlib import Path
code, ckpt, data, dev, n, out = sys.argv[1:7]; sys.path.insert(0, code)
import numpy as np, torch
from inference import InferencePipeline
root = Path(data); rng = random.Random(0); per = int(n) // 2
real = sorted(root.glob("Celeb-real/*.mp4")) + sorted(root.glob("YouTube-real/*.mp4")); fake = sorted(root.glob("Celeb-synthesis/*.mp4"))
vids = [str(v) for v in rng.sample(real, per) + rng.sample(fake, per)]; rng.shuffle(vids)
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
t = time.perf_counter(); pipe = InferencePipeline(ckpt, device=dev); sync(); load = time.perf_counter() - t
pipe.predict_video(vids[0]); rows = []
if dev == "cuda": torch.cuda.reset_peak_memory_stats()
def forward(r, m):
    with torch.no_grad(): return torch.sigmoid(pipe.model(r, m))
for v in vids:
    a = time.perf_counter(); fr = pipe.sampler.sample_frames(v)
    b = time.perf_counter(); [pipe.roi_extractor.extract_regions(f) for f in fr]
    c = time.perf_counter(); r, m = pipe._preprocess(fr); sync()          # extraction again + normalisation + transfer
    d = time.perf_counter(); forward(r, m); sync(); e = time.perf_counter()
    x = c - b; rows.append([b - a, x, max(d - c - x, 0), e - d])
q = np.array(rows); tot = q.sum(1); f = lambda x: [round(float(z), 3) for z in np.percentile(x, [50, 25, 75])]
res = {"device": dev, "videos": len(vids), "load_s": round(load, 2), "median_iqr": {k: f(q[:, i]) for i, k in enumerate(["sampling", "regions", "normalise", "network"])}, "total": f(tot), "rows": rows}
if dev == "cuda":
    res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2); res["batch"] = {}
    for B in (1, 2, 4, 8):
        rb = {k: x.repeat(B, 1, 1, 1, 1) for k, x in r.items()}; mb = {k: x.repeat(B, 1) for k, x in m.items()}
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); forward(rb, mb); ts = []
        for _ in range(7): sync(); s = time.perf_counter(); forward(rb, mb); sync(); ts.append(time.perf_counter() - s)
        res["batch"][B] = [round(float(np.median(ts)), 3), round(torch.cuda.max_memory_allocated() / 1e9, 2)]
json.dump(res, open(out, "w")); print({k: v for k, v in res.items() if k != "rows"})
