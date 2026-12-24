"""Score the unseen official videos after degrading the sampled frames. Resumes from its CSV.
Frame extraction runs in CPU workers; all degraded copies of several videos share one forward pass.
Usage: python robustness.py <code dir> <checkpoint> <Celeb-DF v2 dir> <out.csv> [videos per batch] [workers] [limit] [conditions]"""
import sys, csv, zlib
from pathlib import Path
code, ckpt, data, out = sys.argv[1:5]; per, workers, lim = [int(x) for x in (sys.argv[5:8] + ["4", "5", "0"][len(sys.argv[5:8]):])]
sys.path[:0] = [code, code + "/scripts"]
import cv2, torch, numpy as np, eval_celebdf as E
from inference import InferencePipeline
def jpeg(q): return lambda f, r: cv2.imdecode(cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)[..., ::-1].copy()  # frames are RGB
def res(s):
    def g(f, r):
        h, w = f.shape[:2]; return cv2.resize(cv2.resize(f, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    return g
def blur(s): return lambda f, r: cv2.GaussianBlur(f, (0, 0), s)
def noise(s): return lambda f, r: np.clip(f + r.normal(0, s, f.shape), 0, 255).astype(np.uint8)
def dark(a): return lambda f, r: (f * a).astype(np.uint8)
COND = {"none": lambda f, r: f, "jpeg90": jpeg(90), "jpeg75": jpeg(75), "jpeg50": jpeg(50), "jpeg20": jpeg(20), "half": res(.5), "quarter": res(.25), "blur1": blur(1), "blur2": blur(2), "noise2": noise(2), "noise5": noise(5), "noise10": noise(10), "dark50": dark(.5)}
if len(sys.argv) > 8: COND = {c: COND[c] for c in sys.argv[8].split(",")}
KEYS = ("FF", "PE", "OF")
def start():
    global pre
    from model_def import USTFMConfig, TemporalSampler, FacialRoIExtractor
    torch.set_num_threads(1); pre = InferencePipeline.__new__(InferencePipeline); pre.device = "cpu"
    pre.config = USTFMConfig(pretrained_backbones=False); pre.sampler = TemporalSampler(pre.config); pre.roi_extractor = FacialRoIExtractor(pre.config)
    assert pre.roi_extractor.landmarker is not None
def prepare(item):
    v, y = item; fr = pre.sampler.sample_frames(str(Path(data) / v)); xs = []
    for c, g in COND.items():
        r = np.random.default_rng(zlib.crc32((v + c).encode())); xs.append(pre._preprocess([g(f, r) for f in fr]))
    return v, y, *({q: torch.cat([x[z][q] for x in xs]).numpy() for q in KEYS} for z in (0, 1))
if __name__ == "__main__":
    import multiprocessing as mp
    items = E.load_items(Path(data), "unseen347"); items = items[:lim] if lim else items
    done = {r[0] for r in csv.reader(open(out))} if Path(out).exists() else set(); items = [i for i in items if i[0] not in done]
    pipe = InferencePipeline(ckpt); names = list(COND)
    with mp.get_context("spawn").Pool(workers, start) as pool, open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        for b in range(0, len(items), per * 2):
            buf = []; todo = items[b:b + per * 2]
            for n, x in enumerate(pool.imap(prepare, todo), 1):
                buf.append(x)
                if len(buf) < per and n < len(todo): continue
                R, M = ({q: torch.cat([torch.from_numpy(x[z][q]) for x in buf]).to(pipe.device) for q in KEYS} for z in (2, 3))
                with torch.no_grad():                          # full precision, as in InferencePipeline
                    p = torch.sigmoid(pipe.model(R, M)).float().cpu().view(len(buf), len(names)).tolist()
                for (v, y, _, m), ps in zip(buf, p):    # last column: frames without located eyes and mouth
                    for i, c in enumerate(names): w.writerow([v, y, c, round(ps[i], 4), int(m["PE"][i].sum())])
                fh.flush(); buf = []
