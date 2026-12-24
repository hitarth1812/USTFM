"""Usage: python plots.py <code dir> <Celeb-DF v2 dir>
New figures for the software article, drawn from per-video result files (no simulated data)."""
import csv,sys; import numpy as np; from pathlib import Path
sys.path.insert(0,sys.argv[1]+"/scripts"); import eval_celebdf as E
H=Path(__file__).resolve().parent
rd=lambda p:{r["video"]:(int(r["is_fake"]),float(r["prob"])) for r in csv.DictReader(open(p,newline=""))}
new=rd(H/"official518_rescored.csv"); old=rd(H/"official518_earlier_code.csv")
sp=E.paper_split(Path(sys.argv[2])); used={v for v,_ in sp["train"]+sp["val"]}
fb={r[0]:int(r[2])+int(r[3]) for r in csv.reader(open(H/"detector_tiers.csv"))}
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman"],"mathtext.fontset":"stix","font.size":8.5,"pdf.fonttype":42,"axes.linewidth":.7})
B,O,G="#2a78d6","#eb6834","#9a9a9a"
# --- fallback: earlier score to v1.0 score, one line per video
fig,ax=plt.subplots(1,2,figsize=(6.2,3.0),sharey=True)
for a,(c,l,col) in zip(ax,((0,"Real videos",B),(1,"Fake videos",O))):
    vs=[v for v in new if fb[v]>0 and new[v][0]==c]; n=0
    for v in vs:
        o,p=old[v][1],new[v][1]; f=(o>.5)!=(p>.5); n+=f
        a.plot([0,1],[o,p],c=col if f else G,lw=1.5 if f else .7,alpha=1 if f else .6,marker="o",ms=4 if f else 2.2,mec="white",mew=.4,zorder=3 if f else 2,clip_on=False)
    a.axhline(.5,color="#777",lw=.8,ls=(0,(4,3))); a.set_title(f"{l}: {n} of {len(vs)} decisions changed",fontsize=8.5,loc="left"); print(l,len(vs),n)
    a.set_xticks([0,1],["Earlier code","Version 1.0"]); a.set_xlim(-.12,1.12); a.set_ylim(-.02,1.02); a.spines[["top","right"]].set_visible(False); a.tick_params(length=2)
ax[0].set_ylabel("Predicted probability of fake"); ax[0].text(1.11,.515,"threshold",ha="right",fontsize=7.5,color="#555")
fig.tight_layout(pad=.4,w_pad=2); fig.savefig(H.parent/"fallback_shift.pdf")
# --- error rates against threshold on the 347 unseen videos
u=[v for v in new if v not in used]; y=np.array([new[v][0] for v in u]); p=np.array([new[v][1] for v in u]); t=np.linspace(0,1,1001)
fp=np.array([(p[y==0]>x).mean() for x in t])*100; fn=np.array([(p[y==1]<=x).mean() for x in t])*100
fig,a=plt.subplots(figsize=(4.3,2.5)); a.step(t,fp,c=B,lw=1.8,where="post"); a.step(t,fn,c=O,lw=1.8,where="post")
a.axvline(.5,color="#777",lw=.8,ls=(0,(4,3))); a.text(.51,28.5,"default 0.5",fontsize=7.5,color="#555",va="top")
for q,c in((fp,B),(fn,O)): a.plot(.5,q[500],"o",c=c,ms=5,mec="white",mew=.8); print("at .5",q[500])
a.text(.03,12.3,"Real videos flagged as fake",color="#222",fontsize=8); a.text(.835,15.2,"Fake videos missed",color="#222",fontsize=8,ha="right")
a.set_ylim(0,30); a.set_xlim(0,1); a.set_xlabel("Decision threshold"); a.set_ylabel("Videos misclassified (%)"); a.spines[["top","right"]].set_visible(False); a.tick_params(length=2); fig.tight_layout(pad=.4)
fig.savefig(H.parent/"threshold_errors.pdf")
for x in(.1,.2,.3,.5,.6,.7,.8,.9,.95): i=int(x*1000); print(x,round(fp[i],1),round(fn[i],1))
g={}
for v in new: d=v.split("/")[0]; g.setdefault(d,[0,0]); g[d][0]+=fb[v]>0; g[d][1]+=1
print(g)
