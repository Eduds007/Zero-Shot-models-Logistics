"""Gate study (design fixed 2026-11-26; operationalisation fixed 2026-12-02 before computing).
Decide on LOCO val warehouse 1 (subset-1), check on warehouse 4 (subset-4). Reference = base detector.
Truth on W4: a model 'regressed' at delta if any LOCO class has point-estimate AP50 diff (cand-base) < -delta
(secondary: W4 95% CI entirely below -delta).
G0: fail if any class CI(W1) entirely below -0.01 (current rule).  G1(delta): pass only if every class CI(W1) lower bound > -delta.
G2(delta): per batch (seeds pooled), bootstrap over images and seeds; non-inferiority rule on the seed mean; also G0-style.
G3: new-class floor 0.10 per test set instead of pooled test sets."""
import os,sys,json,glob,copy,numpy as np
from multiprocessing import Pool
P=os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"); sys.path.insert(0,P)
from two_model_gate import PerImageMatches
W=os.path.expanduser("~/claude_review_ctrl"); PD=W+"/preds"; NB=1000
gt=json.load(open(PD+"/gt_loco.json"))
CATS=[c["id"] for c in gt["categories"]]; CN={c["id"]:c["name"] for c in gt["categories"]}
def sub(tag):
    ims=[i for i in gt["images"] if f"/{tag}/" in i["path"]]; ids={i["id"] for i in ims}
    return {"images":ims,"annotations":[a for a in gt["annotations"] if a["image_id"] in ids],"categories":gt["categories"]},ids
G={"W1":sub("subset-1"),"W4":sub("subset-4")}
names=sorted(os.path.basename(f)[:-5] for f in glob.glob(PD+"/*.json") if not os.path.basename(f).startswith("gt_"))
def matches(name):
    r=json.load(open(f"{PD}/{name}.json"))["loco"]; out={}
    for w,(g,ids) in G.items():
        out[w]=PerImageMatches(g,[d for d in r if d["image_id"] in ids])
    return out
def boot_w(n,seed):
    rng=np.random.default_rng(seed); return [np.bincount(rng.integers(0,n,n),minlength=n).astype(float) for _ in range(NB)]
BW={w:boot_w(len(G[w][1]),0) for w in G}
def per_model(name):
    m=matches(name); res={}
    for w in G:
        res[w]={"ap":{CN[c]:m[w].ap50(c) for c in CATS},"boot":{CN[c]:[m[w].ap50(c,b) for b in BW[w]] for c in CATS}}
    return name,res
if __name__=="__main__":
    with Pool(20) as p: R=dict(p.map(per_model,names))
    base=R["base"]; L=[CN[c] for c in CATS]
    def diff(n,w,c): return R[n][w]["ap"][c]-base[w]["ap"][c]
    def ci(n,w,c):
        d=np.array(R[n][w]["boot"][c])-np.array(base[w]["boot"][c]); return np.nanpercentile(d,[2.5,97.5])
    out={"design":__doc__,"models":{}}
    for n in names:
        if n=="base": continue
        out["models"][n]={w:{c:{"d":diff(n,w,c),"ci":list(ci(n,w,c))} for c in L} for w in G}
    groups={}
    for n in out["models"]: groups.setdefault(n.rsplit("_s",1)[0],[]).append(n)
    rng=np.random.default_rng(1); out["groups"]={}
    for g,ms in groups.items():
        e={}
        for w in G:
            e[w]={}
            for c in L:
                A=np.array([R[n][w]["boot"][c] for n in ms])-np.array(base[w]["boot"][c])  # seeds x NB (same image draws)
                pick=rng.integers(0,len(ms),(NB,len(ms)))
                pooled=A[pick,np.arange(NB)[:,None]].mean(1)
                e[w][c]={"d":float(np.mean([diff(n,w,c) for n in ms])),"ci":list(np.nanpercentile(pooled,[2.5,97.5]))}
        out["groups"][g]={"members":ms,**e}
    # G3: new-class floor pooled vs per test set
    from pycocotools.coco import COCO
    import promote_if_better as pb
    gts={k:json.load(open(f"{PD}/gt_{k}.json")) for k in ("iw_hub","iw_hub_roboflow","robotic_arm")}
    def pooled_gt(a,b):
        m={"images":[],"annotations":[],"categories":a["categories"]}
        for g in (a,b):
            io=1000000*(g is b); ao=1000000*(g is b)
            m["images"]+= [{**i,"id":i["id"]+io} for i in g["images"]]
            m["annotations"]+=[{**x,"id":x["id"]+ao,"image_id":x["image_id"]+io} for x in g["annotations"]]
        return m,io
    pg,off=pooled_gt(gts["iw_hub"],gts["iw_hub_roboflow"]); out["g3"]={}
    for n in names:
        r=json.load(open(f"{PD}/{n}.json"))
        if "iw_hub" not in r: continue
        a=pb.ap50_per_category(gts["iw_hub"],r["iw_hub"]).get(0,0); b=pb.ap50_per_category(gts["iw_hub_roboflow"],r["iw_hub_roboflow"]).get(0,0)
        pr=[{**d,"image_id":d["image_id"]} for d in r["iw_hub"]]+[{**d,"image_id":d["image_id"]+1000000} for d in r["iw_hub_roboflow"]]
        p=pb.ap50_per_category(pg,pr).get(0,0)
        e={"lab":a,"roboflow":b,"pooled":p}
        if "robotic_arm" in r: e["arm"]=pb.ap50_per_category(gts["robotic_arm"],r["robotic_arm"]).get(0,0)
        out["g3"][n]=e
    json.dump(out,open(W+"/gate_study.json","w"),indent=1); print("GATE DONE")
