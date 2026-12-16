"""Controlled review ablation. DESIGN FIXED BEFORE ANY RESULT (2026-11-24):
 arms: reviewed = 86 frames drawn from the 107 human-approved trainable arm frames;
       unreviewed = 86 drawn from all 140 SAM3-passed trainable ones. One draw per seed (0..4).
 Everything else is the fixed real-round batch (teacher = original LOCO model).
 Primary: arm AP50, 95% paired-bootstrap CI per seed. Secondary: arm false positives on LOCO val @0.5.
 Benefit only if significant in the same direction in >=4 of 5 seeds. All results are reported."""
import os,sys,json,random,shutil
R=os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P=R+"/dataset/pipeline"; sys.path.insert(0,P); os.chdir(P)
import db, pseudo_labels as pl, copy_paste_augment as cp, build_training_batch as bt, run_finetune as rf
from promote_if_better import compare_with_production, evaluate_model, LOCO_VAL_PATHS
from two_model_gate import predict_raw
W=os.path.expanduser("~/claude_review_ctrl"); os.makedirs(W,exist_ok=True)
rf.YOLO_RUNS_DIR=W+"/runs"; LOCO=rf.BASELINE; pl.PRODUCTION_WEIGHTS=LOCO
REAL=P+"/training_batches/pipeline_finetune_20261102_122735"; OUT=W+"/results.json"
ARM_L=P+"/kuka_review_ablation/sam3_approved/robotic_arm"; AP=P+"/approved_pending_training/"
reg=db.load_class_registry(); names=[c["name"] for c in reg]; ai=db.class_by_name("robotic_arm",reg)["class_idx"]
loco_idx={c["class_idx"] for c in db.loco_classes(reg)}; loco_n=[c["name"] for c in db.loco_classes(reg)]
res=json.load(open(OUT)) if os.path.exists(OUT) else {"design":__doc__,"fp":{},"runs":[],"cmp":[]}
def save(): json.dump(res,open(OUT,"w"),indent=1)
def fp(w):
    paths=[os.path.join(db.DATASET_ROOT,l.strip().lstrip("/")) for l in open(LOCO_VAL_PATHS) if l.strip()]
    d=predict_raw(w,paths,conf=0.5); n=[int(sum(int(c)==ai for c in d[p][2])) for p in paths]
    return {"images":len(paths),"fp_images":sum(x>0 for x in n),"fp_boxes":sum(n)}
test=bt.pipeline_test_files(reg); stem=lambda f: os.path.splitext(f)[0]
pool=sorted(stem(f) for f in os.listdir(ARM_L+"/images") if f not in test)
appr=sorted(s for s in (stem(f) for f in os.listdir(AP+"robotic_arm/images")) if s in set(pool))
print("pool",len(pool),"approved",len(appr),flush=True); assert len(pool)==140 and len(appr)==107
iwa={stem(f) for f in os.listdir(AP+"iw_hub/images")}
iw=sorted(s for s in iwa if os.path.lexists(f"{REAL}/images/train/{s}.jpg"))
def build(arm,seed):
    sel=sorted(random.Random(1000+seed).sample(appr if arm=="reviewed" else pool,86))
    b=f"{W}/batches/{arm}_s{seed}"; shutil.rmtree(b,ignore_errors=True)
    for sp in ("train","val"):
        os.makedirs(f"{b}/images/{sp}"); os.makedirs(f"{b}/labels/{sp}")
        for f in os.listdir(f"{REAL}/images/{sp}"):
            if f.startswith(("capture_","synth_")): continue
            os.symlink(os.path.realpath(f"{REAL}/images/{sp}/{f}"),f"{b}/images/{sp}/{f}")
            shutil.copy(os.path.realpath(f"{REAL}/labels/{sp}/{stem(f)}.txt"),f"{b}/labels/{sp}/{stem(f)}.txt")
    src={s:(f"{AP}iw_hub/images/{s}.jpg" if s in iwa else f"{ARM_L}/images/{s}.jpg") for s in set(iw)|set(sel)}
    src={s:os.path.realpath(p) for s,p in src.items()}
    t=pl.production_boxes(sorted(src.values()),loco_idx)
    for s,p in src.items():
        own=[]
        if s in iwa: own+=cp._read_yolo_labels(f"{AP}iw_hub/labels/{s}.txt")
        if s in sel: own+=cp._read_yolo_labels(f"{ARM_L}/labels/{s}.txt")
        os.symlink(p,f"{b}/images/train/{s}.jpg"); cp._write_yolo_labels(f"{b}/labels/train/{s}.txt",pl.add_without_overlap(own,t[p]))
    n={c:cp.augment(b,c,bt.COPY_PASTE_PER_SOURCE,seed=0) for c in ("iw_hub","robotic_arm")}
    bt.assert_no_test_leak(b)
    open(b+"/data.yaml","w").write(f"path: {b}\ntrain: images/train\nval: images/val\nnames: {json.dumps({c['class_idx']:c['name'] for c in reg})}\n")
    return b+"/data.yaml",{"sel":len(sel),"rejected_in_sel":len([s for s in sel if s not in set(appr)]),"iw":len(iw),"copy_paste":n,"train":len(os.listdir(b+"/images/train"))}
if "--check" in sys.argv:
    for a in ("reviewed","unreviewed"): print(a,build(a,0)[1],flush=True)
    sys.exit()
for a in ("human","sam3"):
    for s in range(3):
        k=f"ablation_review_{a}_s{s}"
        if k not in res["fp"]: res["fp"][k]=fp(f"{R}/runs/detect/yolo_runs/{k}/weights/last.pt"); save(); print("FP",k,res["fp"][k],flush=True)
for s in range(5):
    w={}
    for a in ("reviewed","unreviewed"):
        k=f"{a}_s{s}"; w[a]=f"{W}/runs/{k}/weights/last.pt"
        if any(r["k"]==k for r in res["runs"]): continue
        y,m=build(a,s); rf.finetune(y,k,batch=8,seed=s,patience=0)
        c,pr,ci=compare_with_production(w[a],LOCO,reg,names,set(loco_n),db.DATASET_ROOT)
        res["runs"].append({"k":k,"arm":a,"seed":s,"manifest":m,"scores":c,"ci_vs_loco":{n:list(v) for n,v in ci.items()},"fp":fp(w[a])}); save(); print("RUN",json.dumps(res["runs"][-1]),flush=True)
    if not any(c["seed"]==s for c in res["cmp"]):
        u,h,ci=compare_with_production(w["reviewed"],w["unreviewed"],reg,names,set(names),db.DATASET_ROOT)
        res["cmp"].append({"seed":s,"reviewed":u,"unreviewed":h,"ci_reviewed_minus_unreviewed":{n:list(v) for n,v in ci.items()}}); save(); print("CMP",s,ci,flush=True)
print("CTRL DONE",flush=True)
