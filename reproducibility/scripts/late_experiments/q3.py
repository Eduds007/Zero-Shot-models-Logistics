"""DESIGN FIXED 2026-11-26 BEFORE RESULTS.
ITEM 4 (oracle redo): base = recipe-g batch (baselines) without frames of held-out capture days.
 Its 1259 pseudo-labelled LOCO train images get: H hybrid pseudo-labels (as built), F full human labels,
 T human labels thinned at random per class to H's box count (one draw per seed). 3 seeds each, batch 8, 30 ep, last.pt.
 Source matters if T vs H CI excludes 0 in the same direction in >=2/3 seeds for a class; amount matters likewise for F vs T.
ITEM 1 (gate study): store raw predictions (conf 0.001) of all existing candidate models on the LOCO val split
 and on the new-class test sets, for an offline comparison of gate variants decided on warehouse 1 and checked on warehouse 4.
 delta in {0.01,0.02,0.03}. All results reported."""
import os,sys,json,random,shutil,glob
R=os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P=R+"/dataset/pipeline"; sys.path.insert(0,P); os.chdir(P)
W=os.path.expanduser("~/claude_review_ctrl"); OUT=W+"/results3.json"
import db, run_finetune as rf, promote_if_better as pb, build_training_batch as bt
from copy_paste_augment import _read_yolo_labels,_write_yolo_labels
rf.YOLO_RUNS_DIR=W+"/runs"; reg=db.load_class_registry(); loco_n=[c["name"] for c in db.loco_classes(reg)]
res=json.load(open(OUT)) if os.path.exists(OUT) else {"design":__doc__,"item4":{"runs":[],"cmp":[]}}
def save(): json.dump(res,open(OUT,"w"),indent=1)
G=P+"/baseline_batches/g_loco_train_pseudo"; held=db.held_out_capture_days(reg)
def base_files():
    out=[];pseudo=[]
    for sp in ("train","val"):
        for f in sorted(os.listdir(f"{G}/images/{sp}")):
            nm=f.removeprefix("env_")
            if db.capture_day(nm) in held: continue
            lp=f"{G}/labels/{sp}/{os.path.splitext(f)[0]}.txt"
            out.append((sp,f,lp))
            if sp=="train" and not f.startswith(("capture_","env_","synth_")) and not os.path.islink(lp): pseudo.append(f)
    return out,pseudo
files,pseudo=base_files(); print("files",len(files),"pseudo",len(pseudo),flush=True); assert len(pseudo)==1259
hum={f:_read_yolo_labels(f"{bt.LOCO_SRC}/labels/train/{os.path.splitext(f)[0]}.txt") for f in pseudo}
hyb={f:_read_yolo_labels(f"{G}/labels/train/{os.path.splitext(f)[0]}.txt") for f in pseudo}
want={}
for f in pseudo:
    for b in hyb[f]: want[b[0]]=want.get(b[0],0)+1
res["item4"]["boxes"]={"hybrid":want,"human":{c:sum(b[0]==c for f in pseudo for b in hum[f]) for c in want}}
def build(arm,seed):
    b=f"{W}/batches/i4_{arm}_s{seed}"; shutil.rmtree(b,ignore_errors=True)
    for sp in ("train","val"): os.makedirs(f"{b}/images/{sp}"); os.makedirs(f"{b}/labels/{sp}")
    lab=None
    if arm=="T":
        rnd=random.Random(700+seed); lab={f:[] for f in pseudo}
        for c,k in want.items():
            al=[(f,x) for f in pseudo for x in hum[f] if x[0]==c]
            for f,x in rnd.sample(al,min(k,len(al))): lab[f].append(x)
    for sp,f,lp in files:
        os.symlink(os.path.realpath(f"{G}/images/{sp}/{f}"),f"{b}/images/{sp}/{f}")
        if sp=="train" and f in hyb and arm!="H": _write_yolo_labels(f"{b}/labels/{sp}/{os.path.splitext(f)[0]}.txt",hum[f] if arm=="F" else lab[f])
        else: shutil.copy(os.path.realpath(lp),f"{b}/labels/{sp}/{os.path.splitext(f)[0]}.txt")
    bt.assert_no_test_leak(b)
    open(b+"/data.yaml","w").write(f"path: {b}\ntrain: images/train\nval: images/val\nnames: {json.dumps({c['class_idx']:c['name'] for c in reg if c['name'] in loco_n+['iw_hub']})}\n")
    return b+"/data.yaml"
for s in range(3):
    for arm in ("H","F","T"):
        k=f"i4_{arm}_s{s}"
        if any(r["k"]==k for r in res["item4"]["runs"]): continue
        rf.finetune(build(arm,s),k,batch=8,seed=s,patience=0)
        sc=pb.evaluate_model(f"{W}/runs/{k}/weights/last.pt",reg,loco_n,db.DATASET_ROOT)
        res["item4"]["runs"].append({"k":k,"arm":arm,"seed":s,"scores":sc}); save(); print("I4",k,sc,flush=True)
    w=lambda a:f"{W}/runs/i4_{a}_s{s}/weights/last.pt"
    for a,bb in (("T","H"),("F","T"),("F","H")):
        if any(c["seed"]==s and c["pair"]==a+"-"+bb for c in res["item4"]["cmp"]): continue
        c,p,ci=pb.compare_with_production(w(a),w(bb),reg,loco_n,set(loco_n),db.DATASET_ROOT)
        res["item4"]["cmp"].append({"seed":s,"pair":a+"-"+bb,"ci":{n:list(v) for n,v in ci.items()}}); save(); print("CMP",s,a,bb,ci,flush=True)
# ITEM 1: predictions
from promote_if_better import predict_yolo
os.makedirs(W+"/preds",exist_ok=True)
Y=R+"/runs/detect/yolo_runs/"
models={"base":Y+"loco_full_v3/weights/best.pt"}
for v in "abcdefgh":
    for s in range(3):
        d=glob.glob(Y+f"baseline_{v}_*_s{s}/weights/last.pt")
        if d: models[f"recipe_{v}_s{s}"]=d[0]
for s in range(3): models[f"real_s{s}"]=Y+f"pipeline_finetune_20261102_122735_s{s}/weights/last.pt"
for s in range(3,10): models[f"real_s{s}"]=W+f"/runs/real_s{s}/weights/last.pt"
for a in ("reviewed","unreviewed"):
    for s in range(5): models[f"{a}_s{s}"]=W+f"/runs/{a}_s{s}/weights/last.pt"
for a in ("H","F","T"):
    for s in range(3): models[f"i4_{a}_s{s}"]=W+f"/runs/i4_{a}_s{s}/weights/last.pt"
for s in range(3): models[f"kuka_s{s}"]=Y+f"kuka_arm_g_s{s}/weights/last.pt"
for a in ("human","sam3"):
    for s in range(3): models[f"abl_{a}_s{s}"]=Y+f"ablation_review_{a}_s{s}/weights/last.pt"
with open(bt.LOCO_VAL_PATHS) as fh: vp=[l.strip() for l in fh if l.strip()]
import eval_loco; gt=eval_loco.build_gt_subset(pb.LOCO_ANNOTATIONS,vp)
for img in gt["images"]: img["path"]=os.path.join(db.DATASET_ROOT,img["path"].lstrip("/"))
json.dump(gt,open(W+"/preds/gt_loco.json","w"))
cid={c["name"]:c["id"] for c in gt["categories"]}; lidx={c["class_idx"]:cid[c["name"]] for c in db.loco_classes(reg)}
sets={}
for c in db.pipeline_classes(reg):
    for rel in c.get("test_sets",[]):
        d=os.path.join(db.PROJECT_ROOT,rel); n=os.path.basename(rel)
        sets[n]=(c["class_idx"],pb.yolo_dir_to_coco_gt(d+"/images",d+"/labels",0,c["name"])); json.dump(sets[n][1],open(f"{W}/preds/gt_{n}.json","w"))
from ultralytics import YOLO
for name,w in models.items():
    o=f"{W}/preds/{name}.json"
    if os.path.exists(o) or not os.path.exists(w): print("skip",name,os.path.exists(w),flush=True); continue
    nc=YOLO(w).model.nc; r={"weights":w,"loco":predict_yolo(w,gt,lidx)[0]}
    for n,(ci,g) in sets.items():
        if ci<nc: r[n]=predict_yolo(w,g,{ci:0})[0]
    json.dump(r,open(o,"w")); print("PRED",name,flush=True)
print("Q3 DONE",flush=True)
