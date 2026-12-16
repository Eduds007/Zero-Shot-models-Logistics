"""DESIGN FIXED 2026-11-26 BEFORE RESULTS (guidelines for learning new classes).
D1 data curve, platform: clean recipe-g batch (i4 H, no held-out days); keep 5/10/20/40 of the 66 training frames of the
   platform (draw per seed), regenerate its copy-paste; everything else fixed. 66 = existing i4_H runs. Seeds 0-2.
D2 data curve, arm: real-round batch as in the controlled review study; 10/20/40 reviewed arm frames (draw per seed);
   86 = existing reviewed_s0-2 runs. Seeds 0-2.
D3 replay amount: clean recipe-g batch; human-labelled LOCO replay reduced to 0/2/5 images per platform frame
   (0/132/330 of 660, random per seed); 10 = existing i4_H. Seeds 0-2.
Metrics: AP50 of the new class (platform: lab 30 and Roboflow 50 separately; arm: 84 test frames), AP50 of the five
   LOCO classes, mean of seeds. Descriptive curves, all points reported. Resumable: results4.json is written after every run."""
import os,sys,json,random,shutil,time
R=os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P=R+"/dataset/pipeline"; sys.path.insert(0,P); os.chdir(P)
W=os.path.expanduser("~/claude_review_ctrl"); OUT=W+"/results4.json"
def busy():
    return any(open(f"/proc/{p}/cmdline","rb").read().find(b"q3.py")>=0 for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline"))
CHECK=os.environ.get('Q4CHECK')=='1'
while busy() and not CHECK: time.sleep(60)
import db, run_finetune as rf, promote_if_better as pb, build_training_batch as bt, copy_paste_augment as cp, pseudo_labels as pl
rf.YOLO_RUNS_DIR=W+"/runs"; reg=db.load_class_registry(); loco_n=[c["name"] for c in db.loco_classes(reg)]
res=json.load(open(OUT)) if os.path.exists(OUT) else {"design":__doc__,"runs":[]}
def save(): json.dump(res,open(OUT,"w"),indent=1)
TS={}
for c in db.pipeline_classes(reg):
    for rel in c["test_sets"]:
        d=os.path.join(db.PROJECT_ROOT,rel); TS[os.path.basename(rel)]=(c["class_idx"],pb.yolo_dir_to_coco_gt(d+"/images",d+"/labels",0,c["name"]))
def evaluate(w):
    from ultralytics import YOLO
    nc=YOLO(w).model.nc; s=pb.evaluate_model(w,reg,loco_n,db.DATASET_ROOT)
    for n,(ci,g) in TS.items():
        if ci<nc: s[n]=pb.ap50_per_category(g,pb.predict_yolo(w,g,{ci:0})[0]).get(0,0.0)
    return s
def run(k,exp,x,seed,yaml_fn):
    if any(r["k"]==k for r in res["runs"]): return
    y,m=yaml_fn(); rf.finetune(y,k,batch=8,seed=seed,patience=0)
    res["runs"].append({"k":k,"exp":exp,"x":x,"seed":seed,"manifest":m,"scores":evaluate(f"{W}/runs/{k}/weights/last.pt")}); save(); print("RUN",k,flush=True)
st=lambda f:os.path.splitext(f)[0]
if CHECK:
    def run(k,exp,x,seed,yaml_fn):
        y,m=yaml_fn(); print('CHECK',k,m,y,flush=True)
# reference points from existing runs
for exp,x,k in ([] if CHECK else [("D1",66,"i4_H_s{}"),("D3",10,"i4_H_s{}"),("D2",86,"reviewed_s{}")]):
    for s in range(3):
        kk=k.format(s)
        if not any(r["k"]==f"{exp}_ref_{kk}" for r in res["runs"]):
            res["runs"].append({"k":f"{exp}_ref_{kk}","exp":exp,"x":x,"seed":s,"scores":evaluate(f"{W}/runs/{kk}/weights/last.pt")}); save(); print("REF",exp,kk,flush=True)
H=W+"/batches/i4_H_s0"; G=P+"/baseline_batches/g_loco_train_pseudo"
iw=sorted(st(f) for f in os.listdir(H+"/images/train") if f.startswith("capture_")); assert len(iw)==66,len(iw)
replay=sorted(st(f) for f in os.listdir(G+"/images/train") if not f.startswith(("capture_","env_","synth_")) and os.path.islink(f"{G}/labels/train/{st(f)}.txt")); print("replay",len(replay),flush=True)
def clone(name,drop):
    b=f"{W}/batches/{name}"; shutil.rmtree(b,ignore_errors=True)
    for sp in ("train","val"):
        os.makedirs(f"{b}/images/{sp}"); os.makedirs(f"{b}/labels/{sp}")
        for f in os.listdir(f"{H}/images/{sp}"):
            if sp=="train" and drop(st(f)): continue
            os.symlink(os.path.realpath(f"{H}/images/{sp}/{f}"),f"{b}/images/{sp}/{f}"); shutil.copy(f"{H}/labels/{sp}/{st(f)}.txt",f"{b}/labels/{sp}/{st(f)}.txt")
    return b
def finish(b):
    bt.assert_no_test_leak(b); open(b+"/data.yaml","w").write(open(H+"/data.yaml").read().replace(H,b)); return b+"/data.yaml"
def d1(n,s):
    keep=set(random.Random(900+s).sample(iw,n))
    b=clone(f"d1_{n}_s{s}",lambda x:x.startswith("synth_") or (x.startswith("capture_") and x not in keep))
    c=cp.augment(b,"iw_hub",bt.COPY_PASTE_PER_SOURCE,seed=0); return finish(b),{"frames":n,"copy_paste":c}
def d3(r,s):
    keep=set(random.Random(950+s).sample(replay,r*66))
    b=clone(f"d3_{r}_s{s}",lambda x:x in set(replay) and x not in keep); return finish(b),{"replay":r*66}
for s in (range(1) if CHECK else range(3)):
    for n in ((5,) if CHECK else (5,10,20,40)): run(f"D1_{n}_s{s}","D1",n,s,lambda n=n,s=s:d1(n,s))
for s in (range(1) if CHECK else range(3)):
    for r in ((2,) if CHECK else (0,2,5)): run(f"D3_{r}_s{s}","D3",r,s,lambda r=r,s=s:d3(r,s))
# D2: controlled-review builder with a smaller selection of reviewed frames
src=open(W+"/review_ctrl.py").read().split('if "--check" in sys.argv:')[0]
a='def build(arm,seed):\n    sel=sorted(random.Random(1000+seed).sample(appr if arm=="reviewed" else pool,86))\n    b=f"{W}/batches/{arm}_s{seed}"'
assert src.count(a)==1
src=src.replace(a,'def build(arm,seed,n=86):\n    sel=sorted(random.Random(1100+seed).sample(appr,n))\n    b=f"{W}/batches/d2_{n}_s{seed}"')
src=src.replace('res=json.load(open(OUT))','_res=json.load(open(OUT))').replace("def save(): json.dump(res,open(OUT,\"w\"),indent=1)","")
g={"__file__":W+"/review_ctrl.py"}; exec(compile(src,"rc","exec"),g)
def d2(n,s):
    y,m=g["build"]("reviewed",s,n); return y,{**m,"frames":n}
for s in (range(1) if CHECK else range(3)):
    for n in ((10,) if CHECK else (10,20,40)): run(f"D2_{n}_s{s}","D2",n,s,lambda n=n,s=s:d2(n,s))
print("Q4 DONE",flush=True)
