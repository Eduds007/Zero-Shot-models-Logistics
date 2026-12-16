"""DESIGN FIXED 2026-11-26 BEFORE RESULTS. D4: learning over several rounds (offline, COCO classes as new classes).
Round r (1..6) adds COCO class r of the fixed class order (saturation_test plan). Data of round r = classes 1..r
(about 240 train images each) + stratified LOCO replay (10 per image, train split only), as in saturation_test, but
the LOCO validation split is removed from the training-time val and last.pt after 30 epochs is used (no checkpoint selection).
Variant RESTART: every round starts from the base detector (pipeline rule). Variant CONTINUE: round r starts from the
round r-1 model of the same seed (same data). Seeds 0-2. Measured per round: AP50 of the 5 LOCO classes and of every
COCO class added so far; gate of the LOCO classes against the base detector (tolerance 0.01). All rounds reported."""
import os,sys,json,time,random,shutil
R=os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P=R+"/dataset/pipeline"; sys.path.insert(0,P); os.chdir(P)
W=os.path.expanduser("~/claude_review_ctrl"); OUT=W+"/results5.json"
def busy(n): return any(open(f"/proc/{p}/cmdline","rb").read().find(n)>=0 for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline"))
while busy(b"q3.py") or busy(b"q4.py"): time.sleep(60)
import db, run_finetune as rf, promote_if_better as pb, saturation_test as st
from build_training_batch import LOCO_SRC
rf.YOLO_RUNS_DIR=W+"/runs"; st.OUT_ROOT=W+"/d4"; os.makedirs(st.OUT_ROOT,exist_ok=True)
reg=db.load_class_registry(); loco_n=[c["name"] for c in db.loco_classes(reg)]; n_loco=len(loco_n)
res=json.load(open(OUT)) if os.path.exists(OUT) else {"design":__doc__,"runs":[]}
def save(): json.dump(res,open(OUT,"w"),indent=1)
coco=st.load_coco(); picks=st.plan(coco); print("classes",[p["cat"]["name"] for p in picks[:6]],flush=True)
val_loco=set(os.listdir(os.path.join(LOCO_SRC,"images","val")))
def data(r):
    y=st.build_step(r,coco,picks,reg); d=os.path.dirname(y)
    for f in os.listdir(d+"/images/val"):
        if f in val_loco:
            os.remove(f"{d}/images/val/{f}"); lp=f"{d}/labels/val/{os.path.splitext(f)[0]}.txt"
            if os.path.lexists(lp): os.remove(lp)
    return y
BASE=rf.BASELINE
for s in range(3):
    prev=BASE
    for r in range(1,7):
        for var in ("restart","continue"):
            k=f"d4_{var}_r{r}_s{s}"; w=f"{W}/runs/{k}/weights/last.pt"
            if var=="continue" and r==1: continue
            if not any(x["k"]==k for x in res["runs"]):
                start=BASE if var=="restart" else prev
                rf.finetune(data(r),k,baseline=start,batch=8,seed=s,patience=0)
                lo=pb.evaluate_model(w,reg,loco_n,db.DATASET_ROOT)
                co=st.eval_new_classes(w,r,coco,picks,n_loco)
                c,p,ci=pb.compare_with_production(w,BASE,reg,loco_n,set(loco_n),db.DATASET_ROOT)
                ok,f=pb.decide_promotion(loco_n,c,p,set(),ci)
                res["runs"].append({"k":k,"variant":var,"round":r,"seed":s,"start":start,"loco":lo,"coco":co,"gate_loco":ok,"failures":f}); save(); print("D4",k,ok,flush=True)
        prev=f"{W}/runs/d4_restart_r1_s{s}/weights/last.pt" if r==1 else f"{W}/runs/d4_continue_r{r}_s{s}/weights/last.pt"
print("Q5 DONE",flush=True)
