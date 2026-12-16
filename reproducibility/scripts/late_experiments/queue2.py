"""DESIGN FIXED 2026-11-24 BEFORE RESULTS.
EXP2 gate variance: real-round batch unchanged, seeds 3..9 (7 new; seeds 0..2 exist), batch 8, 30 epochs, last.pt,
 gate vs original LOCO model. Report pass count of all 10 seeds. Nothing promoted.
EXP3 oracle with equal density: oracle base batch + same 1760 LOCO images, human labels of all classes thinned at random
 to the per-class count of the hybrid pseudo-labels (one draw per seed), seeds 0..2. Compare AP per class with the
 stored arms hybrid and oracle_all, paired bootstrap thin vs hybrid per seed. All results reported."""
import os,sys,json,random,time
R=os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P=R+"/dataset/pipeline"; sys.path.insert(0,P); os.chdir(P)
W=os.path.expanduser("~/claude_review_ctrl"); OUT=W+"/results2.json"
while os.path.exists("/proc/21142"): time.sleep(30)
import db, run_finetune as rf, promote_if_better as pb
rf.YOLO_RUNS_DIR=W+"/runs"; LOCO=rf.BASELINE
reg=db.load_class_registry(); names=[c["name"] for c in reg]; loco_n=[c["name"] for c in db.loco_classes(reg)]; pn={c["name"] for c in db.pipeline_classes(reg)}
res=json.load(open(OUT)) if os.path.exists(OUT) else {"design":__doc__,"exp2":[],"exp3":[]}
def save(): json.dump(res,open(OUT,"w"),indent=1)
REAL=P+"/training_batches/pipeline_finetune_20261102_122735/data.yaml"
for s in range(10):
    if any(r["seed"]==s for r in res["exp2"]): continue
    if s<3: w=f"{R}/runs/detect/yolo_runs/pipeline_finetune_20261102_122735_s{s}/weights/last.pt"
    else:
        k=f"real_s{s}"; rf.finetune(REAL,k,batch=8,seed=s,patience=0); w=f"{W}/runs/{k}/weights/last.pt"
    c,p,ci=pb.compare_with_production(w,LOCO,reg,names,set(loco_n),db.DATASET_ROOT)
    ok,f=pb.decide_promotion(names,c,p,pn,ci)
    res["exp2"].append({"seed":s,"passed":ok,"failures":f,"scores":c,"prod":p,"ci":{n:list(v) for n,v in ci.items()}}); save(); print("EXP2",s,ok,f,flush=True)
import oracle_annotator as oa
from copy_paste_augment import _read_yolo_labels
oa.OUT_ROOT=W; os.makedirs(W+"/batches",exist_ok=True)
files=oa.pool(); print("pool",len(files),flush=True); assert len(files)==1760
st=json.load(open(P+"/self_training/results_oracle_annotator.json")); want={db.class_by_name(n,reg)["class_idx"]:v for n,v in st["boxes"]["hybrid"].items()}
gt={f:_read_yolo_labels(os.path.join(oa.LOCO_SRC,"labels","train",os.path.splitext(f)[0]+".txt")) for f in files}
for s in range(3):
    if any(r["seed"]==s for r in res["exp3"]): continue
    rnd=random.Random(500+s); lab={f:[] for f in files}; n={}
    for c,k in want.items():
        al=[(f,b) for f in files for b in gt[f] if b[0]==c]
        for f,b in rnd.sample(al,min(k,len(al))): lab[f].append(b)
        n[c]=(len(al),min(k,len(al)))
    y=oa.build(f"thin_s{s}",lab); k=f"oracle_thin_s{s}"; rf.finetune(y,k,batch=8,seed=s,patience=0); w=f"{W}/runs/{k}/weights/last.pt"
    h=[r["weights"] for r in st["runs"] if r["arm"]=="hybrid" and r["seed"]==s][0]
    c,p,ci=pb.compare_with_production(w,h,reg,loco_n,set(loco_n),db.DATASET_ROOT)
    res["exp3"].append({"seed":s,"boxes":{str(a):b for a,b in n.items()},"thin":c,"hybrid":p,"ci_thin_minus_hybrid":{m:list(v) for m,v in ci.items()}}); save(); print("EXP3",s,c,flush=True)
print("QUEUE DONE",flush=True)
