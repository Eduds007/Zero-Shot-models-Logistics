"""Level 3: train recipe g again (seeds 0-2) on a copy of the stored batch, in a private folder.
Waits until the shared GPU has been free enough for 5 minutes. Touches neither production nor the pipeline runs."""
import os, sys, json, subprocess, time, shutil
sys.dont_write_bytecode = True
R = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P = R + "/dataset/pipeline"; sys.path.insert(0, P)
H = os.path.dirname(os.path.abspath(__file__)); NEED = 10000
def free(): return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).split()[0])
def wait():
    ok = 0
    while ok < 5:
        ok = ok + 1 if free() >= NEED else 0
        time.sleep(60)
C = H + "/batch_g_copy"; O = P + "/baseline_batches/g_loco_train_pseudo"
if not os.path.exists(C):
    shutil.copytree(O, C, symlinks=True, ignore=shutil.ignore_patterns("*.cache"))
    y = open(C + "/data.yaml").read().replace(O, C); open(C + "/data.yaml", "w").write(y)
import run_finetune as rf, db
from promote_if_better import evaluate_model
from self_training import eval_iw_hub
rf.YOLO_RUNS_DIR = H + "/runs"; OUT = H + "/retrain_g.json"
rep = json.load(open(OUT)) if os.path.exists(OUT) else []
reg = db.load_class_registry(); loco = [c["name"] for c in db.loco_classes(reg)]
for s in (0, 1, 2):
    if any(r["seed"] == s for r in rep): continue
    print("WAITING seed", s, "free MiB", free(), flush=True); wait(); print("START seed", s, flush=True)
    w = os.path.join(os.path.dirname(rf.finetune(C + "/data.yaml", f"repro_g_s{s}", batch=8, seed=s, patience=0)), "last.pt")
    rep.append({"seed": s, "weights": w, "loco": evaluate_model(w, reg, loco, db.DATASET_ROOT), "iw_hub": eval_iw_hub(w)})
    json.dump(rep, open(OUT, "w"), indent=1); print("RESULT", json.dumps(rep[-1]), flush=True)
print("RETRAIN DONE", flush=True)
