import json, os, sys
sys.path.insert(0, os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"))
import db
from run_finetune import finetune
from promote_if_better import evaluate_model
from self_training import eval_iw_hub
NAME = sys.argv[1]
Y = os.path.join(db.PIPELINE_ROOT, "baseline_batches", NAME, "data.yaml")
OUT = os.path.expanduser("~/claude_review_ctrl/results_" + NAME + ".json")
rep = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": []}
reg = db.load_class_registry(); loco = [c["name"] for c in db.loco_classes(reg)]
for seed in (0, 1, 2):
    if any(r["seed"] == seed for r in rep["runs"]): continue
    best = finetune(Y, f"baseline_{NAME}_s{seed}", batch=8, seed=seed, patience=0)
    w = os.path.join(os.path.dirname(best), "last.pt")
    rep["runs"].append({"variant": NAME, "seed": seed, "weights": w,
                        "loco": evaluate_model(w, reg, loco, db.DATASET_ROOT), "iw_hub": eval_iw_hub(w)})
    json.dump(rep, open(OUT, "w"), indent=2)
    print(f"{NAME} SEED {seed} RESULT: {json.dumps(rep['runs'][-1])}", flush=True)
print("ALL DONE", flush=True)
