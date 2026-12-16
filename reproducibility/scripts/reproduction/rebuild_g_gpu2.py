"""Level 1b: rebuild the recipe-g batch from scratch in the state of 19 Oct 2026, in a private folder,
and compare it with the stored batch. Never writes to the pipeline, its DB or its batches."""
import os, sys, json, shutil, sqlite3, glob
sys.dont_write_bytecode = True
R = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P = R + "/dataset/pipeline"; sys.path.insert(0, P)
H = os.path.dirname(os.path.abspath(__file__)); ORIG = P + "/baseline_batches/g_loco_train_pseudo"
import torch; torch.set_num_threads(6)
import ultralytics.utils.events  # draws one random number on first import; in the original run recipes a-d had already loaded it
from ultralytics import YOLO
_p = YOLO.predict
def cpu(self, *a, **k): k["device"] = "cpu"; return _p(self, *a, **k)
# GPU as in the original run
import db, baselines as b, pseudo_labels as pl
src = sqlite3.connect(f"file:{P}/pipeline.db?mode=ro", uri=True); dst = sqlite3.connect(H + "/pipeline_copy_gpu2.db"); src.backup(dst); dst.close(); src.close()
_c = db.connect; db.connect = lambda *a, **k: _c(H + "/pipeline_copy_gpu2.db")
reg = [c for c in json.load(open(P + "/class_registry.json"))["classes"] if c["name"] != "robotic_arm"]
db.load_class_registry = lambda *a, **k: reg
pl.PRODUCTION_WEIGHTS = b.PRODUCTION_WEIGHTS = R + "/runs/detect/yolo_runs/loco_full_v3/weights/best.pt"
_e = db.environment_frames
def env(conn, registry=None):
    # the DB copy has rows of the arm too; keep only the platform rows, and frames recorded before the run
    conn.execute("DELETE FROM frames WHERE class_name='robotic_arm'")
    return [p for p in _e(conn, registry) if "capture_20261102" not in p]
db.environment_frames = env
cut = os.path.getmtime(ORIG + "/manifest.json"); cache = H + "/sam3_cache_at_run"; os.makedirs(cache, exist_ok=True)
allc = glob.glob(b.ORACLE_SAM3 + "/*.txt"); old = [f for f in allc if os.path.getmtime(f) <= cut]
print("SAM3 cache: now", len(allc), "at run time", len(old), flush=True)
for f in old:
    if not os.path.lexists(cache + "/" + os.path.basename(f)): os.symlink(f, cache + "/" + os.path.basename(f))
b.ORACLE_SAM3 = cache; b.BATCH_ROOT = H + "/batches_rebuilt_gpu2"; b.RESULTS = H + "/unused.json"
b.build("g_loco_train_pseudo", b.VARIANTS["g_loco_train_pseudo"])
N = b.BATCH_ROOT + "/g_loco_train_pseudo"
def lab(f): return sorted(tuple(float(x) for x in l.split()) for l in open(f) if l.strip())
rep = {"cache_now": len(allc), "cache_then": len(old)}
for s in ("train", "val"):
    A, B = (set(os.listdir(f"{d}/images/{s}")) for d in (ORIG, N))
    same = close = diff = 0; ex = []; nb = [0, 0]
    for f in sorted(A & B):
        t = os.path.splitext(f)[0] + ".txt"; x, y = lab(f"{ORIG}/labels/{s}/{t}"), lab(f"{N}/labels/{s}/{t}"); nb[0] += len(x); nb[1] += len(y)
        if x == y: same += 1
        elif len(x) == len(y) and all(a[0] == c[0] and max(abs(i - j) for i, j in zip(a, c)) < 2e-3 for a, c in zip(x, y)): close += 1
        else: diff += 1; ex.append((f, len(x), len(y)))
    rep[s] = {"orig": len(A), "rebuilt": len(B), "only_orig": len(A - B), "only_rebuilt": len(B - A), "labels_identical": same, "labels_within_0.002": close, "labels_differ": diff, "boxes": nb, "examples": ex[:15]}
json.dump(rep, open(H + "/rebuild_report_gpu2.json", "w"), indent=1); print(json.dumps(rep, indent=1), "\nREBUILD DONE", flush=True)
