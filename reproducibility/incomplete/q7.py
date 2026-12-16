"""DESIGN FIXED 2026-12-07 BEFORE RESULTS (supervisor's test 2: effect of the human review, platform only).
Base: clean recipe-g batch i4_H_s0 (held-out day 20261005 excluded; LOCO replay, pseudo-labelled LOCO train,
environment frames and validation split unchanged). Only the platform frames differ.
Candidate pool: SAM 3 "yellow robot platform", gate threshold lowered from 0.5 to 0.3 (scan 2026-12-07), frames of
20261005 (held out) and 20261102 (day of the independent test frames) excluded. Near-identical frames removed
(mean abs. difference of 160x90 grey images < 6 to any kept frame, in capture order).
  C reviewed:   the 66 approved training frames (SAM 3 boxes at 0.5, as reviewed) + 5 frames the operator approved
                among the new candidates (boxes at 0.3, as shown)  -> 50 distinct frames, all used in every seed.
  B unreviewed: every frame of the pool with its SAM 3 boxes at 0.3, nobody looking -> 60 distinct frames, of which
                10 were rejected by the operator; 50 drawn per seed (random.Random(1300 + seed)).
Frames used as platform frames are removed from the environment frames, so B and C contain the same kind of images
and differ in the platform labels and in the 50-of-60 draw. Known classes on platform frames: base detector
loco_full_v3 at 0.5 without overlap with platform boxes (as build_training_batch). Copy-paste regenerated (3/source).
Training: batch 8, 30 epochs, last.pt, seeds 0-4 for both variants.
Metrics: AP50 of the five LOCO classes; platform AP50 on the lab 30, Roboflow 50 and (when hand-corrected) the 88
independent frames of 20261102; share of LOCO validation images with a platform detection >= 0.5.
A review effect on a metric is demonstrated if the 95 % paired-bootstrap CI of C - B excludes 0 in the same direction
in at least 3 of 5 seeds. All results reported. Resumable: results7.json is written after every run."""
import os, sys, json, random, shutil, re, statistics
import numpy as np, cv2
R = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics"); P = R + "/dataset/pipeline"; sys.path.insert(0, P); os.chdir(P)
W = os.path.expanduser("~/claude_review_ctrl"); OUT = W + os.environ.get("Q7OUT", "/results7.json"); L = W + "/iwhub_lowthr"
CHECK = os.environ.get("Q7CHECK") == "1"
import db, run_finetune as rf, promote_if_better as pb, build_training_batch as bt, copy_paste_augment as cp, pseudo_labels as pl
rf.YOLO_RUNS_DIR = W + "/runs"; reg = db.load_class_registry(); loco_n = [c["name"] for c in db.loco_classes(reg)]
IW = db.class_by_name("iw_hub", reg)["class_idx"]; KNOWN = [c["class_idx"] for c in db.loco_classes(reg)]
BASE_W = rf.BASELINE; pl.PRODUCTION_WEIGHTS = BASE_W          # teacher = base detector, as when i4_H was built
H = W + "/batches/i4_H_s0"; INC = R + "/dataset/incoming/fml-22/"
SEEDS = [int(x) for x in os.environ.get("Q7SEEDS", "0,1,2,3,4").split(",")]; N = 50
st = lambda f: os.path.splitext(os.path.basename(f))[0]
day = lambda f: re.search(r"capture_(\d{8})", f)[1]

# ---- pools
old = sorted(INC + f for f in os.listdir(H + "/images/train") if f.startswith("capture_"))
appr = [INC + l.strip() for l in open(L + "/appr15.txt") if day(l) not in ("20261005", "20261102")]
rej = [INC + l.strip() for l in open(L + "/rej73.txt") if day(l) not in ("20261005", "20261102")]
scan = {os.path.basename(f["path"]): f for f in json.load(open(L + "/sam3_all_boxes.json"))["frames"]}
def tkey(f):
    m = re.search(r"capture_(\d{8})_(\d{6})_(\d+)", f); return (m[1], m[2], int(m[3]))
_c = {}
sm = lambda f: _c.setdefault(f, cv2.resize(cv2.imread(f, 0), (160, 90)).astype(float))
def dedup(fs):
    keep = []
    for f in sorted(fs, key=tkey):
        if all(np.abs(sm(f) - sm(k)).mean() >= 6 for k in keep): keep.append(f)
    return keep
poolC = dedup(old + appr); poolB = dedup(old + appr + rej)
assert len(poolC) == 50 and len(poolB) == 60, (len(poolC), len(poolB))
rejset = set(rej)

def yolo(path, boxes_xyxy):
    h, w = cv2.imread(path).shape[:2]
    return [(IW, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h) for x0, y0, x1, y1 in boxes_xyxy]
def boxes03(path):
    f = scan[os.path.basename(path)]
    return yolo(path, [b for b, s in zip(f["boxes"], f["scores"]) if s >= 0.3])
def boxes_reviewed(path):        # what the operator saw and approved
    if path in old:
        return [b for b in cp._read_yolo_labels(P + "/approved_pending_training/iw_hub/labels/" + st(path) + ".txt") if b[0] == IW]
    return boxes03(path)
teacher = pl.production_boxes(sorted(set(poolB)), KNOWN)

res = json.load(open(OUT)) if os.path.exists(OUT) else {"design": __doc__, "pools": {}, "runs": [], "cmp": []}
res["pools"] = {"C": [os.path.basename(f) for f in poolC], "B": [os.path.basename(f) for f in poolB],
                "B_rejected": [os.path.basename(f) for f in poolB if f in rejset]}
def save(): json.dump(res, open(OUT, "w"), indent=1)

def build(v, s):
    sel = poolC if v == "C" else sorted(random.Random(1300 + s).sample(poolB, N), key=tkey)
    names = {os.path.basename(f) for f in sel}
    b = f"{W}/batches/q7_{v}_s{s}"; shutil.rmtree(b, ignore_errors=True)
    for sp in ("train", "val"):
        os.makedirs(f"{b}/images/{sp}"); os.makedirs(f"{b}/labels/{sp}")
        for f in os.listdir(f"{H}/images/{sp}"):
            if sp == "train" and (f.startswith(("capture_", "synth_")) or (f.startswith("env_") and f[4:] in names)):
                continue
            os.symlink(os.path.realpath(f"{H}/images/{sp}/{f}"), f"{b}/images/{sp}/{f}")
            shutil.copy(f"{H}/labels/{sp}/{st(f)}.txt", f"{b}/labels/{sp}/{st(f)}.txt")
    nbox = 0
    for p in sel:
        plat = boxes_reviewed(p) if v == "C" else boxes03(p); nbox += len(plat)
        os.symlink(p, f"{b}/images/train/{os.path.basename(p)}")
        cp._write_yolo_labels(f"{b}/labels/train/{st(p)}.txt", pl.add_without_overlap(plat, teacher[p]))
    c = cp.augment(b, "iw_hub", bt.COPY_PASTE_PER_SOURCE, seed=0)
    bt.assert_no_test_leak(b)
    open(b + "/data.yaml", "w").write(open(H + "/data.yaml").read().replace(H, b))
    m = {"platform_frames": len(sel), "platform_boxes": nbox, "operator_rejected": sum(p in rejset for p in sel),
         "copy_paste": c, "train_images": len(os.listdir(b + "/images/train")),
         "env_removed": sum(1 for f in os.listdir(H + "/images/train") if f.startswith("env_") and f[4:] in names)}
    return b + "/data.yaml", m

TS = {}
for c in db.pipeline_classes(reg):
    for rel in c["test_sets"]:
        d = os.path.join(db.PROJECT_ROOT, rel); TS[os.path.basename(rel)] = (c["class_idx"], pb.yolo_dir_to_coco_gt(d + "/images", d + "/labels", 0, c["name"]))
LOCO_VAL = [l.strip() for l in open(bt.LOCO_VAL_PATHS) if l.strip()]
def evaluate(w):
    from ultralytics import YOLO
    m = YOLO(w); s = pb.evaluate_model(w, reg, loco_n, db.DATASET_ROOT)
    for n, (ci, g) in TS.items():
        if ci < m.model.nc: s[n] = pb.ap50_per_category(g, pb.predict_yolo(w, g, {ci: 0})[0]).get(0, 0.0)
    hit = 0
    for i in range(0, len(LOCO_VAL), 32):
        paths = [os.path.join(db.DATASET_ROOT, p.lstrip("/")) for p in LOCO_VAL[i:i + 32]]
        for r in m.predict(paths, conf=0.5, classes=[IW], imgsz=960, verbose=False): hit += len(r.boxes) > 0
    s["platform_fp_share_loco_val"] = hit / len(LOCO_VAL)
    return s

for s in SEEDS:
    for v in ("C", "B"):
        k = f"q7_{v}_s{s}"
        if any(r["k"] == k for r in res["runs"]): continue
        y, man = build(v, s)
        if CHECK: print("CHECK", k, json.dumps(man), flush=True); continue
        rf.finetune(y, k, batch=8, seed=s, patience=0)
        w = f"{W}/runs/{k}/weights/last.pt"
        res["runs"].append({"k": k, "v": v, "seed": s, "manifest": man, "weights": w, "scores": evaluate(w)}); save(); print("RUN", k, flush=True)
    if CHECK: continue
    if not any(c["seed"] == s for c in res["cmp"]):
        wc, wb = (f"{W}/runs/q7_{v}_s{s}/weights/last.pt" for v in ("C", "B"))
        cand, prod, ci = pb.compare_with_production(wc, wb, reg, loco_n + ["iw_hub"], set(loco_n + ["iw_hub"]), db.DATASET_ROOT)
        res["cmp"].append({"seed": s, "C": cand, "B": prod, "ci_C_minus_B": {n: list(x) for n, x in ci.items()}}); save()
        print("CMP", s, json.dumps(ci), flush=True)
save(); print("Q7 DONE" if not CHECK else "CHECK DONE", flush=True)
