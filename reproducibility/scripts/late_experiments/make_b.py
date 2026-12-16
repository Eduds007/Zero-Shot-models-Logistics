"""Variant B (no review): the batch of recipe g with only the platform frames exchanged.
Pool = 83 approved + 88 candidates, labelled by SAM 3 at 0.3 without review. 83 frames are drawn (seed 0)
and split 66/17 exactly like build(); old classes on these frames come from the same teacher as recipe g
(loco_full_v3); copy-paste is regenerated from the B frames onto the same 660 replay images.
Environment frames, LOCO val, replay and pseudo-labelled LOCO images are copied unchanged from recipe g."""
import json, os, random, shutil, statistics, sys
sys.path.insert(0, os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"))
import copy_paste_augment, pseudo_labels, db
from build_training_batch import COPY_PASTE_PER_SOURCE, VAL_FRACTION, _write_pseudo_labeled, assert_no_test_leak
from run_finetune import BASELINE
pseudo_labels.PRODUCTION_WEIGHTS = BASELINE          # teacher of recipe g, not today's production model
G = os.path.join(db.PIPELINE_ROOT, "baseline_batches", "g_loco_train_pseudo")
B = os.path.join(db.PIPELINE_ROOT, "baseline_batches", "b2_noreview_thr03")
L = json.load(open(os.path.expanduser("~/claude_review_ctrl/iwhub_lowthr/sam3_all_boxes.json")))["frames"]
IW = 5; THR = 0.3
registry = db.load_class_registry(); loco_idx = {c["class_idx"] for c in db.loco_classes(registry)}

def gate(f):
    s = [x for x in f["scores"] if x >= THR]; return statistics.mean(s) if s else 0.0
pool = [f for f in L if (f["sam3_status"] == "pass" and f["review_status"] == "approved")
        or (f["sam3_status"] == "reject" and gate(f) > THR)]
held = db.held_out_capture_days()
pool = [f for f in pool if db.capture_day(os.path.basename(f["path"])) not in held]
POOL_SIZE = len(pool)
assert POOL_SIZE == 157, POOL_SIZE
pool.sort(key=lambda f: f["id"]); random.Random(0).shuffle(pool); pool = pool[:83]
n_val = max(1, round(len(pool) * VAL_FRACTION)); split = {"val": pool[:n_val], "train": pool[n_val:]}

if os.path.exists(B): shutil.rmtree(B)
shutil.copytree(G, B, symlinks=True)
stems_b = {os.path.splitext(os.path.basename(f["path"]))[0] for f in pool}
removed = {"frames": 0, "copypaste": 0, "env_dupes": 0}
for s in ("train", "val"):
    for fn in os.listdir(os.path.join(B, "images", s)):
        stem = os.path.splitext(fn)[0]
        kind = "frames" if stem.startswith("capture_") else "copypaste" if stem.startswith("synth_copypaste_") \
            else "env_dupes" if stem.startswith("env_") and stem[4:] in stems_b else None
        if kind:
            os.remove(os.path.join(B, "images", s, fn)); removed[kind] += 1
            lp = os.path.join(B, "labels", s, stem + ".txt")
            if os.path.lexists(lp): os.remove(lp)
for c in ("train.cache", "val.cache"):
    p = os.path.join(B, "labels", c)
    if os.path.exists(p): os.remove(p)

paths = [f["path"] for f in pool]
teacher = pseudo_labels.production_boxes(paths, loco_idx)
extra = 0
for s, fs in split.items():
    for f in fs:
        from PIL import Image
        W, H = Image.open(f["path"]).size
        iw = [(IW, (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H)
              for b, sc in zip(f["boxes"], f["scores"]) if sc >= THR]
        stem = os.path.splitext(os.path.basename(f["path"]))[0]
        _write_pseudo_labeled(B, f["path"], stem, pseudo_labels.add_without_overlap(iw, teacher.get(f["path"], [])), s)

# copy-paste exactly as in build(): sources = B train frames, backgrounds = the replay images only
tmp = B + "_cp_tmp"
if os.path.exists(tmp): shutil.rmtree(tmp)
for d in ("images/train", "labels/train"): os.makedirs(os.path.join(tmp, d))
for fn in os.listdir(os.path.join(G, "labels", "train")):
    lp = os.path.join(G, "labels", "train", fn); stem = os.path.splitext(fn)[0]
    replay = os.path.islink(lp) and not stem.startswith(("capture_", "env_", "synth_"))
    if replay or stem in {os.path.splitext(os.path.basename(f["path"]))[0] for f in split["train"]}:
        pass
    if replay:
        os.symlink(os.path.realpath(os.path.join(G, "images", "train", stem + ".jpg")), os.path.join(tmp, "images/train", stem + ".jpg"))
        os.symlink(os.path.realpath(lp), os.path.join(tmp, "labels/train", fn))
for f in split["train"]:
    stem = os.path.splitext(os.path.basename(f["path"]))[0]
    os.symlink(os.path.realpath(os.path.join(B, "images/train", stem + ".jpg")), os.path.join(tmp, "images/train", stem + ".jpg"))
    shutil.copy(os.path.join(B, "labels/train", stem + ".txt"), os.path.join(tmp, "labels/train", stem + ".txt"))
n_bg = sum(1 for fn in os.listdir(os.path.join(tmp, "labels/train")) if not fn.startswith("capture_"))
n_cp = copy_paste_augment.augment(tmp, "iw_hub", COPY_PASTE_PER_SOURCE, seed=0)
for fn in os.listdir(os.path.join(tmp, "images/train")):
    if fn.startswith("synth_copypaste_"):
        stem = os.path.splitext(fn)[0]
        shutil.move(os.path.join(tmp, "images/train", fn), os.path.join(B, "images/train", fn))
        shutil.move(os.path.join(tmp, "labels/train", stem + ".txt"), os.path.join(B, "labels/train", stem + ".txt"))
shutil.rmtree(tmp)
# Leak check for what B changes: the new platform frames and copy-paste sources must not be test images
# or come from a held-out day. The rest of the batch is identical to recipe g (including its 375
# environment frames of 5 October, which recipe g used before that day was held out).
from build_training_batch import pipeline_test_files
tf = pipeline_test_files()
for f in pool:
    n = os.path.basename(f["path"])
    assert n not in tf and db.capture_day(n) not in held, n
g_rest = {(s, x) for s in ("train", "val") for x in os.listdir(os.path.join(G, "images", s))
          if not x.startswith(("capture_", "synth_copypaste_"))}
b_rest = {(s, x) for s in ("train", "val") for x in os.listdir(os.path.join(B, "images", s))
          if not x.startswith(("capture_", "synth_copypaste_"))}
assert b_rest <= g_rest and len(g_rest - b_rest) == removed["env_dupes"], (len(g_rest - b_rest), removed)
with open(os.path.join(B, "data.yaml")) as f: y = f.read()
with open(os.path.join(B, "data.yaml"), "w") as f: f.write(y.replace(G, B))
n_wrong = sum(1 for f in pool if f["sam3_status"] == "reject")
rej = set(os.listdir(os.path.expanduser("~/claude_review_ctrl/iwhub_lowthr/decisions/rejected/images")))
n_rej = sum(1 for f in pool if os.path.basename(f["path"]) in rej)
cnt = {s: len(os.listdir(os.path.join(B, "images", s))) for s in ("train", "val")}
man = {"variant": "b2_noreview_thr03", "from": G, "removed_from_g": removed, "frames": {s: len(v) for s, v in split.items()},
       "frames_from_candidates": n_wrong, "frames_rejected_in_review": n_rej, "replay_backgrounds": n_bg,
       "copy_paste": n_cp, "images": cnt, "teacher": BASELINE, "pool_size": POOL_SIZE,
       "frames_list": {s: [f["path"] for f in v] for s, v in split.items()}}
json.dump(man, open(os.path.join(B, "manifest.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in man.items() if k != "frames_list"}, indent=1))
