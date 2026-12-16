"""Variant D (synthetic): the recipe-g batch unchanged + the 90 Isaac Sim renders that contain the
transporter (= iw_hub, confirmed by the supervisor's dataset owner). Labels: the existing conversion of
loco_synthetic_mix.py for the five LOCO classes + the transporter boxes as iw_hub (class 5)."""
import json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"))
import db
from PIL import Image
G = os.path.join(db.PIPELINE_ROOT, "baseline_batches", "g_loco_train_pseudo")
D = os.path.join(db.PIPELINE_ROOT, "baseline_batches", "d2_synthetic_iwhub")
SYN = os.path.join(db.DATASET_ROOT, "synthetic_isaac")
IW = 5
if os.path.exists(D): shutil.rmtree(D)
shutil.copytree(G, D, symlinks=True)
for c in ("train.cache", "val.cache"):
    p = os.path.join(D, "labels", c)
    if os.path.exists(p): os.remove(p)
added, boxes_iw, boxes_old = 0, 0, 0
for lj in sorted(os.listdir(os.path.join(SYN, "raw"))):
    if not lj.endswith("_bounding_box_2d_tight_labels.json"): continue
    k = lj.split("_")[0]
    names = {int(i): v["class"] for i, v in json.load(open(os.path.join(SYN, "raw", lj))).items()}
    b = np.load(os.path.join(SYN, "raw", f"{k}_bounding_box_2d_tight.npy"))
    if b.dtype.names:
        b = np.stack([b[c].astype(float) for c in ("semanticId", "x_min", "y_min", "x_max", "y_max")], 1)
    b = b.reshape(-1, b.shape[-1] if b.size else 6)[:, :5].tolist()
    iw = [x for x in b if names.get(int(x[0])) == "transporter" and x[3] > x[1] and x[4] > x[2]]
    if not iw: continue
    img = os.path.join(SYN, "images", f"synth_{k}.jpg"); W, H = Image.open(img).size
    old = [l for l in open(os.path.join(SYN, "labels", f"synth_{k}.txt")) if l.strip()]
    lines = old + [f"{IW} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n"
                   for _s, x0, y0, x1, y1 in iw]
    os.symlink(img, os.path.join(D, "images", "train", f"isaac_{k}.jpg"))
    with open(os.path.join(D, "labels", "train", f"isaac_{k}.txt"), "w") as f: f.writelines(lines)
    added += 1; boxes_iw += len(iw); boxes_old += len(old)
with open(os.path.join(D, "data.yaml")) as f: y = f.read()
with open(os.path.join(D, "data.yaml"), "w") as f: f.write(y.replace(G, D))
g_files = {(s, x) for s in ("train", "val") for x in os.listdir(os.path.join(G, "images", s))}
d_files = {(s, x) for s in ("train", "val") for x in os.listdir(os.path.join(D, "images", s))}
assert g_files <= d_files and len(d_files - g_files) == added
man = {"variant": "d2_synthetic_iwhub", "from": G, "synthetic_images": added, "synthetic_iwhub_boxes": boxes_iw,
       "synthetic_old_class_boxes": boxes_old,
       "images": {s: len(os.listdir(os.path.join(D, "images", s))) for s in ("train", "val")}}
json.dump(man, open(os.path.join(D, "manifest.json"), "w"), indent=2); print(man)
