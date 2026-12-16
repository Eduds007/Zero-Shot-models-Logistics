"""AP50 (pycocotools) and precision/recall/F1 at IoU 0.5 for each model, setting and score threshold."""
import json, os, sys, io, contextlib, collections
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
D = os.path.expanduser("~/claude_review_ctrl/zs_rerun")
g = json.load(open(f"{D}/gt.json"))
for a in g["annotations"]: a.setdefault("iscrowd", 0); a.setdefault("area", a["bbox"][2] * a["bbox"][3])
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(); gt.dataset = g; gt.createIndex()
cats = {c["id"]: c["name"] for c in g["categories"]}
THR = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]

def ap50(dets):
    out = {}
    if not dets: return {c: 0.0 for c in cats} | {"mean": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets); E = COCOeval(gt, dt, "bbox"); E.evaluate(); E.accumulate()
    p = E.eval["precision"][0, :, :, 0, 2]   # IoU .5, all areas, maxDets 100
    for k, cid in enumerate(E.params.catIds):
        v = p[:, k]; v = v[v > -1]; out[int(cid)] = float(v.mean()) if v.size else 0.0
    out["mean"] = float(np.mean([out[c] for c in cats])); return out

def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0])); ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    i = iw * ih; u = a[2] * a[3] + b[2] * b[3] - i; return i / u if u > 0 else 0

def prf(dets):
    G = collections.defaultdict(list); P = collections.defaultdict(list)
    for a in g["annotations"]: G[(a["image_id"], a["category_id"])].append(a["bbox"])
    for d in dets: P[(d["image_id"], d["category_id"])].append(d)
    tp = collections.Counter(); fp = collections.Counter(); ng = collections.Counter()
    for (i, c), b in G.items(): ng[c] += len(b)
    for key, ds in P.items():
        gb = G.get(key, []); used = [False] * len(gb)
        for d in sorted(ds, key=lambda x: -x["score"]):
            best, bj = 0.5, -1
            for j, b in enumerate(gb):
                if not used[j]:
                    v = iou(d["bbox"], b)
                    if v >= best: best, bj = v, j
            if bj >= 0: used[bj] = True; tp[key[1]] += 1
            else: fp[key[1]] += 1
    r = {}
    for c in cats:
        p_ = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0; rc = tp[c] / ng[c] if ng[c] else 0
        r[c] = (p_, rc, 2 * p_ * rc / (p_ + rc) if p_ + rc else 0, tp[c] + fp[c])
    return r

res = {}
for f in ["sam3", "mm_grounding_dino_large_all", "mm_grounding_dino_large_o365v2_oiv6_goldg", "grounding-dino-base", "grounding-dino-tiny", "owlv2-base-patch16-ensemble", "owlv2-large-patch14-ensemble", "sam3_names"]:
    if not os.path.exists(f"{D}/{f}.json"): continue
    J = json.load(open(f"{D}/{f}.json"))
    for mode in [m for m in ("per_class", "joint") if m in J]:
        for t in THR:
            ds = [d for d in J[mode] if d["score"] >= t]
            res[f"{f}|{mode}|{t}"] = {"ap50": ap50(ds), "prf": {c: v for c, v in prf(ds).items()}, "n": len(ds)}
        res[f"{f}|{mode}|sec"] = J["sec_per_image_total"]
json.dump(res, open(f"{D}/eval.json", "w"), indent=1, default=str)
print("gt boxes per class:", dict(collections.Counter(cats[a["category_id"]] for a in g["annotations"])))
for k, v in res.items():
    if k.endswith("sec"): print(k, f"{v:.2f} s/img"); continue
    print(k, "AP50 mean %.3f" % v["ap50"]["mean"], " ".join(f"{cats[c][:6]}:{v['ap50'][c]:.3f}" for c in cats), "| n", v["n"],
          "| F1", " ".join(f"{cats[c][:6]}:{v['prf'][c][2]:.2f}" for c in cats))
