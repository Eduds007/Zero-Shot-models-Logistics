"""Supervisor's end-to-end comparison (design in DESIGN_B2.md): A = recipe a, B = no review, C = recipe g,
D = C + synthetic iw_hub. Predictions with the code of q3.py, paired bootstrap (1000 resamples, seed 0)
with two_model_gate.PerImageMatches, same image draws for both models of a pair."""
import os, sys, json, glob, numpy as np
P = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"); sys.path.insert(0, P)
import db, promote_if_better as pb
from two_model_gate import PerImageMatches
W = os.path.expanduser("~/claude_review_ctrl"); PD = W + "/preds"; NB = 1000
Y = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/runs/detect/yolo_runs/")
reg = db.load_class_registry()
gt = json.load(open(PD + "/gt_loco.json"))
cid = {c["name"]: c["id"] for c in gt["categories"]}; lidx = {c["class_idx"]: cid[c["name"]] for c in db.loco_classes(reg)}
TS = {n: json.load(open(f"{PD}/gt_{n}.json")) for n in ("iw_hub", "iw_hub_roboflow")}
new = {f"{v}_s{s}": Y + f"baseline_{d}_s{s}/weights/last.pt" for v, d in (("B", "b2_noreview_thr03"), ("D", "d2_synthetic_iwhub")) for s in range(3)}
from promote_if_better import predict_yolo
for name, w in new.items():
    o = f"{PD}/{name}.json"
    if os.path.exists(o): continue
    r = {"weights": w, "loco": predict_yolo(w, gt, lidx)[0]}
    for n, g in TS.items(): r[n] = predict_yolo(w, g, {5: 0})[0]
    json.dump(r, open(o, "w")); print("PRED", name, flush=True)
VAR = {"A": "recipe_a", "B": "B", "C": "recipe_g", "D": "D"}
CN = {c["id"]: c["name"] for c in gt["categories"]}; L = list(CN)
def bw(n, seed=0):
    rng = np.random.default_rng(seed); return [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(NB)]
BL = bw(len(gt["images"])); BT = {n: bw(len(g["images"])) for n, g in TS.items()}
def stats(name):
    r = json.load(open(f"{PD}/{name}.json")); out = {}
    m = PerImageMatches(gt, r["loco"])
    for c in L: out[CN[c]] = (m.ap50(c), np.array([m.ap50(c, b) for b in BL]))
    for n, g in TS.items():
        if n in r:
            m = PerImageMatches(g, r[n]); out[n] = (m.ap50(0), np.array([m.ap50(0, b) for b in BT[n]]))
    return out
S = {"base": stats("base")}
for v, p in VAR.items():
    for s in range(3): S[f"{v}{s}"] = stats(f"{p}_s{s}")
KEYS = [CN[c] for c in L] + list(TS)
base_mean = np.mean([S["base"][CN[c]][0] for c in L])
res = {"base": {k: S["base"][k][0] for k in KEYS if k in S["base"]}, "base_mean": base_mean, "variants": {}, "pairs": {}}
for v in VAR:
    seeds = []
    for s in range(3):
        e = S[f"{v}{s}"]; ap = {k: e[k][0] for k in KEYS}
        mean = np.mean([ap[CN[c]] for c in L])
        # gate vs base (G0): fail if any LOCO class CI entirely below -0.01; new-class floor 0.10 on both test sets
        ci = {CN[c]: list(np.nanpercentile(e[CN[c]][1] - S["base"][CN[c]][1], [2.5, 97.5])) for c in L}
        g0 = not any(ci[k][1] < -0.01 for k in ci) and all(ap[n] >= 0.10 for n in TS)
        seeds.append({"ap": ap, "mean": mean, "rel": mean / base_mean - 1, "gate_ci": ci, "gate_pass": g0})
    res["variants"][v] = seeds
for a, b in (("B", "C"), ("D", "C"), ("A", "C")):
    pr = {}
    for k in KEYS:
        rows = []
        for s in range(3):
            d = S[f"{a}{s}"][k][1] - S[f"{b}{s}"][k][1]
            rows.append({"d": S[f"{a}{s}"][k][0] - S[f"{b}{s}"][k][0], "ci": list(np.nanpercentile(d, [2.5, 97.5]))})
        pr[k] = rows
    res["pairs"][f"{a}-{b}"] = pr
json.dump(res, open(W + "/abcd.json", "w"), indent=1, default=float)
print("base mean %.4f" % base_mean)
for v in VAR:
    sd = res["variants"][v]
    print(v, "mean %.3f rel %+.1f%%" % (np.mean([x["mean"] for x in sd]), 100 * np.mean([x["rel"] for x in sd])),
          " ".join(f"{k[:8]}:{np.mean([x['ap'][k] for x in sd]):.3f}" for k in KEYS), "| gate", sum(x["gate_pass"] for x in sd), "/3")
for p, pr in res["pairs"].items():
    print("==", p)
    for k, rows in pr.items():
        sig = ["+" if r["ci"][0] > 0 else "-" if r["ci"][1] < 0 else "." for r in rows]
        print(f"  {k:18s} d " + " ".join(f"{r['d']:+.3f}" for r in rows) + "  sig " + "".join(sig))
