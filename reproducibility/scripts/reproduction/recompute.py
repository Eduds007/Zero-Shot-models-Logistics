"""Reproducibility check, level 1: recompute AP50 (COCOeval) and the gate (paired bootstrap)
from the stored raw predictions. CPU only, reads the pipeline, writes only next to this file."""
import os, sys, json, io, contextlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from concurrent.futures import ProcessPoolExecutor, as_completed
P = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"); sys.path.insert(0, P)
sys.dont_write_bytecode = True
PD = os.path.expanduser("~/claude_review_ctrl/preds"); HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE + "/recomputed"; os.makedirs(OUT, exist_ok=True)
def one(name):
    o = f"{OUT}/{name}.json"
    if os.path.exists(o): return name, json.load(open(o))
    import promote_if_better as pb
    from two_model_gate import PerImageMatches, paired_bootstrap
    r = json.load(open(f"{PD}/{name}.json")); gt = json.load(open(PD + "/gt_loco.json"))
    cn = {c["id"]: c["name"] for c in gt["categories"]}
    with contextlib.redirect_stdout(io.StringIO()):
        res = {"ap": {cn[k]: float(v) for k, v in pb.ap50_per_category(gt, r["loco"]).items()}}
        for n in ("iw_hub", "iw_hub_roboflow", "robotic_arm"):
            if n in r:
                g = json.load(open(f"{PD}/gt_{n}.json")); res["ap"][n] = float(list(pb.ap50_per_category(g, r[n]).values())[0])
        if name != "base":
            b = json.load(open(PD + "/base.json"))
            mc, mb = PerImageMatches(gt, r["loco"]), PerImageMatches(gt, b["loco"])
            res["ci"] = {cn[c]: [float(x) for x in paired_bootstrap(mb, mc, c, c)[2:]] for c in cn}
            res["failed"] = [k for k, v in res["ci"].items() if v[1] < -0.01]
    json.dump(res, open(o, "w"), indent=1); return name, res
if __name__ == "__main__":
    names = sorted(f[:-5] for f in os.listdir(PD) if not f.startswith("gt_"))
    pri = ["base"] + [n for n in names if n.startswith(("recipe_g", "real_"))]
    names = pri + [n for n in names if n not in pri]
    with ProcessPoolExecutor(3) as ex:
        fs = {ex.submit(one, n): n for n in names}
        for f in as_completed(fs):
            try: n, r = f.result(); print(n, {k: round(v, 3) for k, v in r["ap"].items()}, "FAILED", r.get("failed"), flush=True)
            except Exception as e: print("ERROR", fs[f], repr(e), flush=True)
    print("ALL DONE", flush=True)
