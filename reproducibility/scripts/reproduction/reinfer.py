"""Level 2: run the stored weights again (CPU, same image chunks of 32) and compare AP50 with the stored values."""
import os, sys, json, io, contextlib, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""; sys.dont_write_bytecode = True
P = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline"); sys.path.insert(0, P)
H = os.path.dirname(os.path.abspath(__file__)); PD = os.path.expanduser("~/claude_review_ctrl/preds"); os.makedirs(H + "/reinfer", exist_ok=True)
import torch; torch.set_num_threads(6)
import db, promote_if_better as pb
gt = json.load(open(PD + "/gt_loco.json")); cn = {c["id"]: c["name"] for c in gt["categories"]}; ci = {v: k for k, v in cn.items()}
lidx = {c["class_idx"]: ci[c["name"]] for c in db.loco_classes(db.load_class_registry())}
for name in ("base", "recipe_g_s0", "real_s0"):
    old = json.load(open(f"{PD}/{name}.json")); w = old["weights"]; t = time.time(); out = {}
    for n, g, idx in (("loco", gt, lidx), ("iw_hub", None, {5: 0}), ("iw_hub_roboflow", None, {5: 0}), ("robotic_arm", None, {6: 0})):
        if n not in old: continue
        g = g or json.load(open(f"{PD}/gt_{n}.json")); r, _ = pb.predict_yolo(w, g, idx, device="cpu")
        with contextlib.redirect_stdout(io.StringIO()): a, b = pb.ap50_per_category(g, r), pb.ap50_per_category(g, old[n])
        for k in a: out[cn[k] if n == "loco" else n] = (round(b[k], 5), round(a[k], 5))
        out["n_" + n] = (len(old[n]), len(r))
    json.dump(out, open(f"{H}/reinfer/{name}.json", "w"), indent=1)
    print(name, w, f"{time.time()-t:.0f}s (stored, new):", out, flush=True)
print("REINFER DONE", flush=True)
