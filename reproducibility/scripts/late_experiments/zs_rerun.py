"""Re-run MM-Grounding-DINO large (both public checkpoints) and SAM 3 on the same 150-image LOCO sample
with the same final prompts. All detections with score >= 0.05 are stored; thresholds are applied afterwards."""
import json, os, sys, time, torch
from PIL import Image
OUT = os.path.expanduser("~/claude_review_ctrl/zs_rerun"); os.makedirs(OUT, exist_ok=True)
g = json.load(open("loco_eval_results.json"))["gt"]
json.dump(g, open(f"{OUT}/gt.json", "w"))
cats = {c["id"]: c["name"] for c in g["categories"]}
P = {"small_load_carrier": "plastic crate", "forklift": "forklift", "pallet": "pallet",
     "stillage": "wire mesh crate", "pallet_truck": "pallet jack"}
LOW = 0.05
DEV = os.environ.get("ZS_DEV", "cuda")

def gdino(model_id, tag):
    import transformers
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    cls = transformers.GroundingDinoForObjectDetection if model_id.startswith("IDEA-Research/") else transformers.MMGroundingDinoForObjectDetection
    model = cls.from_pretrained(model_id).to(DEV).eval()
    labels = [P[n] for n in cats.values()]; lab2cat = {P[n]: c for c, n in cats.items()}
    per, joint = [], []; t0 = time.perf_counter()
    for k, im in enumerate(g["images"]):
        img = Image.open(im["path"].lstrip("/")).convert("RGB")
        # (a) one query per class, as SAM 3 is prompted
        for cid, n in cats.items():
            inp = proc(images=img, text=P[n] + ".", return_tensors="pt").to(DEV)
            with torch.no_grad(): out = model(**inp)
            d = proc.post_process_grounded_object_detection(out, threshold=LOW, text_threshold=LOW,
                    target_sizes=[img.size[::-1]], text_labels=[[P[n]]])[0]
            for b, s in zip(d["boxes"].tolist(), d["scores"].tolist()):
                per.append({"image_id": im["id"], "category_id": cid, "bbox": [b[0], b[1], b[2]-b[0], b[3]-b[1]], "score": s})
        # (b) all five phrases in one query (the setting of the earlier run)
        inp = proc(images=img, text=". ".join(labels) + ".", return_tensors="pt").to(DEV)
        with torch.no_grad(): out = model(**inp)
        d = proc.post_process_grounded_object_detection(out, threshold=LOW, text_threshold=LOW,
                target_sizes=[img.size[::-1]], text_labels=[labels])[0]
        for b, s, t in zip(d["boxes"].tolist(), d["scores"].tolist(), d["text_labels"]):
            m = [l for l in labels if l in t.lower()]
            if not m: continue
            joint.append({"image_id": im["id"], "category_id": lab2cat[max(m, key=len)], "bbox": [b[0], b[1], b[2]-b[0], b[3]-b[1]], "score": s})
        print(tag, k + 1, flush=True)
        if DEV == "cuda": torch.cuda.empty_cache()
    dt = (time.perf_counter() - t0) / len(g["images"])
    json.dump({"per_class": per, "joint": joint, "sec_per_image_total": dt}, open(f"{OUT}/{tag}.json", "w"))
    del model; torch.cuda.empty_cache()

def owl(model_id, tag):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    proc = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).to(DEV).eval()
    labels = [P[n] for n in cats.values()]; lab2cat = {P[n]: c for c, n in cats.items()}
    dets = []; t0 = time.perf_counter()
    for k, im in enumerate(g["images"]):
        img = Image.open(im["path"].lstrip("/")).convert("RGB")
        inp = proc(text=[labels], images=img, return_tensors="pt").to(DEV)
        with torch.no_grad(): out = model(**inp)
        d = proc.post_process_grounded_object_detection(out, threshold=LOW, target_sizes=[img.size[::-1]], text_labels=[labels])[0]
        for b, s, t in zip(d["boxes"].tolist(), d["scores"].tolist(), d["text_labels"]):
            dets.append({"image_id": im["id"], "category_id": lab2cat[t], "bbox": [b[0], b[1], b[2]-b[0], b[3]-b[1]], "score": s})
        print(tag, k + 1, flush=True)
    json.dump({"joint": dets, "sec_per_image_total": (time.perf_counter() - t0) / len(g["images"])}, open(f"{OUT}/{tag}.json", "w"))
    del model; torch.cuda.empty_cache()

def sam3(names=False):
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    proc = Sam3Processor(build_sam3_image_model(), confidence_threshold=LOW)
    dets = []; t0 = time.perf_counter()
    for k, im in enumerate(g["images"]):
        st = proc.set_image(Image.open(im["path"].lstrip("/")).convert("RGB"))
        for cid, n in cats.items():
            st = proc.set_text_prompt(prompt=(n.replace("_", " ") if names else P[n]), state=st)
            for b, s in zip(st["boxes"].cpu().tolist(), st["scores"].cpu().tolist()):
                dets.append({"image_id": im["id"], "category_id": cid, "bbox": [b[0], b[1], b[2]-b[0], b[3]-b[1]], "score": s})
        print("sam3", k + 1, flush=True)
        del st; torch.cuda.empty_cache()
    torch.cuda.synchronize()
    json.dump({"per_class": dets, "sec_per_image_total": (time.perf_counter() - t0) / len(g["images"])}, open(f"{OUT}/{'sam3_names' if names else 'sam3'}.json", "w"))

which = sys.argv[1]
if which == "sam3": sam3()
elif which == "sam3_names": sam3(names=True)
elif which.startswith("owlv2"): owl("google/" + which, which)
elif which.startswith("grounding-dino"): gdino("IDEA-Research/" + which, which)
else: gdino("openmmlab-community/" + which, which)
