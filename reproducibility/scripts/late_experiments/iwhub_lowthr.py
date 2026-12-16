"""SAM 3 with the platform prompt on every recorded iw_hub frame, keeping all boxes with score >= 0.05.
Read-only with respect to the pipeline: nothing in pipeline.db is changed."""
import json, os, sqlite3, time, torch
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
P = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline")
OUT = os.path.expanduser("~/claude_review_ctrl/iwhub_lowthr"); os.makedirs(OUT, exist_ok=True)
prompt = [c for c in json.load(open(f"{P}/class_registry.json"))["classes"] if c["name"] == "iw_hub"][0]["prompt"] \
    if isinstance(json.load(open(f"{P}/class_registry.json")), dict) else "yellow robot platform"
rows = sqlite3.connect(f"{P}/pipeline.db").execute(
    "select id, local_path, sam3_status, review_status, sam3_mean_confidence from frames where class_name='iw_hub' order by id").fetchall()
torch.backends.cuda.matmul.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
proc = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.05)
res = []; t0 = time.time()
for k, (fid, path, st, rv, mc) in enumerate(rows):
    if not os.path.exists(path): continue
    s = proc.set_image(Image.open(path).convert("RGB"))
    s = proc.set_text_prompt(prompt=prompt, state=s)
    res.append({"id": fid, "path": path, "sam3_status": st, "review_status": rv, "old_mean_conf": mc,
                "boxes": s["boxes"].cpu().tolist(), "scores": s["scores"].cpu().tolist()})
    del s; torch.cuda.empty_cache()
    if k % 50 == 0: print(k, len(rows), round(time.time() - t0), flush=True)
json.dump({"prompt": prompt, "frames": res}, open(f"{OUT}/sam3_all_boxes.json", "w"))
print("done", len(res))
