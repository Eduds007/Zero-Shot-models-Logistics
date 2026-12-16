"""Blind set for Claude's judgement of review candidates. Writes rendered frames with anonymous ids and
contact sheets; the operator's decisions go to key.json, which is not read until all verdicts exist."""
import json, os, random, sqlite3, statistics, torch
from PIL import Image, ImageDraw, ImageFont
P = os.path.expanduser("~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline")
OUT = os.path.expanduser("~/claude_review_ctrl/judge"); os.makedirs(OUT + "/frames", exist_ok=True); os.makedirs(OUT + "/sheets", exist_ok=True)
c = sqlite3.connect(P + "/pipeline.db")
items = []
# robotic arm: every frame the operator reviewed (mean confidence 0.5-0.85); boxes regenerated with SAM 3 at 0.5
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
torch.backends.cuda.matmul.allow_tf32 = True; torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
proc = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.5)
arm = c.execute("select local_path, review_status from frames where class_name='robotic_arm' and review_status in ('approved','rejected') and sam3_mean_confidence<=0.85").fetchall()
agree = []
for path, st in arm:
    s = proc.set_text_prompt(prompt="robotic arm", state=proc.set_image(Image.open(path).convert("RGB")))
    boxes = s["boxes"].cpu().tolist()
    stem = os.path.splitext(os.path.basename(path))[0]
    lp = f"{P}/approved_pending_training/robotic_arm/labels/{stem}.txt"
    if os.path.exists(lp): agree.append(sum(1 for l in open(lp) if l.strip()) == len(boxes))
    items.append({"set": "arm", "class": "robotic arm", "path": path, "boxes": boxes, "human": st})
    torch.cuda.empty_cache()
# yellow robot platform: frames reviewed in September (boxes as stored) and the low-threshold candidates (boxes >= 0.3)
for path, st in c.execute("select local_path, review_status from frames where class_name='iw_hub' and review_status='approved' and sam3_mean_confidence<=0.85").fetchall():
    stem = os.path.splitext(os.path.basename(path))[0]; W, H = Image.open(path).size; b = []
    for l in open(f"{P}/approved_pending_training/iw_hub/labels/{stem}.txt"):
        _, cx, cy, w, h = map(float, l.split()); b.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    items.append({"set": "platform_sep", "class": "yellow robot platform", "path": path, "boxes": b, "human": st})
L = os.path.expanduser("~/claude_review_ctrl/iwhub_lowthr")
appr = set(open(L + "/approved.txt").read().split())
for f in json.load(open(L + "/sam3_all_boxes.json"))["frames"]:
    s = [x for x in f["scores"] if x >= 0.3]
    if f["sam3_status"] != "reject" or not s or statistics.mean(s) <= 0.3: continue
    stem = os.path.splitext(os.path.basename(f["path"]))[0]
    items.append({"set": "platform_lowthr", "class": "yellow robot platform", "path": f["path"],
                  "boxes": [b for b, sc in zip(f["boxes"], f["scores"]) if sc >= 0.3], "human": "approved" if stem in appr else "rejected"})
random.Random(7).shuffle(items)
try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
except Exception: font = ImageFont.load_default()
for k, it in enumerate(items):
    it["id"] = f"F{k + 1:03d}"
    im = Image.open(it["path"]).convert("RGB"); d = ImageDraw.Draw(im)
    for b in it["boxes"]: d.rectangle(b, outline=(255, 0, 255), width=6)
    im.thumbnail((960, 960)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 520, 48], fill="black"); d.text((8, 6), f"{it['id']}  {it['class']}", fill="white", font=font)
    im.save(f"{OUT}/frames/{it['id']}.jpg", quality=88)
json.dump([{k: it[k] for k in ("id", "set", "class", "path", "boxes", "human")} for it in items], open(OUT + "/key.json", "w"))
json.dump([{"id": it["id"], "class": it["class"], "n_boxes": len(it["boxes"])} for it in items], open(OUT + "/public.json", "w"))
# contact sheets, 4 frames each (2 x 2), in id order
ids = [it["id"] for it in items]
for p in range(0, len(ids), 4):
    tiles = [Image.open(f"{OUT}/frames/{i}.jpg") for i in ids[p:p + 4]]
    w, h = 960, 540; sheet = Image.new("RGB", (2 * w, 2 * h), "white")
    for j, t in enumerate(tiles):
        t = t.resize((w, int(t.height * w / t.width))); sheet.paste(t, ((j % 2) * w, (j // 2) * h))
    sheet.save(f"{OUT}/sheets/S{p // 4 + 1:02d}.jpg", quality=85)
print("frames", len(items), "sheets", (len(ids) + 3) // 4, "arm approved-label box counts equal", sum(agree), "/", len(agree))
