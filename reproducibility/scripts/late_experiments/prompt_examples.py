"""SAM3 on LOCO images with class names vs refined prompts (same settings as sam3_v1 / sam3_v6 of eval_loco.py)."""
import json, collections, os, sys
import torch
from PIL import Image, ImageDraw, ImageFont
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

OUT = os.path.expanduser("~/claude_review_ctrl/prompt_examples"); os.makedirs(OUT, exist_ok=True)
g = json.load(open("loco_eval_results.json"))["gt"]   # a 150-image LOCO sample with human boxes
cats = {c["id"]: c["name"] for c in g["categories"]}
NAMES = {"small_load_carrier": "small load carrier", "forklift": "forklift", "pallet": "pallet",
         "stillage": "stillage", "pallet_truck": "pallet truck"}
REFINED = {"small_load_carrier": "plastic crate", "forklift": "forklift", "pallet": "pallet",
           "stillage": "wire mesh crate", "pallet_truck": "pallet jack"}
COL = {"small_load_carrier": (0, 101, 189), "forklift": (227, 114, 34), "pallet": (162, 173, 0),
       "stillage": (152, 0, 170), "pallet_truck": (220, 0, 0)}
SHORT = {"small_load_carrier": "SLC", "forklift": "forklift", "pallet": "pallet", "stillage": "stillage", "pallet_truck": "pallet truck"}

cnt = collections.defaultdict(collections.Counter); gtb = collections.defaultdict(list)
for a in g["annotations"]:
    n = cats[a["category_id"]]; cnt[a["image_id"]][n] += 1; gtb[a["image_id"]].append((n, a["bbox"]))
imgs = {i["id"]: i for i in g["images"]}
def score(i, w):
    c = cnt[i]; return sum(min(c[k], cap) * wt for k, (cap, wt) in w.items())
pick_a = max(imgs, key=lambda i: score(i, {"small_load_carrier": (8, 1), "stillage": (4, 2), "pallet": (6, 0.2)}))
pick_b = max((i for i in imgs if i != pick_a), key=lambda i: score(i, {"pallet_truck": (3, 3), "stillage": (3, 1), "small_load_carrier": (5, 0.5)}))
picks = [pick_a, pick_b] + [int(x) for x in sys.argv[1:]]

torch.backends.cuda.matmul.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
proc = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.5)

def run(state, prompts, refined):
    out = []
    for cn, p in prompts.items():
        thr = 0.05 if (refined and cn == "forklift") else 0.5
        proc.set_confidence_threshold(thr)
        state = proc.set_text_prompt(prompt=p, state=state)
        b = state["boxes"].cpu().tolist(); s = state["scores"].cpu().tolist()
        if refined and cn == "forklift" and len(s) > 2:
            o = sorted(range(len(s)), key=lambda k: -s[k])[:2]; b = [b[k] for k in o]; s = [s[k] for k in o]
        out += [(cn, x, sc) for x, sc in zip(b, s)]
    return out

try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22); fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
except Exception: font = fs = ImageFont.load_default()

def panel(im, boxes, title, xywh):
    p = im.copy(); d = ImageDraw.Draw(p)
    c = collections.Counter()
    for cn, b, *sc in boxes:
        x0, y0, x1, y1 = (b[0], b[1], b[0] + b[2], b[1] + b[3]) if xywh else b
        d.rectangle([x0, y0, x1, y1], outline=COL[cn], width=3); c[cn] += 1
        if sc: d.text((x0 + 3, y0 + 2), f"{sc[0]:.2f}", fill=COL[cn], font=fs)
    W = p.width; bar = Image.new("RGB", (W, 74), "white"); db = ImageDraw.Draw(bar)
    db.text((10, 6), title, fill="black", font=font)
    x = 10
    for cn in NAMES:
        t = f"{SHORT[cn]}: {c[cn]}"; db.rectangle([x, 46, x + 14, 60], fill=COL[cn]); db.text((x + 20, 43), t, fill="black", font=fs); x += 40 + int(db.textlength(t, font=fs))
    full = Image.new("RGB", (W, p.height + 74), "white"); full.paste(bar, (0, 0)); full.paste(p, (0, 74)); return full

summary = []
for i in picks:
    meta = imgs[i]; im = Image.open(meta["path"].lstrip("/")).convert("RGB")
    st = proc.set_image(im); a = run(st, NAMES, False)
    st = proc.set_image(im); b = run(st, REFINED, True)
    ps = [panel(im, gtb[i], "Human labels (LOCO)", True),
          panel(im, a, "SAM 3, class names as prompts", False),
          panel(im, b, "SAM 3, refined prompts", False)]
    W = sum(p.width for p in ps) + 20; H = ps[0].height
    canvas = Image.new("RGB", (W, H), "white"); x = 0
    for p in ps: canvas.paste(p, (x, 0)); x += p.width + 10
    fn = f"{OUT}/example_{meta['file_name'].replace(',', '_').rsplit('.', 1)[0]}.jpg"; canvas.save(fn, quality=90)
    summary.append({"image": meta["path"], "gt": dict(cnt[i]), "names": dict(collections.Counter(x[0] for x in a)), "refined": dict(collections.Counter(x[0] for x in b)), "file": fn})
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))
