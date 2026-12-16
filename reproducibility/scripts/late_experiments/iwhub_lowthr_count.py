import json, os, collections, statistics, sys
from PIL import Image, ImageDraw
D = os.path.expanduser("~/claude_review_ctrl/iwhub_lowthr")
F = json.load(open(f"{D}/sam3_all_boxes.json"))["frames"]
print("frames scanned:", len(F), collections.Counter((f["sam3_status"], f["review_status"]) for f in F))
def gate(f, bar):
    s = [x for x in f["scores"] if x >= bar]
    m = statistics.mean(s) if s else 0.0
    return m, len(s)
for bar in (0.2, 0.3, 0.4, 0.5):
    new = [f for f in F if f["sam3_status"] == "reject" and gate(f, bar)[0] > bar]
    old = [f for f in F if f["sam3_status"] == "pass" and f["review_status"] == "approved" and gate(f, bar)[0] > bar]
    band = collections.Counter("auto>=.85" if gate(f, bar)[0] > .85 else "review" for f in new)
    print(f"bar {bar}: new candidates {len(new)} {dict(band)} | old approved still passing {len(old)}/83")
bar = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
new = sorted([f for f in F if f["sam3_status"] == "reject" and gate(f, bar)[0] > bar], key=lambda f: -gate(f, bar)[0])
os.makedirs(f"{D}/preview_{bar}", exist_ok=True)
tiles = []
for f in new:
    im = Image.open(f["path"]).convert("RGB"); d = ImageDraw.Draw(im)
    for b, s in zip(f["boxes"], f["scores"]):
        if s >= bar: d.rectangle(b, outline=(255, 0, 0), width=5); d.text((b[0] + 4, b[1] + 4), f"{s:.2f}", fill=(255, 0, 0))
    im.thumbnail((480, 480)); d = ImageDraw.Draw(im); d.rectangle([0, 0, 200, 18], fill="white")
    d.text((3, 3), f"id {f['id']} mean {gate(f, bar)[0]:.2f}", fill="black"); tiles.append(im)
for p in range(0, len(tiles), 20):
    page = tiles[p:p + 20]; w, h = page[0].size; cols = 4; rows = (len(page) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for i, t in enumerate(page): sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    sheet.save(f"{D}/preview_{bar}/sheet_{p // 20:02d}.jpg", quality=85)
print("sheets:", (len(tiles) + 19) // 20)
