"""Restore a training batch from the archives listed in CHECKSUMS.csv.

Usage: python restore_batch.py <batch> <archive_dir> <output_dir>
Example: python restore_batch.py g_loco_train_pseudo ~/tese_dados_treino ./batches
Every image is checked against the SHA-256 in training_data/<batch>.csv.
"""
import csv, hashlib, os, sys, tarfile
name, arch, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(here, "training_data", name + ".csv"))))
with tarfile.open(os.path.join(arch, f"labels_{name}.tar.gz")) as tf:
    tf.extractall(out, filter="data")
root = os.path.abspath(os.path.join(out, name))
targets = {}
for r in rows:
    targets.setdefault(r["group"], {}).setdefault(r["sha256"], []).append((r["split"], r["file"]))
n = 0
for group, want in targets.items():
    with tarfile.open(os.path.join(arch, f"images_{group}.tar")) as tf:
        for m in tf:
            sha = os.path.splitext(os.path.basename(m.name))[0]
            if sha not in want:
                continue
            data = tf.extractfile(m).read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise SystemExit(f"corrupt image {m.name}")
            for split, f in want[sha]:
                d = os.path.join(root, "images", split)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f), "wb") as o:
                    o.write(data)
                n += 1
if n != len(rows):
    raise SystemExit(f"{n} of {len(rows)} images restored")
y = os.path.join(root, "data.yaml")
if os.path.exists(y):
    lines = [f"path: {root}\n" if l.startswith("path:") else l for l in open(y)]
    open(y, "w").writelines(lines)
print(f"{name}: {n} images restored and verified in {root}")
