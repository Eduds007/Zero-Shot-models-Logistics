# Reproducibility package

Results, decisions and training data behind the thesis. `INDEX.csv` links the main result tables and figures to their result files and scripts.

| Path | Content |
|---|---|
| `results/`, `scripts/` | Late experiments and reproduction check (adapt the paths in the scripts) |
| `review/` | Decisions of the operator, the review agent and the blind second review |
| `training_data/`, `CHECKSUMS.csv` | Images of each batch; SHA-256 of archives and weights |
| `environment/` | Package versions |
| `incomplete/` | Experiment q7, stopped after two of five seeds; not in the thesis |

## Restore a training batch

Download the archives from the release [`training-data-v1`](https://github.com/Eduds007/Zero-Shot-models-Logistics/releases/tag/training-data-v1), then:

    python restore_batch.py g_loco_train_pseudo <archive_dir> <output_dir>

Available: recipes a to h, variants B (`b2_noreview_thr03`) and D (`d2_synthetic_iwhub`), the offline arm experiment and the real round. `images_loco_unannotated.tar` is only needed for recipe f.

## Reproduced

- **Recipe g, three seeds:** identical batch and bitwise identical weights.
- **AP50 of 69 models:** identical when recomputed from the stored predictions.
- All other experiments were only compared with their stored results.

**Do not run `dataset/pipeline/baselines.py` to reproduce the thesis:** it overwrites the stored batch and uses the current production model as teacher. Use `scripts/reproduction/rebuild_g_gpu2.py`, which also fixes the random state.

Sources: [LOCO](https://github.com/tum-fml/loco) (CC0 1.0), Isaac Sim renders by Vidal Soroa, robot frames from the laboratory.
