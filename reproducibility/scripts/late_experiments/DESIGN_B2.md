# Variant B (no human review) — design fixed before training, 2026-12-10

Question (supervisor, variant 2): does the human review matter when old classes are pseudo-labelled?

Comparison: B vs recipe g (= variant C, "with review"; existing runs baseline_g_loco_train_pseudo_s{0,1,2}).
Variant A (= recipe a) is reused as the forgetting reference. Variant D (synthetic) waits for the supervisor.

B batch (baseline_batches/b2_noreview_thr03), built by make_b.py:
- identical to the recipe-g batch except for the platform frames and their copy-paste images
- platform pool: SAM 3 ("yellow robot platform") at 0.3 without review = 83 frames approved at 0.5
  + 74 candidates between 0.3 and 0.5 (14 candidates of the held-out day 5 Oct excluded) = 157 frames
- 83 frames drawn with seed 0, split 66 train / 17 val as in recipe g
- 41 of the 83 are candidates, 37 of which the operator rejected in a separate review (wrong boxes);
  the review decisions are NOT used in B, only reported
- old classes on these frames: teacher loco_full_v3 (same as recipe g, verified on shared frames)
- copy-paste regenerated from the 66 B train frames onto the same 660 replay images (201 images)
- 40 environment frames of recipe g are now B platform frames and were removed as environment frames
- train images 2,928 (recipe g: 2,965), val 187 (same)

Training: exactly as recipe g — run_finetune.finetune(batch 8, 30 epochs, patience 0, imgsz 960,
seeds 0, 1, 2, weights of the last epoch), base loco_full_v3.

Evaluation: as recipe g — LOCO val (5 classes, AP50), platform on the 30 lab frames and the 50 Roboflow
images; later also on the hand-corrected 88 frames of 2 Nov once they exist (no retraining).
Paired bootstrap (1000 resamples, seed 0) between B and g of the same seed, per class.

Criterion: an effect of the review is demonstrated for a class if the 95 % interval of the paired
difference (g − B) excludes zero in the same direction in at least two of three seeds.
All results are reported, including null results.

# Variant D (synthetic iw_hub images) — design fixed before training, 2026-12-10

Question (supervisor, variant 4): do synthetic images of the new class help in continual learning?
The supervisor's dataset owner confirmed that the Isaac Sim class "transporter" is the iw_hub.

Comparison: D vs recipe g (= C), same seeds 0, 1, 2.
D batch (baseline_batches/d2_synthetic_iwhub), built by make_d.py: the recipe-g batch unchanged
(2,965 train, 187 val) + the 90 renders that contain the transporter, in train only (3,055 train).
Labels of the renders: their ground truth — 90 transporter boxes as iw_hub and 228 boxes of the five
LOCO classes (conversion of loco_synthetic_mix.py), so that no rendered object becomes background.
Copy-paste is not regenerated (identical to recipe g).
Training and evaluation as for B. Main interest: platform AP50 on the 50 Roboflow images (other camera)
and on the corrected 88 frames of 2 Nov; known classes on LOCO val.
Criterion as for B: demonstrated if the 95 % interval of the paired difference (D − g) excludes zero
in the same direction in at least two of three seeds. All results are reported.
