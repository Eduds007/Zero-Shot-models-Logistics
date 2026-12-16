# Claude as reviewer — design fixed before training, 2026-12-10

Question: can the blind judgement of Claude replace the human review of the new class?

Agreement (already measured, judge/score.json): 249 of 290 reviewed frames; on the 161 blind arm frames
125 of 161 (kappa 0.55), Claude stricter (35 human approvals rejected, 1 human rejection approved).

Training comparison (claude_review.py), identical to the controlled review study (review_ctrl.py) except for the
selection of arm frames:
- human: 70 frames drawn from the 107 human-approved trainable arm frames
- claude: 70 drawn from the 74 trainable frames Claude approved (73 + 1 frame approved directly by SAM 3, never reviewed)
- unreviewed: 70 drawn from all 140 SAM 3-accepted trainable frames
- new draw per seed, Random(2000 + seed), seeds 0-4; 70 instead of 86 frames because the claude pool has 74 frames,
  so the human and unreviewed arms of the earlier study are trained again with 70 frames
- everything else: fixed batch of the real round, teacher = original LOCO model, 30 epochs, last.pt

Primary: arm AP50 on the human-corrected arm test set; paired bootstrap claude - human per seed.
Claude counts as a substitute if the lower bound of the 95 % interval of (claude - human) lies above -0.03
in at least 4 of 5 seeds (non-inferiority margin 0.03).
Secondary: claude - unreviewed and human - unreviewed (benefit if significant in >= 4 of 5 seeds),
known classes, arm false positives on LOCO val (confidence >= 0.5). All results are reported.
