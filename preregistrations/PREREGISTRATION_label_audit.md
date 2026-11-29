# Human label audit (Stage A only): analysis plan

Written 24 Nov 2026, after both annotators had finished and returned their sheets, but before the answer key had been joined to either sheet. The two annotators worked alone and blind to the label; the key (`label_audit/key.csv`) was never shown to them and not opened before this plan was fixed.

## Design as run (deviations from the original design are listed at the end)
- Sample: 80 alerts drawn at random (seed 0) within label class from the 156 alerts that had clear Sentinel-2 images before and after (class mix 50 UCDP-conflict, 20 UCDP-environmental, 10 static; list in `label_audit/audit_subset80_ids.csv`). The sample is stratified by label, so
  results are reported within each class and never pooled into an overall rate.
- Annotators: Maria Folina (annotator 1) and one other annotator (annotator 2), each judged all 80 alerts from before/after Sentinel-2 true-colour images, a close-up and two basemap views, using `label_audit/ANNOTATOR_GUIDE.md`.
  Cells: fire_or_burn_visible (yes, no, cannot_tell), land_context, likely_cause (agricultural, wildfire, industrial_static, military, unclear), confidence, notes. Answers: `label_audit/answers/sheet_A_annotator{1,2}.csv`.
- No pilot round and no calibration session were held.

## Analyses (all reported; no other analysis is part of the result)
- A1 Agreement between the annotators: raw agreement and Cohen's kappa (95% interval by resampling alerts, 2,000 draws) for fire_or_burn_visible, likely_cause (five categories) and likely_cause collapsed to {military, other cause, unclear}. The share of `unclear` answers of each annotator.
- A2 Label precision as a range, within each class. For UCDP-conflict alerts: the share rated `military` by both annotators (lower bound) and by at least one (upper bound), with Wilson 95% intervals on the lower bound. For UCDP-environmental alerts: the same for `military` (conflict fires that the
  label calls environmental) and the share rated agricultural or wildfire by both. For static alerts: the share rated industrial_static by both and by at least one. The share rated `unclear` by both, per class.
- A3 Confidence: raw agreement on the collapsed cause among alerts where both annotators gave at least `medium` confidence, against the rest.

## Predictions (judged after one run)
- P1: kappa for the collapsed cause is at least 0.40.
- P2: at most 20% of UCDP-conflict alerts are rated `military` by both annotators (ten-metre imagery rarely shows impact signs, so many conflict-labelled alerts will be `unclear`).
- P3: at most 10% of UCDP-environmental alerts are rated `military` by at least one annotator.

## Decision rules fixed in advance
- Results are reported as ranges, whatever they are. A low share of `military` among conflict-labelled alerts is not read as "the labels are wrong": imagery of this resolution cannot confirm a military cause, so it is reported as an upper bound on what the images can show.
- If P1 fails, the paper says the visual reading is not reliable enough to support a precision estimate and reports the audit as a feasibility result only.
- Annotator disagreement is reported as such and not resolved by adjudication.

## Code state
`scripts/label_audit_analyse_A.py` is hashed in `runs/label_audit/hashes.txt` before it is run. The two answer sheets are hashed there too.

## Deviations from the original design
Stage B (the reported event text shown to the annotators) was not run. The sample is 80 alerts (originally 160), the annotators had no pilot round, and four alerts without clear imagery were excluded before sampling (`label_audit/for_annotator1/viewer_A/excluded_no_usable_imagery.csv`; 2.5% of the original 160).
Annotator 2 received a first version of the page that listed 50 of the 80 alerts; they received the full 80 afterwards and completed all of them.

## Outcome (run once, 24 Nov 2026; `runs/label_audit/`, hashes in `runs/label_audit/hashes.txt`)
- A1 agreement (n=80): fire_or_burn_visible raw 0.47, kappa 0.05 (-0.09 to 0.21); likely_cause raw 0.50, kappa 0.12 (0.00 to 0.24); collapsed cause raw 0.54, kappa 0.13 (0.00 to 0.28).
  Share `unclear`: annotator 1 47%, annotator 2 85%. Fire visible "yes": 44% and 12%. Only 9 alerts were decided (not `unclear`) by both; agreement among those 0.56.
- A2 precision range: UCDP-conflict (n=50): `military` by both 0 (Wilson 0 to 7%), by at least one 1 (2%); agricultural or wildfire by both 6 (12%), by at least one 22 (44%); `unclear` by both 25 (50%).
  UCDP-environmental (n=20): `military` by both 0, by at least one 1 (5%); agricultural or wildfire by both 2 (10%), by at least one 13 (65%). Static (n=10): `military` by both 0, by at least one 5 (50%); industrial_static by either 0.
- A3 confidence: agreement on the collapsed cause 0.57 where both gave at least medium confidence (n=61), 0.42 otherwise (n=19).
- Predictions: P1 NOT MET (kappa 0.13). P2 MET (0% rated military by both). P3 MET (5%).
- Reading (as pre-committed): P1 failed, so the audit is a feasibility result only, not an estimate of label precision. The two annotators agreed little; annotator 2 answered `unclear` for 85% of alerts and annotator 1 for 47%, so they used the scale very differently.
  The images (10 m optical) rarely show impact signs: one of 50 conflict-labelled alerts was rated `military` by either annotator, so the images neither confirm nor refute the labels. Neither annotator saw a pattern of conflict fires among the environmental alerts (1 of 20 rated `military` by either).
- Limits: 80 alerts, no pilot or calibration round, a first version of annotator 2's page that listed 50 alerts, stratified sampling, and the answer key was joined only after this plan was fixed.
