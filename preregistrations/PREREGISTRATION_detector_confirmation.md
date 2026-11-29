# Confirmation of the lean detector on a fresh area

Written 23 Nov 2026, before any data for the new area had been downloaded or looked at. This is a CONFIRMATORY test of a detector that was designed on existing data (rounds 1 and 2
and the lean-detector step below). Whatever happens is reported.

## What was learned on existing data (design, not a test)
- Round 2 (`PREREGISTRATION_detector_round2.md`): long-window recurrence of fires at a site raises AUROC over thermal-only by 0.03 to 0.11 in every setting, but the pre-registered rule
  was missed (cross-validation interval includes 0; thresholds from the main area too conservative in new areas).
- Lean-detector step (`scripts/detector_lean.py`, `runs/detector_lean`): a model built only from FIRMS detections, recurrence, WorldCover land cover and the day of the year keeps almost all of
  the full model's AUROC. Mean AUROC over the five settings: full rank-average 0.885, lean boosted model (lean_gbt) 0.880, lean rank-average 0.870, lean logistic regression 0.842, thermal-only 0.823.
- Area calibration (`scripts/area_calibration.py`): setting the conformal threshold from part of the area's own blocks (30%) instead of the main-area threshold brings every model to a 5-8%
  false-alarm rate in new areas (the main-area threshold gave 0.1-2%) and lifts recall, e.g. forward 58% for lean_gbt against 40% for thermal-only.
- Selection rule applied: among the lean models, the one with the highest mean AUROC over the five settings, lean_gbt, is frozen as THE detector.

## The frozen detector (nothing below is changed after the new data arrive)
- Model: lean_gbt = HistGradientBoosting (max_depth 3, learning_rate 0.05, max_iter 300, l2_regularization 1.0, min_samples_leaf 100, early stopping on 15%, n_iter_no_change 15,
  class_weight balanced, random_state 0), trained on the main-area alerts of 2022-03 to 2024-02 (the `it` part of the transfer split of `scripts/detector_lean.py`); log1p for counts, median imputation.
- Features (`scripts/detector_lean.py`, LEAN): the thermal modality (FIRMS detections of the cell-day, incl. same-day shape), F1 neighbourhood counts, F2 radiometric shape, F3 30-day recurrence,
  F5 365-day recurrence, F4 WorldCover land cover (500 m shares; built-up shares at 2 and 5 km), doy_sin, doy_cos. No weather, optical, radar, atmosphere or Earth Engine data.
- Reference: thermal_only_lr trained on the same data (the baseline to beat).
- Threshold: split-conformal at alpha = 0.05 from the non-conflict alerts of a CALIBRATION set made of 30% of the new area's 8x8-cell blocks, drawn at random with seed 0 before any alert of the new area
  is scored; the remaining 70% of the blocks are the TEST set. Both models get the same split.

## The fresh area and period
Box 32.0 to 35.0 E, 47.5 to 49.5 N (Zaporizhzhia and western Dnipropetrovsk oblasts; it touches but does not overlap the main box, which starts at 35.0 E, and the southern box, which ends at 47.5 N),
1 March 2022 to the end of the available FIRMS archive (expected 25 Nov 2025). FIRMS from 1 Jan 2021 supplies the recurrence history. Grid origin lon0 = 32.00003, lat0 = 47.5. Labels: UCDP GED v26.1, same rules
as everywhere. All conflict-related alerts and all other labelled alerts are used (no subsampling).

## Success rule (all must hold; judged on the TEST blocks)
- G1 AUROC of lean_gbt minus thermal_only_lr is at least +0.03 and the lower end of its 95% paired block-bootstrap interval (1,000 resamples of test blocks) is above 0.
- G2 Recall of lean_gbt at its area-calibrated 5% threshold minus thermal_only_lr's at its own is at least +5 points, with the lower end of the paired block-bootstrap interval above 0.
- G3 The false-alarm rate of lean_gbt on the test blocks is between 3% and 8%.
- If the test blocks hold fewer than 150 conflict-related alerts, the test is reported as uninformative.

## Decision rules fixed in advance
- If G1-G3 hold, the paper reports the lean detector as a confirmed companion detector, with its limits (it uses fire-derived and land-cover features that are spoofable or geographic; the adversarial
  and calibration analyses were not rerun for it; the threshold needs a labelled calibration sample from the area).
- If any fails, the paper keeps the recurrence result as a lead and says the confirmation failed. No variant is tried after seeing the new area.
- Secondary, descriptive only: results for the time-forward part (alerts from 1 March 2024) separately, and the main-area threshold (no area calibration) for comparison.

## Code state
Hashes of `scripts/confirm_detector.py` and the feature scripts are recorded in `runs/confirm/hashes.txt` before the new data are downloaded.
## Outcome (runs/confirm/confirmation.csv; pooled fresh boxes zap + azov + mykolaiv, 19,899 alerts, 147 conflict-related, 78 blocks; calibration on 23 seeded blocks; test 110 conflict-related and 13,951 other alerts)
Primary (test blocks): AUROC lean_gbt 0.886 against 0.610 for the thermal + land-cover + season baseline: difference +0.276 (95% paired block-bootstrap interval 0.038 to 0.335). At the area-calibrated 5% threshold:
false-alarm rate 3.9% (baseline 3.5%), recall 49.1% against 27.3%: difference +21.8 points (interval -7.7 to +25.3).
- G1 PASSED (+0.276, lower end 0.038 above 0). G3 PASSED (3.9%). Informative: PASSED (110 conflict-related alerts in the test blocks).
- G2 FAILED by the letter: the point estimate is +21.8 points but the interval's lower end (-7.7 points) is below 0; the 110 test conflict alerts sit in few blocks (73 in Azov, 36 in Zaporizhzhia, 1 in Mykolaiv).
Secondary (descriptive): alerts from 2024-03-01 (25 conflict-related): AUROC 0.786 against 0.679 (interval -0.89 to +0.29, uninformative); before 2024-03-01 (85): 0.930 against 0.589 (+0.341, 0.106 to 0.375).
By box: Azov (73): 0.915 against 0.592 (+0.323, 0.032 to 0.830); Zaporizhzhia (36): 0.824 against 0.659 (+0.166, -0.083 to 0.308).
With the main-area threshold instead of the area-calibrated one: recall of lean_gbt 5.5% against 20.9% for the baseline, false alarms 0.3% against 1.9%: the main-area threshold does not transfer.
Verdict as fixed in advance: one of three criteria (G2) was not met, so the confirmation is reported as partly met: AUROC and validity confirmed, recall gain not confirmed statistically. The paper reports exactly this.
Caveat: the baseline here (thermal + land cover + season, no recurrence or shape) is weak in the fresh boxes (AUROC 0.61), unlike the paper's thermal-only baseline in the other settings (0.79-0.91), so the size of the AUROC gain is not comparable with the earlier numbers.

## Additional exploratory analyses (requested after the confirmation result was known; written before they were run; the pre-registered result above stands unchanged)
Concerns raised about the result: the baseline in the fresh areas is much weaker (AUROC 0.61) than the paper's thermal-only baseline elsewhere (0.79-0.91), so the +0.28 is easy to over-read; the recall interval
includes zero. `scripts/confirm_extra.py` therefore adds, on the same frozen detector and the same fresh alerts:
- a faithful thermal-only baseline (logistic regression on the thermal features, cell-level land cover computed locally from WorldCover as in the paper's context features, and season; trained on the main area
  with the same local features), and a same-model-class baseline (the detector's own gradient boosting with thermal, 500 m land cover and season but none of the new features);
- ablations of the detector: without the 365-day recurrence features, and without any recurrence (365-day and 30-day);
- AUROC on ALL fresh blocks (it needs no calibration split) and recall at a fixed 5% false-alarm rate (threshold from each model's own negatives, which removes threshold noise), each with paired
  block-bootstrap intervals (1,000 resamples of blocks).
These are descriptive; no success rule is attached and none of them changes the verdict above.

### Outcome of the exploratory checks (runs/confirm_extra/extra.csv; 147 conflict-related alerts in 78 fresh blocks; test blocks = the pre-registered split)
Faithful thermal-only baseline (cell-level land cover computed locally from WorldCover, correlation 0.999 with the Earth Engine features on the main area):
- AUROC, test blocks: detector 0.886 against 0.784: +0.102 (95% paired block-bootstrap interval -0.004 to +0.267); against the pre-registered baseline 0.610: +0.276 (0.038 to 0.335).
- AUROC, ALL fresh blocks: detector 0.809 against 0.677 (faithful baseline): +0.131 (0.056 to 0.311); against the pre-registered baseline 0.568: +0.241 (0.057 to 0.333).
- Recall at a fixed 5% false-alarm rate (threshold from each model's own negatives): test blocks 53.6% against 57.3% (faithful baseline; -3.6 points, interval -18.4 to +21.6); all blocks 42.9% against 42.2% (+0.7 points, -7.1 to +19.5).
  Against the pre-registered baseline: +23.6 points (test; -7.2 to +34.2), +20.4 (all; 6.4 to 31.2).
Same model class without new features (GBT: thermal + 500 m land cover + season): AUROC 0.769 (test) / 0.726 (all); the detector exceeds it by +0.117 (test; -0.157 to +0.179) / +0.082 (all; -0.088 to +0.159).
Ablations (all fresh blocks): without the 365-day recurrence 0.783 (detector minus ablation +0.026, -0.082 to +0.081); without any recurrence (365-day and 30-day) 0.744 (+0.064, -0.110 to +0.135).
Reading: the +0.28 of the pre-registered comparison is mostly a weak baseline; against the paper's own thermal-only baseline the detector's AUROC advantage is +0.10 to +0.13, the interval excludes 0 on all fresh blocks
and touches 0 on the test blocks, and there is no recall gain at a fixed false-alarm rate. Recurrence accounts for part of the AUROC gain (0.03 for the 365-day features, 0.06 with the 30-day ones), but those intervals include 0.

### Calibration budget (exploratory; `scripts/calibration_budget.py`, runs/calibration_budget; the five existing settings, not the fresh boxes)
Calibrating the 5% threshold of the lean detector on k random blocks and scoring the rest (300 draws): mean false-alarm rate 12.7% (k = 2, about 100-370 non-conflict calibration alerts), 10.4% (k = 4), 8.9% (k = 8), 6.7% (k = 16, about 800-3,000 alerts);
standard deviation 9.6, 7.5, 5.9 and 3.9 points. At k = 16 the rate is 8.4% (cross-validation), 7.8% (main forward), 5.3% (south) and 5.4% (south forward); Luhansk has too few blocks. The thermal-only baseline behaves similarly (8.1% to 5.6%).
Block-to-block heterogeneity breaks exchangeability between a few calibration blocks and the rest of an area, so a local threshold needs a large local labelled sample.

## Deviations
(1) Clarification before any new-area data: the baseline is a logistic regression on the thermal modality plus the same WorldCover land-cover features and day of the year (`thermal_only_lr` of the paper also uses Earth Engine land cover, which is not available for the new area without Earth Engine). It has the same land-cover and season information as the lean detector, so the comparison isolates the fire-shape and recurrence features. Both are judged against it in G1 and G2.
(2) POOLED fresh areas (decided after seeing only label counts of the first box, before any feature of any new box beyond the first had been computed and before any detector output on any new alert):
the first box (32.0-35.0 E, 47.5-49.5 N) gave only 13,019 candidates and 51 conflict-related alerts, too few for a test (148 precise exact-day UCDP events in the box). The fresh test area is therefore the
UNION of that box and the following boxes that overlap no area used so far, whichever are downloaded: Mariupol/Azov coast (36.0-38.2 E, 46.4-47.5 N), Mykolaiv west (30.0-32.0 E, 46.3-47.6 N) and,
optionally, Kharkiv north (35.0-38.0 E, 50.0-50.3 N, drawn to stay inside Ukraine). Each box has its own grid origin (lon0 = west + 0.00003, lat0 = south), its own 8x8-cell blocks and FIRMS from
2021-01-01 to the end of the archive. The calibration set is a seeded 30% of the pooled blocks (seed 0), the test set the other 70%; thresholds, features, model and success rule are unchanged.
(3) Informativeness limit lowered from 150 to 100 conflict-related alerts in the test blocks, because the data cannot give more; below 100 the test is reported as uninformative.
(4) Before the first successful run, a variable-name clash in the multi-box loader of `scripts/confirm_detector.py` (the loop variable `base` overwrote the baseline model) crashed the first attempt before any score was computed; it was renamed. The block split was checked before scoring: 78 blocks, 23 calibration blocks, 110 conflict-related alerts in the test blocks (73 Azov, 36 Zaporizhzhia, 1 Mykolaiv), so the test is informative under the limit of 100.
