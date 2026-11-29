# Better detector from sensor and shape features: analysis plan

Written 23 Nov 2026, before any of the new features had been computed or any model using them had been trained or scored. Anything not listed here, or done
differently, is reported as a deviation. All choices below are fixed now.

## Why
The layer's score matches thermal-only logistic regression at attributing a fire to conflict (AUROC 0.75 against 0.79 in cross-validation; equal in the newer
settings), and gradient boosting has no consistent edge. The existing features describe a cell-day (detection count, FRP, same-day spread, persistence, neighbours among the
8 adjacent cells). Three groups of richer descriptors of the fire itself, all computed from the FIRMS detections alone (no labels, no other sensor), might separate
conflict-related alerts better. This test asks whether they do. It does not use event data or any location prior, so a gain would still be a property of the sensor evidence.

## Features (fixed; computed by `scripts/build_extra_features.py`, VIIRS S-NPP and NOAA-20 detections only)
- F1 multi-scale neighbourhood (9 features): for radius r in {5, 10, 25} km around the alert's cell centre: number of VIIRS detections on the alert day; their summed FRP; and
  the number of detections on the previous three days.
- F2 radiometric shape (5 features): over the VIIRS detections inside the alert's cell on the alert day: mean and maximum brightness temperature (channel I4), mean I5 brightness
  temperature, the mean I4-I5 difference, and the mean pixel footprint (scan x track).
- F3 recurrence (3 features): within 2.5 km of the cell centre over the previous 30 days: number of distinct days with a detection, number of detections, and the night share.
  A 30-day window is used because every dataset has 30 days of FIRMS lead-in before its first alert.

## Models and comparison (fixed)
- gbt_plus: gradient boosting with the existing hyper-parameters of the `gbt_all` baseline (HistGradientBoosting, 300 iterations, learning rate 0.06, class-weight balanced, seed 0),
  on all existing features plus F1-F3. No tuning.
- Reference models, same data and splits: thermal_only_lr (the baseline to beat), gbt_all (same model without F1-F3, which isolates the features), context_only_lr.
- Escalation uses a split-conformal threshold per model at alpha = 0.05 on the inner calibration fold, as everywhere else.
- Settings: nested blocked cross-validation on the main period (5 outer folds, as in `scripts/cv_experiment.py`, AUROC pooled out of fold) and the transfer recipe (train on the
  main period, calibrate on its fold 0, no retuning) on the main-area forward test, southern area 2022-24, Luhansk and the southern forward test.
- Metrics: AUROC (conflict versus rest) with paired block-bootstrap intervals for the difference between models; false-alarm rate and recall at the 5% threshold.

## Predictions and success rule (judged after scoring)
- D1 Detector advantage. AUROC of gbt_plus minus thermal_only_lr is at least +0.03, with the lower end of its 95% paired block-bootstrap interval above 0, in the
  cross-validation AND in at least three of the four transfer settings.
- D2 Validity. The false-alarm rate of gbt_plus at the 5% threshold is between 2% and 8% in every setting.
- D3 The features matter. AUROC of gbt_plus minus gbt_all is at least +0.02 with the lower interval end above 0 in the cross-validation; otherwise any gain is the model class, not the features.
- D4 Recall. Pooled cross-validation recall of gbt_plus at the 5% threshold is at least 3 points above thermal_only_lr's.

## Decision rules fixed in advance
- If D1 fails, the paper says the layer has no detector advantage and the null stands. No further feature group, radius, window or model is tried to rescue it; any later
  exploration is labelled exploratory and reported with the number of variants tried.
- If D1 holds, gbt_plus is reported as an improved score for the layer, with the caveats: it reads thermal-derived features (spoofable) and the adversarial and calibration
  analyses were not rerun for it, and feature importances are reported to show whether it relies on geography or season.
- All four predictions and all outcomes are reported.

## Not tested
Event or location priors (recent nearby events, distance to the front), other sensors' new features, hyper-parameter search, deep models, adversarial robustness of gbt_plus.

## Code state
Hashes of `scripts/build_extra_features.py` and `scripts/detector_eval.py` are recorded in `runs/detector/hashes.txt` before any model is trained.

## Outcome (runs/detector/results.csv, paired_differences.csv, importance_gbt_plus.csv)
AUROC of gbt_plus minus thermal_only_lr (95% paired block-bootstrap interval): cross-validation +0.018 (-0.039 to +0.079); forward +0.068 (0.004 to 0.124); south 2022-24 +0.034 (-0.025 to 0.075);
Luhansk +0.090 (0.030 to 0.237, 58 conflict alerts); south forward -0.013 (-0.042 to +0.023). gbt_plus minus gbt_all: CV +0.035 (0.005 to 0.066); forward +0.034 (0.022 to 0.049); south +0.013; Luhansk -0.016;
south forward +0.035 (0.018 to 0.095).
- D1 FAILED: the cross-validation difference is below +0.03 and its interval includes 0; only two of the four transfer settings (forward, Luhansk) meet the rule.
- D2 FAILED: the false-alarm rate of gbt_plus at the 5% conformal threshold is 5.6% in cross-validation but 0.9% forward, 0.1% south, 0.4% Luhansk and 0.3% south forward (the gradient-boosting
  threshold does not transfer: scores shift, so almost nothing is escalated).
- D3 PASSED: the new features help gradient boosting (+0.035 over gbt_all in CV, interval 0.005 to 0.066).
- D4 FAILED: recall of gbt_plus at the 5% threshold is 20.9% against 22.1% for thermal_only_lr in CV (-1.2 points), and lower in the transfer settings (-11 to -32 points) because of the miscalibration.
- Permutation importance (calibration fold): the largest AUROC drops are the recurrence features rec30_night (0.054) and rec30_days (0.051), then forest fraction (0.031), nbr25_p3 (0.030) and
  existing persistence (0.027): the gain comes from recurrence at a site, not from the radiometric features.
Summary: richer features raise gradient boosting's AUROC, but not reliably above the simple thermal baseline, and the escalation threshold does not transfer. As fixed in advance, the paper says
the layer has no detector advantage; no further features, radii, windows or models were tried.

## Deviations
None.

