# Detector, round 2: long-window recurrence, regularised and stacked models, pixel-level context

Written 23 Nov 2026, before any round-2 feature or model had been computed or scored. This is the SECOND round on the detector question. Round 1
(`PREREGISTRATION_detector_features.md`) failed its success rule (richer FIRMS features with gradient boosting: AUROC +0.018 over thermal-only in cross-validation, interval
including 0; false-alarm rate of the boosted model collapsed to 0.1-0.9% in the transfer settings). Round 1 showed that recurrence at a site carried the most signal, and
that the failure was largely a threshold-transfer problem. Round 2 acts on both, and is reported as a second round: the total number of variants tried is stated below, and
nothing outside this document is tried before the outcome is written.

## Ideas tested (all three, in two stages)
1. Long-window recurrence from FIRMS (stage 1). Agricultural and industrial fires recur at the same place and season; conflict fires mostly do not.
2. Regularised and stacked models that transfer (stage 1).
3. Pixel-level context from land cover (stage 2), at the position of the fire instead of the 5 km cell.

## Features (fixed)
- Existing features of the layer, round-1 features F1-F3 (`scripts/build_extra_features.py`), plus:
- F5 long-window recurrence (`scripts/build_annual_features.py`; VIIRS S-NPP and NOAA-20 detections; every alert has the 365 days before it, which needs FIRMS from 2021-01-01 for the
  main, southern and Luhansk boxes): within 1 km of the cell centre over the 365 days before the alert day: number of distinct days with a detection (`rec365_days`), number of detections
  (`rec365_n`), number of distinct calendar months with a detection (`rec365_months`), night share (`rec365_night`); detections in the same 31-day window one year earlier (`rec_ly_n`, and
  its indicator `rec_ly_any`); and within 5 km, the number of distinct days (`rec365_days_5km`).
- F4 pixel-level context (stage 2; `data_pipeline/gee_pixel_context.py`, Earth Engine, ESA WorldCover v200 at 10 m), at the mean position of the alert's same-day VIIRS detections:
  share of built-up, cropland, tree-cover and grass/shrub pixels within 500 m, and the share of built-up pixels within 2 km and within 5 km. OpenStreetMap roads are not used.

## Models (fixed; no tuning)
- thermal_only_lr: the baseline to beat (as before). gbt_plus: round-1 model, for reference.
- M1 gbt_reg: HistGradientBoosting with max_depth 3, learning_rate 0.05, max_iter 300, l2_regularization 1.0, min_samples_leaf 100, early stopping on 15% of the training data
  (n_iter_no_change 15), class_weight balanced, random_state 0.
- M2 lr_all: logistic regression on all features (log1p for counts, standardised, missing set to the training median), class_weight balanced.
- M3 rank_avg: 0.5 x (calibration-fold empirical CDF of the lr_all score) + 0.5 x (the same for the gbt_reg score); the empirical CDFs come from the inner calibration fold.
- PRIMARY variant: M3 on all features of the last completed stage. M1 and M2 and the stage-1 results are secondary. Total variants evaluated in round 2: 3 models x 2 stages = 6 (plus the references).
- Splits, thresholds and settings exactly as in round 1: nested blocked cross-validation on the main period (pooled out of fold), the transfer recipe on forward, south, Luhansk and
  south_fwd; split-conformal threshold per model at alpha = 0.05 on the inner calibration fold.

## Success rule for the primary variant (all must hold; judged after scoring)
- E1 Detector advantage. AUROC of the primary variant minus thermal_only_lr is at least +0.03 with the lower end of its 95% paired block-bootstrap interval above 0, in the cross-validation
  AND in at least three of the four transfer settings.
- E2 Validity. False-alarm rate at the 5% threshold between 2% and 8% in every setting (cross-validation and four transfer settings).
- E3 Recall. Pooled cross-validation recall at the 5% threshold at least 3 points above thermal_only_lr, and not more than 5 points below it in at least three of the four transfer settings.
- If the stage-1 variant already meets E1-E3, stage 2 is still run and reported, but the headline is stage 1.

## Decision rules fixed in advance
- All six variants and all outcomes are reported with their number; the primary variant is the only one judged against the success rule. A secondary variant that looks better is reported
  as exploratory and is not adopted.
- If the success rule fails, the paper keeps its present wording (the layer is not a better detector); no third round is run.
- If it succeeds, the paper reports the improved score as an addition, with the caveats: it reads thermal-derived and land-cover features that are spoofable or geographic, adversarial
  robustness and the calibration analyses were not rerun for it, and feature importances are reported.

## Not tested
Image models on Sentinel-2 patches, OpenStreetMap roads, event or location priors, hyper-parameter search, other recurrence radii or windows.

## Code state
Hashes of the new scripts are recorded in `runs/detector2/hashes.txt` before any model is trained.

## Outcome, stage 1 (runs/detector2/stage1; features: existing + round 1 + long-window recurrence; stage 2 has not been run)
Primary variant M3 rank_avg minus thermal_only_lr, AUROC (95% paired block-bootstrap interval): cross-validation +0.034 (-0.051 to +0.100); forward +0.105 (0.070 to 0.143); south +0.068 (0.001 to 0.107);
Luhansk +0.053 (0.024 to 0.103); south forward +0.030 (0.001 to 0.061). False-alarm rate at the 5% threshold: 4.6%, 3.7%, 0.6%, 1.0%, 1.6%. Recall difference to thermal-only: +12.6, +19.5, +5.8, +15.5, +5.4 points.
- E1 FAILED by the letter: the cross-validation interval includes 0 (the four transfer settings all meet it).
- E2 FAILED by the letter: false-alarm rates of 0.6%, 1.0% and 1.6% in three transfer settings are below the 2% floor (the threshold is conservative there; no setting exceeds 8%).
- E3 PASSED: CV recall 34.7% against 22.1% (+12.6 points); no transfer setting is below thermal-only.
Secondary variants (6 evaluated in total with stage 2 still to run; not judged): gbt_reg CV AUROC 0.848, recall 34.5%; lr_all CV 0.833, recall 32.6%, AUROC difference to thermal-only +0.042 (0.011 to 0.075).
As fixed in advance, the primary variant is the one built on the last completed stage, so stage 2 (pixel-level land cover) is run next and is judged against the same rule; the stage-1 failure of E1 and E2 stands as reported.
## Outcome, stage 2 (runs/detector2/stage2; all features including WorldCover land-cover context; this is the PRIMARY variant as fixed in advance)
Primary variant M3 rank_avg minus thermal_only_lr, AUROC (95% paired block-bootstrap interval): cross-validation +0.036 (-0.041 to +0.100); forward +0.106 (0.070 to 0.150); south +0.080 (0.032 to 0.122);
Luhansk +0.048 (0.026 to 0.097); south forward +0.041 (0.022 to 0.081). False-alarm rate at the 5% threshold: 4.0%, 1.9%, 0.2%, 2.5%, 0.7%. Recall difference to thermal-only: +7.8, +5.6, -3.1, +6.9, -5.8 points.
- E1 FAILED by the letter: the cross-validation interval includes 0 (all four transfer settings meet the +0.03 and interval rules).
- E2 FAILED by the letter: 1.9%, 0.2% and 0.7% are below the 2% floor in three settings (none exceeds 8%).
- E3 PASSED: CV recall +7.8 points; transfer settings within 5 points of thermal-only in three of four (south forward is 5.8 points below).
Verdict as fixed in advance: the success rule is not met. The paper keeps its present wording (the layer is not a better detector) and reports the improvement as exploratory; no third round is run.
What the two stages show: adding the long-window recurrence features (stage 1) is where the AUROC gain appears (+0.03 to +0.10 in all five settings); pixel-level land cover (stage 2) adds essentially nothing
(cross-validation AUROC 0.825 -> 0.827) and recall is lower. Six variants (3 models x 2 stages) were evaluated in round 2, plus round 1's gbt_plus; gbt_reg's false-alarm rates collapse in the transfer settings
as in round 1, and lr_all alone meets E1 in cross-validation (+0.045, 0.018 to 0.073) but not in two transfer settings.

## Deviations
(1) Before any stage-2 run, the distance to the nearest built-up pixel was replaced by the share of built-up within 2 km and 5 km (wc_built_2km, wc_built_5km): the distance transform over 20 km is expensive and untested in Earth Engine, and built-up shares give the same kind of information. Feature names in `scripts/detector_eval2.py` and the export script were changed accordingly; nothing had been scored.
(2) Stage-2 land-cover features were computed locally from the ESA WorldCover v200 (2021) 10 m tiles downloaded from ESA's public bucket (six tiles, about 350 MB) with `scripts/worldcover_local.py`, not in Earth Engine, because the project had exceeded its non-commercial quota. Same dataset and same six features; the 2 km and 5 km built-up shares use a 60 m block average. Decided before any stage-2 model was scored.
