# Southern-area forward test, March 2024 to December 2025: analysis plan

Written 23 Nov 2026, before any 2024-2025 FIRMS, Earth Engine or label data for the southern area had been downloaded or looked at.
Anything not listed here, or done differently, is reported as a deviation.

## Why this test
The ungated policy (conformal threshold on the masked-fusion conflict score; corroboration only reported) was adopted after the main-area forward
test had shown the corroboration-gated first design to drift. Its calibration on the main-area forward period is therefore a post-hoc result. The
third-area test (Luhansk) was clean but has only 58 conflict-related alerts. This test applies the same frozen policy to a place and a period that
neither the training, the thresholds nor the choice of policy have seen, and where the southern area gave 223 conflict-related alerts in 2022-2024,
so the number of positives should be larger.

## What is frozen
- Study box 32.0-36.0 E, 45.8-47.5 N (Kherson and southern Zaporizhzhia oblasts), 0.05 degree cells, 8x8-cell blocks, and the grid origin of the
  southern area as already used: lon0 = 32.00004, lat0 = 45.80089 (pass `--origin 32.00004,45.80089` to build_candidates.py).
- Period 1 March 2024 to 31 December 2025. FIRMS data from 30 January 2024 serve only to compute persistence (`--keep-from 2024-03-01`).
- Features, windows, thresholds, labels (UCDP GED v26.1, same rules) and code as in the main analysis. Model and policy: `configs/real.json`,
  trained on all main-area alerts of March 2022-February 2024 with the inner split of `scripts/transfer_south.py`, with split-conformal thresholds
  calibrated on the main-area calibration fold. This is the model that scored the southern area in 2022-2024; no re-tuning, re-calibration or
  re-fitting on any southern data.
- Scoring script: `scripts/transfer_south.py`, with `--target` pointing to the forward alerts. After the Luhansk run it was extended only to print the
  paired AUROC difference and to save the target scores (outputs only; model, thresholds and bootstrap unchanged). Code hashes at writing, after that
  extension and before any data were downloaded, are in `runs/south_forward/hashes.txt` (transfer_south.py 3920ebb9).
- Sampling: all conflict-related alerts, and a random 2,500 of the environmental alerts (seed 0, stated in the sampling script before it is run),
  as in the southern 2022-2024 test. FIRMS tags no static sources there, so the class is absent; false-alarm rates are over environmental alerts.

## Hypotheses and how each is judged (primary operating point: alpha = 0.05; primary policy = ungated layer)
1. **Calibration holds.** The false-alarm rate of the ungated layer on environmental alerts is near 5%. Judged as holding if the 95% block-bootstrap
   interval contains 5% or lies below it; as drifting if it lies above. Also reported for alpha = 0.02 and 0.10.
2. **The gated first design drifts again.** Prediction made in advance: its false-alarm rate is above 5% with the interval above 5%, as in the main-area
   forward test (11.3%) and Luhansk (10.9%). Reported beside the ungated policy. If it does not drift, the paper says its failure was not general.
3. **No attribution advantage.** The layer's AUROC (conflict versus environmental fire) does not exceed thermal-only logistic regression. Reported:
   both AUROCs and the paired block-bootstrap difference (ungated layer minus thermal-only).
4. **Recall is reported, with a reference.** Escalation recall for conflict-related alerts, beside the 2022-2024 southern value (17%, 6-24) and the
   main-area value (20%). No direction is predicted.

## Decision rules fixed in advance
- If fewer than 100 conflict-related alerts result, recall and the AUROC difference are reported as uninformative and only hypotheses 1 and 2 are judged.
- No second operating point and no second model are chosen after scoring. If calibration drifts, the paper says the ungated policy did not hold up.
- Any deviation (missing months, different download settings, script changes) is listed below with the reason.

## Not done in this test
- No audit/event test (no forward observability exports for this area) and no adaptive-adversary rerun.


## Addendum (23 Nov 2026, before any southern 2024-2025 data): a prediction of the drift mechanism

Background. In the main-area forward test, the gated first design overshot (11.3%) while its corroboration pass rate among non-conflict alerts rose
from 47% in the calibration fold to 67%. That explanation was found after the result (post hoc). This addendum turns it into predictions that can fail.
`scripts/pass_rate_prediction.py` (sha256 prefix f90751ef) computes pass rates and a floor from the alerts alone, without any model.

Definitions. pi_c = corroboration pass rate of non-conflict alerts in the calibration fold (0.471, fixed). pi_t = the same in the target.
Floor = pi_t * alpha / pi_c, the false-alarm rate the gated design would have if the scores of the alerts that pass were distributed as in calibration.
It is a floor, not a forecast: it ignores any shift in the scores of passing alerts.

Known before writing (post hoc, listed so nothing is hidden): main-area forward: pi_t = 0.671, floor 7.1%, observed 11.3%; Luhansk 2022-2024:
pi_t = 0.634, floor 6.7%, observed 10.9%. Across the eight forward quarters, Spearman(pass rate, gated FAR) = +0.79, and -0.10 for the ungated layer.

Procedure fixed in advance. After the southern 2024-2025 alerts are assembled and labelled, and before `transfer_south.py` is run, run
`pass_rate_prediction.py` and save its output to `runs/south_forward/pass_rate_summary.csv` and `pass_rate_by_quarter.csv`. The floor and direction
are read from that file; they are not revised after scoring.

Predictions (judged after scoring, with the same 95% block-bootstrap intervals):
- M1 Direction. If pi_t > 0.471, the gated first design's false-alarm rate exceeds 5% (point estimate); if pi_t <= 0.471 it does not exceed 5% by more
  than 1 point. A violation of either counts against the mechanism.
- M2 Floor. The observed gated false-alarm rate is at least the floor. Counts against the mechanism if the upper end of its 95% interval is below the floor.
- M3 Seasonal tracking. Over quarters with at least 100 non-conflict alerts, the Spearman correlation between the quarterly pass rate and the quarterly
  gated false-alarm rate is positive; the ungated layer's correlation is not above 0.5. Reported with the number of quarters (about eight); with so few
  quarters this is descriptive, not a test.
- M4 Not the whole story. If the observed gated rate is more than 1.5 times the floor, the paper says that a shift in the scores of passing alerts
  contributes as well, as in the main-area forward test (11.3% against a floor of 7.1%).

Reporting. M1-M4 are reported in the paper whatever the outcome. If M1 or M2 fails, the paper withdraws the pass-rate explanation for the drift and says
the cause is unexplained.

## Outcome (runs/south_forward/transfer_results.csv; 2,776 alerts, 276 conflict-related, 49 blocks)
- H1 calibration holds: HELD. Ungated layer FAR 2.8% (1.7-4.2) at alpha 0.05, 1.1% at 0.02, 6.6% at 0.10.
- H2 gated first design drifts: YES. FAR 7.9% (5.7-10.2) at 0.05 (13.6% at 0.10).
- H3 no attribution advantage: REPLICATED. AUROC 0.907 (0.828-0.938) vs thermal-only 0.907; paired difference +0.000 (-0.022 to +0.034).
- H4 recall: ungated 34.8% (17.9-41.1), first design 38.4%; reference 17% (south 2022-24) and 20% (main).
- M1 direction: HELD (pass rate 75.3% > 47.1%, gated FAR 7.9% > 5%).
- M2 floor: HELD (observed 7.9% against floor 8.0%; upper end of the interval 10.2% is above the floor).
- M3 seasonal tracking: PARTLY FAILED. Over the five quarters with >= 100 non-conflict alerts Spearman(pass rate, gated FAR) = +0.60, but the ungated
  layer's correlation is also +0.60, above the 0.5 limit set in advance. Five quarters make this descriptive only.
- M4: not triggered (observed / floor = 0.99 < 1.5): here the pass-rate shift accounts for the whole overshoot, unlike the main-area forward test.

## Deviations
(1) The FIRMS standard-processing archive ended on 2025-11-25 (VIIRS and MODIS), not 2025-12-31, so the forward period is 2024-03-01 to 2025-11-25 (about 21 months). Nothing else changed; noted before any labelling.

## Locked values (computed 23 Nov 2026 14:00, before `transfer_south.py` was run; files in runs/south_forward/)
Target: 2,776 alerts of the southern forward sample (276 conflict-related, 2,500 environmental). Non-conflict corroboration pass rate pi_t = 0.753 against
pi_c = 0.471, so the floor is 8.0% and the direction is above 5% (M1: gated FAR above 5%; M2: at least 8.0%). Quarters with at least 100 non-conflict
alerts for M3: 2024-Q1, Q2, Q3, 2025-Q2, Q3 (five quarters).
