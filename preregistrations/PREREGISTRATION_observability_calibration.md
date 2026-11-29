# Observability-conditioned conformal calibration: analysis plan

Written 23 Nov 2026, before any calibration by audit stratum had been computed or scored. Anything not listed here, or done differently, is reported as a deviation.
All choices below are fixed now.

## Why
The layer escalates when the conflict score exceeds one conformal threshold for all alerts. In the audit analysis the false-alarm rate was 2.0%, 3.2% and 4.4% in the
three capacity groups at a 5% target, and recall was 6.5%, 16% and 22%: the single threshold is too cautious exactly where the sensors were blind. Calibrating the
threshold within each audit-capacity stratum (Mondrian conformal prediction, conditioning on the stratum) should give every stratum its own false-alarm guarantee and let
recall rise where the global threshold is conservative. This test asks whether it does, and what it costs.

## Method (fixed)
- Strata: capacity of the alert's cell-month from the observability audit (`petrov.audit.capacity_table`, joined on cell and month): low (< 2), middle (2 to 2.5),
  high (> 2.5). These are the cut points of the audit table in the paper.
- Policy: ungated layer, score p_conflict from the standard ensemble (no adversarial training). Global threshold = split-conformal quantile of all non-conflict calibration
  scores (as now). Mondrian threshold = the same quantile computed within a stratum, from the non-conflict calibration alerts of that stratum. If a stratum has fewer than
  50 non-conflict calibration alerts, its threshold falls back to the global one (and the number of such fallbacks is reported).
- Same models, folds, seeds, and calibration fold as the existing analyses: cross-validation as `scripts/cv_experiment.py` (inner calibration fold of each outer fold); and
  the transfer recipe of `scripts/transfer_south.py` (train on the whole main period, calibrate on its fold 0) scored on the main-area forward test, 2024-03 to 2025-12.
- alpha = 0.05 is primary; 0.02 and 0.10 are reported.
- Metrics: false-alarm rate and recall, overall and per stratum, pooled out-of-fold, with 95% block-bootstrap intervals.

## Predictions (judged after scoring)
- C1 Per-stratum validity. Under the Mondrian thresholds the false-alarm rate in each stratum is within 2 points of 5% (3% to 7%) in the cross-validation, where the
  global threshold gives about 2.0%, 3.2% and 4.4%.
- C2 Recall in the blind stratum. Recall in the low-capacity stratum rises from the global value (6.5% in the existing analysis) to at least 10% in the cross-validation.
- C3 No cost overall. Overall false-alarm rate between 3.5% and 6.5%, and overall recall not lower than the global threshold's.
- C4 Forward. C1-C3 are judged again on the main-area forward test (stratum false-alarm rate between 3% and 7%, blind-stratum recall above the global value, overall
  false alarms between 3.5% and 6.5%). The forward period was not used to define or tune the method.

## Decision rules fixed in advance
- All four predictions are reported whatever the outcome. If C1 holds but C2 fails (no recall gain), the paper says the global threshold's caution does not cost recall.
- No second stratification, cut points or fallback size are tried after seeing results. If an alternative is explored, it is labelled exploratory.
- If the blind stratum has too few alerts to calibrate (fallback used in many folds), that is reported as a limit of the approach.
- Not tested: the clean settings without capacity tables (Luhansk, south forward); they would need further observability exports.

## Code state
Hashes of `scripts/mondrian_eval.py` and the other files are recorded in `runs/mondrian/hashes.txt` before any run.

## Outcome (runs/mondrian/cv/results.csv, runs/mondrian/forward/results.csv; alpha = 0.05)
Cross-validation (global reproduces the earlier numbers: 3.8% overall; strata 2.0 / 3.2 / 4.4% false alarms, recall 6.5 / 16.1 / 22.1%):
- Mondrian false-alarm rate by stratum low / mid / high: 4.4 / 4.7 / 4.4%; overall 4.5%. Recall by stratum: 8.6 (1.9-18.1) / 24.9 / 19.2%; overall 19.3% (global 19.8%). No fallback was used.
- C1 PASSED (all three strata within 3-7%). C2 FAILED (blind-stratum recall 8.6%, below the 10% set in advance; the rise from 6.5% has an interval that overlaps it). C3: overall false
  alarms 4.5% in range, but overall recall 19.3% is 0.5 points below the global 19.8%, so C3 FAILED by the letter.
Forward (main area 2024-25; global and Mondrian from the same retrained models; global overall false alarms 3.9% here against 4.5% in the earlier forward run because the model was retrained):
- Mondrian false alarms low / mid / high: 4.9 / 2.5 / 3.5% (global 2.9 / 1.9 / 4.4%); overall 3.4%; blind-stratum recall 31.8% (15.4-53.6; 44 conflict alerts) against 25.0% global; overall recall 35.6% (global 38.1%).
- C4 PARTLY FAILED: blind recall above the global value (yes, with a wide interval), but the middle stratum's false-alarm rate (2.5%) is below 3% and the overall rate (3.4%) is just below 3.5%.
Summary: calibrating within strata equalises false-alarm control across strata (CV) and raises blind-stratum recall by a few points, at about the same overall recall; the gain is small and not a robust improvement. No other variant was tried.

## Deviations
(1) The forward comparison retrains the standard model (seed 777 recipe, 4 threads), so its global-threshold numbers differ slightly from the earlier forward test; global and Mondrian are compared on the same model. (2) Calibration used cell-month capacity, as in the audit table.

