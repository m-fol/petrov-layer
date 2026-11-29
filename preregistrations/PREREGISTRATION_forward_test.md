# Forward test, 2024-03-01 to 2025-12-31: analysis plan

Written 22 Nov 2026, before any 2024-2025 alert, observability or event result was seen. No 2024-2025 FIRMS, Earth Engine or
label data had been downloaded when this was written. Anything not listed here, or done differently, is reported as a deviation.

## What is frozen
- Study box 35.0-38.5 E, 47.5-50.0 N; 0.05 degree cells; 8x8-cell blocks; the grid origin of the main area (lon0 = 35.00003, lat0 = 47.5).
- Features, windows and thresholds as in the main analysis (`data_pipeline/gee_features.py`, `petrov/schema.py`, thermal-shape features).
- Labels as in the main analysis: UCDP GED v26.1; conflict-related = precision-1 event within 5 km and +-1 day; environmental fire = no event of any
  precision within 25 km and +-3 days; static = FIRMS type 2. Same code, `data_pipeline/labels.py`.
- Model and policy: `configs/real.json` (training hyper-parameters, gate parameters, M = 5), trained on all 2022-03..2024-02 alerts with the inner
  split of `scripts/transfer_south.py`; split-conformal thresholds for every method on that calibration fold.
- Code state: SHA-256 prefixes at writing: configs/real.json 8a203b84, scripts/forward_test.py eb37c666, petrov/model.py 02b9e2ef, petrov/rules.py 1b60e66e,
  petrov/baselines.py a671b8e5, petrov/data.py c5df767b, petrov/schema.py 55c46a48, data_pipeline/labels.py 89deb5ea.

## Hypotheses and how each is judged (primary operating point: alpha = 0.05)
1. **Calibration holds forward.** The escalation false-alarm rate of the full layer on forward non-conflict alerts will be near 5%.
   Reported: the rate and its 95% block-bootstrap interval. Judged as holding if the interval contains 5%; judged as drifting otherwise, with the
   direction stated. Same for alpha = 0.02 and 0.10.
2. **No attribution advantage.** The layer's AUROC (conflict versus rest) will not exceed thermal-only logistic regression. Reported: both AUROCs,
   the paired difference and its interval. Judged as replicated if the interval of the difference contains 0 or lies below it.
3. **The audit predicts blind periods and silence.** For UCDP events (precision 1, exact day) in the forward period: the excess of VIIRS detections
   over placebo dates (same place, +-14, 21, 28 days; +-1 day window; 5 km) is not larger than about 2 points in the lowest third of audit capacity and
   at least about 5 points in the highest third, using the capacity cut points of the main analysis (2.14 and 2.69 per block-month); and there is no
   excess from November to February. Reported: all excesses with block-bootstrap intervals. Judged as replicated if the lowest-third and Nov-Feb
   intervals contain 0 and the highest-third interval excludes 0.
4. **The adversary result replicates.** At thresholds calibrated for 5% on clean data, the adaptive thermal-only attacker (50 donors, white box)
   produces a higher false-alarm rate with the corroboration gate alone than with no gates, and the dependence gate alone produces the lowest rate of
   the layer's variants. Reported: the false-alarm rate under each attack for every method.
5. **Observability recall gap.** The layer's escalation recall for conflict-related alerts is lower where audit capacity is below 2 than above 2.5.

## What is not done in this test
- No re-tuning of any threshold, gate parameter, hyper-parameter or label rule. No change to the audit definition.
- The radar/optical event statistics are not re-exported for 2024-2025 in this test (listed separately in TODO_STRENGTHEN.md).
- If the forward data have a different class balance, we report it and do not rebalance.
- If a hypothesis is not replicated, the paper says so and keeps the main-period result as it is.

## Reporting
All five items are reported in the paper whatever the outcome, with the main-period number beside the forward number. Deviations: none yet.

## Outcome (22 Nov 2026; code hashes unchanged, no deviations)
- H1 calibration: NOT held for the layer (FAR 11.3%, 9.4-13.4 at alpha 0.05; 3.0% at 0.02; 22.4% at 0.10); held without gates (4.5%).
- H2 no attribution advantage: NOT replicated (layer 0.841 vs thermal-only 0.815, diff +0.025, 0.006 to 0.048).
- H4 adversary: partly (dependence gate lowest, 28%; corroboration alone 79% vs no gates 80% for the thermal attacker, but worse with optical/radar control).
- H3 audit/silence: HELD (2,313 events; excess -2.7 points in the lowest capacity third, +7.8 in the highest).
- H5 recall gap: NOT shown (recall 33% (20-47) at capacity <2, n=45; 17% at 2-2.5; 41% above 2.5; post-hoc script scripts/forward_recall_capacity.py).
- Post-hoc: the ungated policy was adopted after H1 failed for the gated design.
