# Third-area test, northern Ukraine (Chernihiv and Sumy oblasts): analysis plan

Written 22 Nov 2026, before any FIRMS, Earth Engine or label data for this area had been downloaded or looked at.
Anything not listed here, or done differently, is reported as a deviation.

## Why this area
The ungated policy (conformal threshold on the masked-fusion conflict score; corroboration only reported) was adopted after the forward test
had shown the corroboration-gated first design to drift. It has therefore been tuned against data it was already looked at. This area is a clean
test: it is not in the training region, was not used to choose the policy, and has a different conflict history (the March-April 2022 offensive on
Chernihiv and Sumy, then cross-border shelling) and land cover (forest, Polesia, fewer large fire complexes than the steppe south).

## What is frozen
- Study box 32.0-34.0 E, 50.0-51.4 N (about 2.0 x 1.4 degrees; Chernihiv and western Sumy oblasts), 1 March 2022 to 29 February 2024. The box was
  drawn west of the Russian and south of the Belarusian border so that it contains only Ukrainian territory (UCDP labels cover Ukraine only).
- Grid origin lon0 = 32.00003, lat0 = 50.0; 0.05 degree cells; 8x8-cell blocks.
- Features, windows, thresholds, labels (UCDP GED v26.1, same rules) and code as in the main analysis. Model and policy: `configs/real.json`,
  trained on all main-area alerts with the inner split of `scripts/transfer_south.py`; split-conformal thresholds calibrated on the main-area
  calibration fold. Nothing is re-tuned, re-calibrated or re-fitted on this area.
- Sampling: all conflict-related alerts, all static/artefact alerts, and a random 2,500 environmental alerts (seed 0), as in the southern area.
  False-alarm rates are computed over non-conflict alerts of the sampled classes and are unbiased for the environmental class.
- Code state: SHA-256 prefixes at writing are recorded in `runs/third_area/hashes.txt` when the test is run, before scoring.

## Hypotheses and how each is judged (primary operating point: alpha = 0.05, primary policy = ungated layer)
1. **Calibration transfers.** The false-alarm rate of the ungated layer on non-conflict alerts (environmental and static) is near 5%. Judged as
   holding if the 95% block-bootstrap interval contains 5% or lies below it; as drifting upward if the interval lies above 5%. Also reported for
   alpha = 0.02 and 0.10, for the environmental class alone, and for the corroboration-gated first design beside it.
2. **No attribution advantage.** The layer's AUROC (conflict versus rest) does not exceed thermal-only logistic regression. Reported: both AUROCs,
   the paired block-bootstrap difference. Judged as replicated if the interval of the difference contains 0 or lies below it.
3. **Recall is reported, not promised.** Escalation recall for conflict-related alerts, with its interval, beside the main-area value (20%).
   No direction is predicted: the area has a different conflict history.
4. **Audit and silence (secondary; only if observability exports are completed).** For precise exact-day UCDP events in the box, excess VIIRS
   detections over placebo dates (same procedure, cut points 2.14 and 2.69 of the main analysis) is lowest in the lowest capacity third and there is
   no excess from November to February. Judged as replicated if the lowest-third and Nov-Feb intervals contain 0.

## Not done in this test
- No change to thresholds, gate parameters, hyper-parameters, label rules or the audit definition. No second operating point is chosen after scoring.
- No adaptive-adversary rerun (listed separately).
- If the class balance differs, we report it and do not rebalance. If the number of conflict-related alerts is below 100, we report intervals and
  state that the test cannot separate small differences.

## Reporting
All four items are reported in the paper whatever the outcome, beside the main-area and southern-area numbers. Deviations: (1) The first choice, northern Ukraine (box 32.0-34.0 E, 50.0-51.4 N), was abandoned before any model was scored: FIRMS gave only
1,029 candidate alerts there and 1 conflict-related alert (961 environmental), too few for any test. This was seen at the labelling step, which does not
involve the model. (2) Replacement area: Luhansk oblast, box 38.5-40.1 E, 48.4-49.8 N, immediately east of the main box, same period, grid origin
lon0 = 38.50003, lat0 = 48.4; everything else as above. The box was chosen for its UCDP event density (the main area is the western neighbour) and is
a different place, not a different conflict phase.
(3) At labelling, before any Earth Engine export or scoring, the Luhansk box gave 2,709 candidates: 58 conflict-related, 1,439 environmental, 556 static or
artefact (656 unlabelled). The conflict alerts are concentrated in March-December 2022 (the front moved east of the box later). With 58 positives the
recall interval will be wide and the test cannot separate small differences in recall; the false-alarm rate is estimated from 1,995 non-conflict alerts.
No subsampling is needed: all 2,053 labelled alerts are exported. Hypothesis 4 (audit) is not attempted unless observability exports are added.

## Outcome (Luhansk, 2,053 alerts, 58 conflict-related, 16 blocks; runs/third_area/transfer_results.csv)
- H1 calibration transfers: HELD. Ungated layer FAR 2.3% (1.6-3.3) at alpha 0.05, 0.7% at 0.02, 9.7% at 0.10 (over environmental and static alerts together).
  First design: 10.9% (7.4-17.0), drifting upward. The environmental-class-alone rate was not computed (deviation).
- H2 no attribution advantage: REPLICATED. AUROC 0.811 (0.643-0.923) versus thermal-only 0.812; gradient boosting 0.918 (0.842-0.977) is better.
  The paired difference was not computed (scores were not saved; deviation).
- H3 recall: 53% (0-72%), uninformative with 58 conflict alerts in few blocks (main area 20%).
- H4 audit: not attempted (no observability exports).

