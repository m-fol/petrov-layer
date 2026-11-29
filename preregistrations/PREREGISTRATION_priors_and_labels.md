# Reported-event prior and label refinement: analysis plan

Written 23 Nov 2026, before any prior feature, refined label or cleaned model had been computed or scored. Everything below is fixed now; anything else is reported as a deviation or as exploratory.
Context: after four rounds on sensor-derived detectors (the last, the lean detector, gives a moderate AUROC gain over thermal-only and no recall gain at a fixed false-alarm rate), two other routes are tested:
(A) fusing the alert with REPORTED conflict events from before the alert, and (B) cleaner labels and noise-robust training.

## Part A: reported-event prior (fusion with an event feed)
What it is and is not. The prior tells the model where and when fighting was recently reported. It does not verify the fire with a sensor. It is therefore reported as a fusion of satellite alerts with
open event reports, separately from the sensor-verification claim. Circularity: the labels come from the same event source (UCDP GED). The prior uses events from time windows that never overlap the label
window: the label uses events within +-1 day (conflict) or +-3 days (environmental) of the alert; the prior uses only events at least 7 days earlier.
- Events: UCDP GED v26.1, Ukraine, location precision <= 2, exact day (date precision 1), all dates from 2020-01-01 (so that lagged and placebo windows exist for the first alerts).
- Features (4 per window): for an alert at cell centre c on day d, over the window W of 30 days: ev10_n, ev25_n, ev50_n (events within 10, 25, 50 km), ev_dmin (distance in km to the nearest event, 100 if none within 50 km).
  Primary window: [d-37, d-7]. Operational-delay variant ("l30_"): [d-60, d-30]. Placebo ("pl_"): the primary window shifted one year back, [d-402, d-372].
- Models (gradient boosting with the round-2 settings, trained on the main-area alerts of 2022-03 to 2024-02 as in the transfer recipe; cross-validation as before): lean (frozen lean detector, reference);
  lean_prior (lean features + primary prior); prior_only (prior + season + 500 m land cover + day of year, no fire feature); lean_prior_l30; lean_placebo.
- Settings: nested blocked cross-validation on the main period, the four transfer settings (forward, south, Luhansk, south forward) and the three fresh boxes pooled (all blocks, no calibration split).
- Metrics: AUROC and recall at a fixed 5% false-alarm rate (threshold from each model's own negatives), with paired 95% block-bootstrap intervals (1,000 resamples) for the difference to lean.
- Predictions: P1 the AUROC gain of lean_prior over lean is at least +0.03 with the lower end of its interval above 0 in the cross-validation and in at least three of the five other settings.
  P2 the lag-30 variant keeps at least half of the cross-validation gain. P3 the placebo variant gives less than half of the real prior's gain (the benefit is recent activity, not fixed geography).
- If P1 fails, the paper says the reported-event prior adds no clear information beyond the fire features. If it holds, the paper reports it as a fusion result, with the circularity caveat and the operational-delay result.

## Part B: label refinement and noise-robust training
UCDP records only events with at least one direct death, so non-lethal shelling is absent: some environmental alerts hide conflict fires, and some conflict-labelled alerts follow events that cannot cause a fire. No ground truth exists to prove
that a refinement is cleaner, and none is claimed.
- B1 Refined positives. A conflict-labelled alert is a refined positive if a precise exact-day UCDP event within 5 km and +-1 day of it mentions an explosive-weapon term in its headline, source article or location text
  (regular expression, fixed: shell|missile|rocket|artillery|strike|drone|bomb|explos|mortar|grad|himars|shahed|kalibr|iskander). Conflict-labelled alerts without such an event are excluded from the refined evaluation; negatives are unchanged.
  Prediction B1: the AUROC of the lean detector against thermal-only differs by less than 0.03 between the original and the refined labels (the conclusions do not depend on this label noise); the AUROC of each model is reported on both.
- B2 Noise-robust training. Five-fold block-wise cross-fitting of the lean detector on the training alerts; the 5% of environmental-labelled training alerts with the highest cross-fitted conflict score are removed as suspected
  hidden conflict fires; the detector is retrained (lean_clean) and scored. Prediction B2: on the ORIGINAL labels lean_clean's AUROC is within 0.01 of lean's (it cannot be much better on labels that contain the noise), and on the REFINED labels
  it is higher by at least 0.01 in at least three of the five settings. Because the refined labels are themselves a proxy, B2 is reported as exploratory whatever happens.

## Decision rules fixed in advance
- All predictions are reported with their outcome. No second window, radius, lag, keyword list, cleaning share or model is tried after seeing results; if one is explored it is labelled exploratory with the number tried.
- The prior is never presented as sensor verification. It enters the paper only as a clearly labelled fusion result.

## Code state
Hashes of `scripts/build_event_prior.py` and `scripts/priors_labels_eval.py` are recorded in `runs/priors/hashes.txt` before any model is trained.
## Outcome (runs/priors/results.csv and paired_differences.csv; models trained on the main period; cross-validation, four transfer settings and the three fresh boxes pooled on all blocks)
Part A, AUROC gain of lean_prior over lean (95% paired block-bootstrap interval): cross-validation +0.099 (0.040 to 0.197); forward +0.078 (0.043 to 0.129); south +0.088 (0.053 to 0.138); Luhansk +0.041 (0.006 to 0.083);
south forward +0.047 (0.028 to 0.080); fresh areas +0.103 (0.050 to 0.209). Recall at a fixed 5% false-alarm rate: +43, +37, +36, +17, +24, +33 points (intervals above 0 in all six, Luhansk's lower end at 0.000).
- P1 PASSED (six of six settings meet +0.03 with the interval above 0). P2 PASSED: the lag-30 variant gains +0.086 in cross-validation (87% of +0.099). P3 PASSED: the placebo (window one year earlier) gains +0.028 (28%).
- The prior alone (prior_only: prior + season + land cover + day of year, no fire feature) reaches AUROC 0.932 (CV), 0.981 (forward), 0.956 (south), 0.965 (Luhansk), 0.950 (south forward), 0.942 (fresh), at or above lean_prior
  in four of six settings (lean_prior: 0.948, 0.978, 0.966, 0.890, 0.971, 0.911) and far above lean (0.849, 0.900, 0.878, 0.849, 0.924, 0.809). The labels, built from the same event source, mostly measure where and when fighting was recently reported;
  the fire features add little once reported events are known. The prior is not sensor verification.
Part B:
- B1 PASSED. The difference lean minus thermal-only changes by less than 0.03 between the original and the refined labels in all six settings: CV 0.058 / 0.055, forward 0.085 / 0.072, south 0.089 / 0.116, Luhansk 0.036 / 0.050,
  south forward 0.017 / 0.020, fresh 0.125 / 0.127. The refined labels do not raise detector AUROC systematically (lean: CV 0.849 -> 0.820, forward 0.900 -> 0.922, south 0.878 -> 0.901, Luhansk 0.849 -> 0.739, south forward 0.924 -> 0.931, fresh 0.809 -> 0.787).
- B2 FAILED (exploratory). On the original labels lean_clean is within 0.01 of lean in five of six settings (CV +0.001, forward +0.008, south +0.004, Luhansk +0.006, south forward -0.001) but not in the fresh areas (-0.029, interval -0.047 to +0.002);
  on the refined labels it is higher by at least 0.01 in none of the five settings (+0.006, +0.009, +0.002, +0.007, -0.001). Removing the 5% most suspicious environmental training alerts did not help.
Verdict: A is a strong effect with a circularity caveat and is reported as a fusion result and as evidence about the labels; B shows the modest detector gains are not explained by explosive/non-explosive positives or by suspected hidden conflict fires in the negatives.

## Deviations
(1) The first run crashed at the final (fresh-area) scoring step, before any metric was computed, because the thermal-only baseline needs the Earth Engine land-cover columns; for the fresh boxes it uses the local WorldCover cell fractions (correlation 0.999 with the Earth Engine ones on the main area). The script was fixed and rerun; nothing else changed.

