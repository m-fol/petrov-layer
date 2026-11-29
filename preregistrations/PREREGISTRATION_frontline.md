# Front-line distance as a context feature: side analysis

Written 24 Nov 2026, before any front-line feature had been computed or joined to any label. This is a SIDE analysis, not part of the Petrov Layer and not part of the paper's central claims. Whatever happens is reported.

## Why
Fighting clusters near the front, so distance to the front line is expected to predict the conflict label well. The question is how much it adds to the lean detector (FIRMS features, recurrence, WorldCover, day of year), and
whether the gain is just a context prior (like the reported-event prior: strong, but it does not say that a given fire was caused by the fighting). The source is independent of UCDP, but the labels are event-based, so the feature
partly measures the same thing as the label from the other side; the paper must say so.

## Data (fixed)
DeepState map archive (cyterat/deepstate-map-data, daily GeoJSON of the Russian-occupied territory of Ukraine, from 2024-07-08; archive file `data/frontline/deepstate-map-data.geojson.gz` sha256 c75d6ab1...f84e, daily files used). Free, public.
It does not cover the main period (2022-03 to 2024-02), so the analysis is restricted to alerts dated 2024-07-08 or later, in the forward main area (`data/forward`) and the south forward area (`data/south_fwd`).
The number of alerts left out is reported.
Features (computed at the alert date from that day's snapshot, or the nearest earlier snapshot if the day is missing): front_dist_km = distance from the alert to the boundary of the occupied territory (km, equidistant projection centred at 31E, 49N);
front_inside = 1 if the alert lies inside the occupied territory. Used as log1p(front_dist_km) and front_inside. Known limit: the boundary also includes the coast and the pre-2022 occupied area, so the distance is not always "to the front".

## Models and settings (fixed; same boosted-tree settings as `detector_lean.py`)
lean (reference), lean+front (lean features plus the two front features), front-only (the two front features alone), thermal-only logistic regression (reference).
Setting 1: five-fold block cross-validation in the restricted forward main area (folds by block as before; inner split for the 5% conformal threshold as before).
Setting 2: train on the whole restricted forward main area, test on the restricted south forward area (threshold from the inner split of the training area, as before).
All differences are within the same restricted sample (lean versus lean+front trained and tested on the same alerts), never against the earlier full-sample numbers. Block bootstrap (1000) for paired AUROC differences.
Metrics: AUROC; false-alarm rate and recall at the conformal threshold; recall at a 5% false-alarm rate with the threshold set on the test negatives (ranking quality, separated from calibration).

## Predictions (judged after one run; no other feature, window, hyperparameter or setting is tried)
- P1 (cross-validation): AUROC(lean+front) minus AUROC(lean) is at least +0.05 and its interval excludes 0.
- P2 (cross-validation): front-only AUROC is at least 0.80.
- P3 (cross-validation): recall at 5% false alarms (test-set threshold), lean+front minus lean, is at least +0.05.
- P4 (transfer to the south forward area): AUROC(lean+front) minus AUROC(lean) is at least +0.05.

## Decision rules fixed in advance
- All outcomes are reported, including failures. The feature is described as a context prior, not as a detector improvement, whatever the size of the gain; it is never added to the layer or to the main results tables.
- If P1 and P2 both hold, the paper says the front line carries most of what predicts the label, so a large part of the weak-label signal is where the fighting is, not what is burning.
- If neither holds, the paper reports that distance to the front adds little.

## Code state
Hashes of `scripts/build_frontline_feature.py` and `scripts/detector_frontline.py` are recorded in `runs/frontline/hashes.txt` before the analysis is run. The feature builder never reads labels.

## Deviations
None.

## Outcome (run once, 24 Nov 2026; `runs/frontline/`, hashes in `runs/frontline/hashes.txt`)
Sample: alerts from 2024-07-08 with a feature: forward 10,964 (1,547 conflict; 2,646 earlier alerts left out), south forward 2,314 (235 conflict; 462 left out).
- Cross-validation, forward: AUROC thermal-only 0.860, lean 0.927, lean+front 0.973, front-only 0.944. Recall at 5% false alarms (test-set threshold): thermal-only 37%, lean 64%, lean+front 85%, front-only 67%.
  Lean+front minus lean: AUROC +0.046 (0.025 to 0.070); recall +21 points (8 to 40).
- Transfer to south forward: AUROC thermal-only 0.837, lean 0.955, lean+front 0.968, front-only 0.931. Lean+front minus lean: AUROC +0.014 (0.001 to 0.054); recall +5 points (-5 to 20).
- Predictions: P1 NOT MET (+0.046, just under the +0.05 bar, interval excludes 0). P2 MET (front-only AUROC 0.944). P3 MET (+21 points). P4 NOT MET (+0.014).
- Reading: distance to the front alone ranks conflict labels about as well as the lean detector (0.944 against 0.927), so a large part of what predicts the labels in this period is where the fighting is. Adding it to the lean detector helps in ranking at low false alarms
  in the training area, little in the transfer area. At the conformal threshold the front-only model's false-alarm rate was 9.4% and 18% (target 5%), so the feature is poorly calibrated on its own. These are context-prior results, not detector improvements; the feature is not added to the layer.
- Limits: restricted to 2024-07 onward (the archive's start), so no comparison with the main 2022-24 period; the lean detector's AUROC here (0.93 to 0.96) is higher than in the earlier settings, so the periods are not comparable.
