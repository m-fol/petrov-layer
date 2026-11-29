# VIINA as a second, independent event source: analysis plan

Written 24 Nov 2026, before the VIINA events had been joined to any alert or label (only the file structure, row counts and box counts had been looked at). This replaces `PREREGISTRATION_acled.md`, which stays unexecuted because ACLED has not enabled event-level access
(access log in that file). The four questions are the same; the details are adapted to what VIINA contains. A cleaner, smaller source (the Bellingcat civilian-harm file, 2,517 incidents to July 2025) is NOT part of this plan.

## Why
The weak labels come from UCDP GED alone, which records only events with at least one direct death. The reported-event prior predicted the labels better than any sensor, which raised the question of circularity (same source for prior and label).
VIINA (Zhukov et al.; news reports from Ukrainian and Russian media, geocoded and classified by machine learning, open under ODbL) is independent of UCDP and records non-lethal events too, so it can answer three questions.

## Data (fixed)
VIINA `event_1pd_latest_2022` to `_2025` (de-duplicated, one event per place, day and tactic/actor combination), 382,562 rows, 24 Feb 2022 to 31 Dec 2025, downloaded 24 Nov 2026 (zip files in the first author's Downloads folder; raw data stay in `data/viina/`, not redistributed, not part of the code release).
- Usable events: GEO_PRECISION is ADM3 (settlement) or STREET; events located only to an oblast or district centroid (ADM1, ADM2) are not used.
- Kinetic events: at least one of t_artillery_b, t_airstrike_b, t_uav_b, t_ied_b equals 1. This is the "VIINA event" used for matching below. (t_firefight_b is not included: it is rare and not fire-producing.)
- Locations are populated-place coordinates, not exact event points; this limits the sharpness of every match. The 5 km radius is kept as in all earlier work, and the paper says so.

## Label sets (same radii and windows as the UCDP labels; alerts are the same, only the labels change)
Let v5 = a VIINA event within 5 km and +-1 day of the alert, and v25 = any VIINA event (usable, kinetic) within 25 km and +-3 days.
- L_U: the original UCDP labels. L_V: VIINA only: conflict (2) if v5; environmental (1) if the alert was non-static and v25 is false; static (0) as before; all other alerts unlabelled and left out.
- L_union: conflict if UCDP-conflict or v5; environmental only if UCDP-environmental and v25 is false; static as before; others left out.
- L_both: conflict only if UCDP-conflict and v5; environmental as in L_union; static as before; others left out.
The number of alerts and conflict alerts under each set is reported.

## Questions, analyses and predictions (judged after the data are processed; no analysis outside this list is part of the result)
- Q1 Agreement and hidden conflict fires. Report the contingency table of UCDP labels against v5 (and v25). R1: at least 60% of UCDP-conflict alerts have v5. R2: at least 25% of UCDP-environmental alerts have v5 (VIINA is much denser than UCDP, so conflict fires that the
  UCDP rule calls environmental are expected).
- Q2 Does the audit finding survive a second event source? Repeat the event-centred test (VIIRS non-static detection within 5 km and +-1 day of an event versus placebo dates at +-14, 21, 28 days; block bootstrap; capacity cut points 2.14 and 2.69 fixed from the main period) with usable kinetic
  VIINA events instead of UCDP events, in the main period (2022-03 to 2024-02, study box) and the forward period (2024-03 to 2025-12). R3: in both periods the excess in the highest capacity third is at least +2 points with an interval that excludes 0, and the excess in the
  lowest third has an interval that contains 0 or lies below 2 points. (Place-level coordinates dilute the effect, so the bar is lower than for precisely located events.) The November to February excess is reported, not judged.
- Q3 Do the model conclusions depend on the label source? Recompute the AUROC of the lean detector and of thermal-only logistic regression (as in `scripts/priors_labels_eval.py`: trained on the main area by block cross-validation, transferred to the forward, south, Luhansk and south forward areas and the pooled
  fresh boxes) under L_union and L_both, and report L_V descriptively. R4: the difference lean minus thermal-only changes by less than 0.03 AUROC between L_U and each of L_union and L_both in at least four of the six settings.
- Q4 Is the strong prior a same-source artefact? Build the event prior (ev10_n, ev25_n, ev50_n, ev_dmin; window [d-37, d-7]) from VIINA kinetic events instead of UCDP events and score a model on that prior plus land cover and season (as the earlier "prior_only" model) against the UCDP labels.
  R5: its AUROC is at least 0.90 in the cross-validation. If so, the prior effect reflects the clustering of fighting in space and time, not a same-source artefact; if not, the earlier prior result was partly a same-source artefact and the paper says so.

## Run settings fixed before running (added before any result)
- Q2 (`scripts/audit_vs_events_viina.py`; one event per place and day): main period `--start 2022-03-01 --end 2024-02-29 --cuts 2.14,2.69`; forward period `--firms data/firms_forward --obs data/forward/real_cell_month_obs.csv --start 2024-03-01 --end 2025-12-31 --cuts 2.14,2.69 --origin 35.00003,47.5 --restrict-placebo`
  (origin = the main area's grid origin, so that the forward cell identifiers match; placebo dates must lie inside the FIRMS coverage). Study box 35.0 to 38.5 E, 47.5 to 50.0 N, as for the UCDP test.
- Q3/Q4 (`scripts/viina_eval.py`): lean boosted model and thermal-only regression as in the earlier scripts, trained on the main area; block bootstrap 500; settings cv, forward, south, luhansk, south_fwd and the pooled fresh boxes.
- Block-bootstrap intervals use 8x8-cell blocks as before.

## Decision rules fixed in advance
- All predictions and outcomes are reported, failures included. No other radius, window, precision cut, tactic set or label rule is tried after seeing results.
- If R3 holds, the paper says the audit finding is confirmed with a second, independent source; if it fails, the audit finding is described as UCDP-specific or too diluted by place-level locations to test.
- VIINA events are noisy (machine-learning classification of news reports); this is stated wherever the results are used. Only derived counts and statistics appear in the paper; VIINA is cited and the ODbL terms are followed.

## Code state
Hashes of the new scripts are recorded in `runs/viina/hashes.txt` before any result involving labels is computed. The two feature builders read alerts (identifier, date, position) and VIINA events only, never labels.

## Deviations
None.

## Outcome (run once, 24 Nov 2026; `runs/viina_audit_main`, `runs/viina_audit_forward`, `runs/viina_eval`; hashes in `runs/viina/hashes.txt`)
Data: 382,562 VIINA rows, 299,159 with settlement or street precision, 110,787 kinetic.
- Q1 (all alert sets pooled; share with a VIINA event within 5 km +-1 day): UCDP conflict 51.9% (main 70%, forward 39%, south 56%, Luhansk 64%, south forward 41%, fresh 78%); UCDP environmental 1.5%; static 22%. Within 25 km +-3 days: conflict 90%, environmental 30%, static 69%.
  R1 (>= 60% of UCDP-conflict alerts have v5): NOT MET (51.9%). R2 (>= 25% of UCDP-environmental alerts have v5): NOT MET (1.5%): the environmental labels are clean against VIINA at 5 km and one day, so few hidden conflict fires.
- Q2 (VIINA place-days; excess detection over placebo dates by capacity third): main (22,969): low -0.8 points (-2.2 to +0.6), mid +1.0, high +5.1 (3.1 to 6.9); Nov-Feb -0.1. Forward (10,032): low -0.6 (-1.7 to +0.6), mid +1.3, high +3.3 (1.9 to 4.8); Nov-Feb -2.5 (-3.6 to -1.7).
  R3 MET in both periods.
- Q3: lean minus thermal-only AUROC under L_U / L_union / L_both / L_V by setting (cv, forward, south, Luhansk, south forward, fresh): L_U 0.058, 0.085, 0.089, 0.036, 0.017, 0.125; L_union 0.049, 0.105, 0.101, 0.014, 0.021, 0.092; L_both 0.061, 0.086, 0.066, 0.003, 0.022, 0.079; L_V 0.056, 0.088, 0.065, -0.003, 0.027, 0.062.
  Settings with a change below 0.03 against L_U: L_union 5 of 6, L_both 4 of 6. R4 MET (at least four of six for both).
- Q4: VIINA-only prior model against the UCDP labels, AUROC: cv 0.921, forward 0.852, south 0.939, Luhansk 0.910, south forward 0.892, fresh 0.900. R5 MET (0.921). The prior adds to the lean detector in cv (+0.094), south (+0.072) and fresh (+0.085) but not forward (-0.061, interval -0.140 to -0.008) or south forward (-0.017): VIINA reports fewer events in 2024-25, so a prior trained on 2022-24 shifts.
- Limits: place-level coordinates; machine-classified news; VIINA density falls over time; the two sources agree only in part, so the labels are weak under either source.

Editorial note (29 Nov 2026): for publication, "the user" was replaced by "the first author"; nothing else in this file was changed.
