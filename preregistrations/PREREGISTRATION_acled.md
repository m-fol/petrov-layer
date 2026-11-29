# ACLED as a second, independent event source: analysis plan

Written 23 Nov 2026, before any event-level ACLED data had been downloaded or looked at (the only ACLED file so far, `data/acled_ukraine.csv`, is aggregated by week and region and is not used).
Why: the weak labels come from UCDP GED alone, which records only events with at least one direct death. The reported-event prior (`PREREGISTRATION_priors_and_labels.md`) predicted the labels better than any sensor,
which raised the question of circularity (same source for prior and label). ACLED records non-lethal events too and is an independent source, so it can answer three questions.

## Data (fixed)
ACLED event-level data for Ukraine, 1 Jan 2021 to 31 Dec 2025, exported by the first author under her own ACLED access (CSV with the standard columns: event_date, time_precision, event_type, sub_event_type, latitude, longitude, geo_precision,
fatalities, notes). Used event types: Battles and Explosions/Remote violence (and, in a sensitivity run, Violence against civilians). Precise events: geo_precision = 1 and time_precision = 1; usable for clearing negatives: geo_precision <= 2 and
time_precision <= 2 (ACLED's coding is the nearest equivalent of the UCDP precision rules used so far). Terms of use: the raw data stay in `data/acled/`, are not redistributed and are not part of the code release; the paper cites ACLED.

## Label sets (all use the same matching radii and windows as the UCDP labels: conflict = precise event within 5 km and +-1 day; environmental = vegetation-fire alert with no usable event within 25 km and +-3 days; static as before)
- L_U: UCDP (the original labels). L_A: ACLED only. L_union: conflict if either source has a precise event; environmental only if NEITHER source has a usable event (the cleanest negatives). L_both: conflict only if both do.
All alerts of all data sets (main, forward, south, Luhansk, south forward, and the three fresh boxes) are relabelled; the alert set (FIRMS candidates) does not change.

## Questions, analyses and predictions (judged after the data are processed; no analysis outside this list is part of the result)
- Q1 Agreement and hidden conflict fires. Report the contingency table of L_U against L_A. R1: at least 60% of UCDP-positive alerts have a matching precise ACLED event. R2: at least 2% of UCDP-environmental alerts have a precise ACLED conflict event
  within 5 km and +-1 day (conflict fires that the UCDP labels call environmental), and at least 10% have any usable ACLED event within 25 km and +-3 days (they would not be clean negatives).
- Q2 Does the central finding survive an independent event source? Repeat the event-centred audit test (VIIRS detection within 5 km and +-1 day of a precise event versus placebo dates at +-14, 21, 28 days; capacity cut points 2.14 and 2.69; block bootstrap) with
  ACLED events instead of UCDP events, main period 2022-03 to 2024-02 and forward 2024-03 to 2025-12. R3: the excess in the lowest capacity third has an interval that contains 0 or lies below 2 points, the highest third is at least +5 points, and there is no November-February excess, in both periods.
- Q3 Do the model conclusions depend on the label source? Recompute, under L_A, L_union and L_both, the AUROC of the layer's score, the thermal-only baseline and the lean detector in the cross-validation and the four transfer settings (fresh boxes pooled).
  R4: the difference lean minus thermal-only and the difference layer minus thermal-only each change by less than 0.03 AUROC between L_U and each other label set, in at least five of the six settings.
- Q4 Is the strong prior a same-source artefact? Build the event prior (the 4 features, window [d-37, d-7]) from ACLED events instead of UCDP and score it against the UCDP labels (and against L_A). R5: the ACLED-only prior reaches AUROC >= 0.90 against the UCDP labels in the cross-validation.
  If it does, the prior effect reflects the clustering of fighting in space and time, not a same-source artefact; if it does not, the earlier prior result was partly a same-source artefact and the paper says so.

## Decision rules fixed in advance
- All predictions and outcomes are reported. A failed prediction is reported as such. No other radius, window, precision cut or event type is tried after seeing results (the sensitivity run with Violence against civilians is announced above and reported as such).
- If R3 holds, the paper says the audit finding is confirmed with an independent source; if it fails, the audit result is described as UCDP-specific.
- ACLED data are used within the first author's access terms; derived counts and statistics only appear in the paper.

## Code state
Hashes of the new scripts are recorded in `runs/acled/hashes.txt` before any result is computed.

## Access constraints (recorded 23 Nov 2026, before any event-level data were seen)
The first author's ACLED access is at the Research level: event-level data for Ukraine EXCLUDING THE PAST 12 MONTHS (events after about 23 Nov 2025 are not available), subject to the ACLED Terms and Conditions and End User License Agreement, which state that platforms, dashboards or tools created
with ACLED data may not be made publicly available. Consequences fixed now: (1) every ACLED analysis is restricted to alerts dated up to the last date covered by the export (alerts after it are left out of all ACLED comparisons, including the L_U comparison columns, and the number left out is reported);
(2) the raw ACLED data and anything derived from them at event or alert level (relabelled alert tables, prior features, models trained on them) stay private and are excluded from the code release; only the scripts and the aggregate statistics in the paper are published, after the first author has checked the EULA
on publishing results.

## Deviations
None yet. Access log: 23 Nov 2026 the Data Export Tool showed no event-level access at the Research level (upgrade form only); 24 Nov 2026 the API test (`scripts/acled_api_fetch.py --test`) returned "access denied". No ACLED event data have been obtained. If ACLED does not enable event-level access, the ACLED analyses are dropped and this is the only change.

## Implementation details fixed before any ACLED data were seen (24 Nov 2026)
The ACLED export has not been opened. The three scripts (`scripts/build_acled_features.py`, `scripts/audit_vs_events_acled.py`, `scripts/acled_eval.py`) were written by adapting the VIINA analysis (`PREREGISTRATION_viina.md`) and were tested only on a synthetic file made from VIINA coordinates with random types and precisions
(the output of that test was not used and is discarded). Their hashes are in `runs/acled/hashes.txt`.
- Events: event types Battles and Explosions/Remote violence; precise = geo_precision 1 and time_precision 1 (conflict labels and the event-centred test); usable = both precisions <= 2 (clearing negatives, prior features). One row per ACLED event (no de-duplication).
- Date range: alerts dated after the last event date in the export are left out of EVERY ACLED comparison, including the L_U columns of Q1 and Q3, and their number is reported per data set. Q2 forward period: 2024-03-01 to the earlier of 2025-12-31 and the last event date.
- Q1: R1 and both parts of R2 (at least 2% precise within 5 km and +-1 day AND at least 10% usable within 25 km and +-3 days) must hold for R2 to be met. The announced sensitivity run (adds Violence against civilians) is reported for Q1 only.
- Q2: commands as for the VIINA test (cut points 2.14 and 2.69, `--restrict-placebo` and `--origin 35.00003,47.5` for the forward period), events = precise Battles and Explosions/Remote violence in the study box.
- Q3: DEVIATION from the plan as written: the layer's own score is not recomputed (as in the VIINA analysis); the lean detector and thermal-only regression are compared. R4 is judged for each of L_A, L_union and L_both separately (at least five of six settings each).
- Q4: the ACLED prior (ev10_n, ev25_n, ev50_n, ev_dmin over [d-37, d-7], usable Battles and Explosions/Remote violence events within 50 km) with land cover and season, as the earlier "prior_only" model; R5 as written.

## Outcome (run once, 24 Nov 2026; `runs/acled_audit_main`, `runs/acled_audit_forward`, `runs/acled_eval`; hashes in `runs/acled/hashes.txt`)
Data: 237,508 ACLED events, 1 Jan 2021 to 24 Nov 2025; 220,466 usable (precision <= 2, the three event types), 90,123 precise. Alerts after 24 Nov 2025 left out of every ACLED comparison: 26 (forward) and 1 (south forward).
- Q1 (all alert sets pooled): UCDP-conflict alerts with a precise ACLED event within 5 km +-1 day: 69.9% (main 76.5, forward 63.9, south 65.0, Luhansk 86.2, south forward 88.7, fresh 56.5); UCDP-environmental: 2.7% (4.9, 3.1, 2.9, 1.3, 6.8, 1.2); static 24.3%.
  Any usable ACLED event within 25 km +-3 days: conflict 99.9%, environmental 41.8%, static 66.7%. Sensitivity (adds Violence against civilians): 70.0%, 2.8%, 24.4%. R1 MET (>= 60%). R2 MET on both parts (>= 2%: 2.7%; >= 10%: 41.8%).
- Q2 (precise Battles and Explosions/Remote violence events; excess detection over placebo dates): main (26,291 events) low -1.2 points (-2.1 to +0.1), mid -0.5, high +5.1 (4.0 to 6.3), Nov-Feb -0.3 (-0.9 to +0.5);
  forward (13,317 events, to 24 Nov 2025) low -0.3 (-1.6 to +1.2), mid -2.1, high +7.5 (5.8 to 9.5), Nov-Feb -1.8 (-2.5 to -1.3). R3 MET in both periods.
- Q3 (lean minus thermal-only AUROC; settings cv, forward, south, Luhansk, south forward, fresh): L_U 0.058, 0.085, 0.089, 0.036, 0.016, 0.125; L_A 0.098, 0.106, 0.110, 0.088, 0.050, 0.127; L_union 0.091, 0.121, 0.120, 0.073, 0.047, 0.104; L_both 0.087, 0.103, 0.094, 0.040, 0.038, 0.131.
  Settings with a change below 0.03 against L_U: L_A 3 of 6, L_union 1 of 6, L_both 6 of 6. R4 NOT MET (needs at least five of six for each). The gain is positive in every label set and setting, but its size is larger under the ACLED-based labels.
- Q4: ACLED-only prior model (prior plus land cover and season) against the UCDP labels, AUROC: cv 0.919, forward 0.987, south 0.936, Luhansk 0.955, south forward 0.957, fresh 0.929. R5 MET (0.919). Adding the ACLED prior to the lean detector raises AUROC by 0.084 (cv), 0.082 (forward), 0.077 (south), 0.029 (Luhansk), 0.041 (south forward), 0.126 (fresh),
  so, unlike the VIINA prior, it transfers forward (VIINA reports fewer events in 2024-25).
- Deviation from the plan as written (recorded before the run): the layer's own score was not recomputed; lean and thermal-only were compared. No other deviation. Limits: ACLED Research-level terms (raw data private; only aggregate statistics reported), Research level excludes the last 12 months, ACLED is itself a reported-event source.

Editorial note (29 Nov 2026): for publication, "the user" was replaced by "the first author"; nothing else in this file was changed.
