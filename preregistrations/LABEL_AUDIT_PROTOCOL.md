# Label audit: protocol

Goal: estimate how often the weak label "conflict-related" (a precisely located UCDP event within 5 km and +-1 day of a FIRMS alert) is supported
by independent evidence, and whether alerts labelled environmental or static look different to a person.

Sample (seed 0, `scripts/label_audit_sample.py`): 100 conflict-related, 40 environmental, 20 static alerts from the main period, random within class.
Two annotators work independently and do not discuss alerts until both sheets are finished. Do not look at the model's scores or the key file.
Estimated time: about 4 minutes per alert in stage A, 2 minutes in stage B: 160 alerts = about 8 hours per annotator; split over days.

## Stage A: blind (sheet_A_annotatorN.csv; you do not know the label)
For each alert open `eo_browser` (Sentinel-2, scroll the date slider from before to after the alert date; use "True colour" and, if available,
the burn index "NBR" or "SWIR composite") and `satellite_map`. Fill in:
- `fire_or_burn_visible`: yes / no / cannot_tell (a burn scar, smoke or active fire within about 1 km of the point; clouds may prevent a view).
- `land_context`: cropland / forest_grass / built_up / industrial / other.
- `likely_cause`, one of: agricultural (stubble or field burn), wildfire (forest or grass), industrial_static (flare, plant, depot, landfill),
  military (impact, burning vehicles or buildings, fortifications, shelling pattern), unclear.
  Use `unclear` whenever the imagery does not decide it; do not guess.
- `confidence`: low / medium / high. `notes`: free text, one line.

## Stage B: with the UCDP event (sheet_B_annotatorN.csv; only after stage A is finished)
The sheet lists the matched UCDP event (location text, parties, headline, source). Fill in `event_could_cause_fire`:
- yes: the event type and place plausibly produced a fire at the alert location (shelling, strike, burning vehicle, building fire).
- no: the event could not have produced a fire there (for example small-arms fighting far from vegetation or buildings, or the place does not match).
- unclear: not enough information.

## Reporting (`scripts/label_audit_analyse.py`)
- Cohen's kappa for both stages; the share rated `military` in stage A by label class (conflict, environmental, static); and the label precision of
  conflict-related alerts from stage B, as a range (both annotators say yes, at least one says yes) with Wilson 95% intervals.
- Disagreements are reported as such, not resolved into a single answer. The paper states that this audits the weak label, not the model.
