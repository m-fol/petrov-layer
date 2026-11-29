# Adversarial training against the white-box feature attacker: analysis plan

Written 23 Nov 2026, before any adversarially trained model had been trained or scored. Anything not listed here, or done differently, is reported as a
deviation. All hyper-parameters below are fixed now; none is tuned after seeing a result.

## Why
The weakest result of the paper is robustness: an adaptive white-box attacker who pastes real conflict signatures for the sensors it controls pushes the
ungated layer's false-alarm rate to 41-48% in cross-validation and about 80% in the main-area forward test, at a 5% target. This test asks whether training
against that attacker lowers those rates, what it costs on clean data, and whether any gain carries to attackers the training did not use.

## Method (fixed)
- Model, features, labels, ensemble size (M = 5), temperature scaling, conformal threshold on the score p_conflict, and every training hyper-parameter as in
  `configs/real.json`; escalation policy is the ungated layer. Only the training loop changes (`petrov/adversarial.py`).
- Attack pool. For every non-conflict training alert (environmental and static), 32 candidate versions are built by replacing the features of the sensors the
  attacker controls with those of a randomly drawn real conflict training alert. The controlled set is drawn once per alert, uniformly from thermal (T),
  thermal and optical (TO), thermal, optical and radar (TOR).
- Each epoch, with the current model, the candidate with the highest conflict probability is chosen for every alert (the white-box best-of-32 attack). One batch of
  such adversarial examples (half the size of the clean batch, drawn at random from the chosen candidates, labelled with the alert's true non-conflict class)
  is added to every clean batch, and the loss is the clean cross-entropy plus the adversarial cross-entropy with equal weight.
- Validation and early stopping use the clean validation loss as before. Calibration of the conformal threshold uses clean calibration alerts only.

## Comparison
For every setting, the standard ensemble (same recipe, same seeds, no adversarial term) and the adversarially trained (AT) ensemble are trained on the same
data and scored on the same alerts, so the only difference is the training objective.
Settings: (1) the main-area nested blocked cross-validation, 5 outer folds, same folds and seeds as `runs/cv` (AT only; the standard model is read from
`runs/cv`); (2)-(5) models trained on the whole main period and scored without retuning on the main-area forward test, the southern area 2022-24, Luhansk and
the southern forward test (the transfer recipe of `scripts/transfer_south.py`).

Attacks scored at the thresholds calibrated on clean data for alpha = 0.05 (also 0.02 and 0.10 reported):
- trained-distribution attacks, fresh donors: adaptive T, TO and TOR with 50 candidates per alert;
- held-out attacks, not used in training: TOR with 200 candidates, T with 200 candidates, and sensor sets not in the training mix (optical only; radar only; optical and radar).
Attacked alerts are non-conflict test alerts only; the metric is the share escalated (false-alarm rate under attack), with 95% block-bootstrap intervals.

## Predictions (judged after scoring)
- A1 Robustness gain in cross-validation. AT lowers the false-alarm rate under the adaptive T, TO and TOR attacks (50 candidates) by at least 10 percentage points
  each, relative to the standard layer (41-48% in the existing analysis).
- A2 Transfer of the gain. In at least three of the four train-on-main settings, AT lowers the adaptive TOR (50 candidates) rate by at least 10 points.
- A3 Clean cost is small. Pooled out-of-fold, at alpha = 0.05: recall of AT is no more than 5 points below the standard layer, AUROC no more than 0.03 below,
  and the clean false-alarm rate lies between 2% and 8% (the conformal threshold is recalibrated for AT).
- A4 Held-out attackers. Against the TOR attack with 200 candidates in cross-validation, AT remains at least 10 points below the standard layer. If the gain
  shrinks to under 5 points against this or the other held-out attacks, the paper states that the robustness is specific to the trained attacker.

## Decision rules fixed in advance
- All predictions and all outcomes are reported, in the paper if they fit and in the repository otherwise.
- If A1 fails, the paper reports that adversarial training did not help and the robustness weakness stands. No second AT variant (other weights, pool sizes,
  attacks) is tried after seeing results; if one is explored it is labelled exploratory and reported with the number of variants tried.
- If AT lowers the attack rate only by lowering recall (A3 fails), it is reported as a trade-off, not as a robustness gain.
- Not tested here: attackers that perturb features continuously (gradient attacks), imagery-level attacks, or a fixed-budget attacker. The paper says so.

## Code state
Hashes of `petrov/adversarial.py` and `scripts/adv_eval.py` are recorded in `runs/adv/hashes.txt` after they are written and before any run.

## Outcome (runs/adv/cv/results.csv, runs/adv/settings/results.csv; false-alarm rate under attack at alpha = 0.05)
- A1 PASSED. Cross-validation, adaptive T / TO / TOR: standard 42.3 / 44.7 / 47.2% -> AT 5.9 / 10.7 / 11.4% (reductions 36, 34, 36 points). The standard model reproduces runs/cv
  (41.4 / 44.1 / 47.5%).
- A2 PASSED. Adaptive TOR, standard -> AT: main forward 79.0 -> 10.4%; Luhansk 95.7 -> 8.8%; south 2022-24 40.3 -> 3.8%; south forward 42.5 -> 4.8% (all four settings, more than 10 points).
- A3 FAILED. Clean cost: cross-validation recall 19.8 -> 12.1% (-7.7 points), AUROC 0.747 -> 0.663; main forward recall 38.1 -> 17.6%, AUROC 0.836 -> 0.719; Luhansk recall 53.4 -> 22.4%
  (58 conflict alerts), AUROC 0.811 -> 0.684; south 16.6 -> 11.2%, 0.854 -> 0.784; south forward 34.8 -> 26.1%, 0.907 -> 0.848. Clean false-alarm rate stayed 3-6%. Reported as a trade-off,
  as fixed in advance. AT's clean AUROC is close to the context-only baseline's (CV 0.70, main forward 0.66, south forward 0.89), which no sensor attacker can change.
- A4 PASSED for larger budgets: TOR with 200 candidates, CV 60.8 -> 13.6%, main forward 90.6 -> 11.6%; T with 200 candidates, CV 52.8 -> 6.1%. NO GAIN, and none needed, for sensor sets not in training
  (optical only, radar only, optical+radar): the standard model's rates are already 7-13%, AT's 6-10%.
- Not tested: gradient/continuous attacks, imagery attacks. No second AT variant was tried.

## Deviations
(1) In the cross-validation the standard ensemble is retrained inside `scripts/adv_eval.py` with the same folds and seeds as `runs/cv` (instead of being read from it), because the held-out attacks were not run for it before; its trained-distribution attack numbers are compared with `runs/cv` as a check.
(2) A crash test with 2 epochs, 2 members and 5 candidates per alert was run on fold 0 before the real runs (`--smoke`); its numbers were not used. It also showed that training is about 40 times faster with `OMP_NUM_THREADS=4` (thread oversubscription), which is now used for all runs; it does not change any result.

