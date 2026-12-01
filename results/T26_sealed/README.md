# T26 - second sealed in-range test set (SEALED)

Built 2026-12-01T12:22:50+00:00 by `pipeline/z_gen_unseen.py --run t26`; gates by `pipeline/z_check_t26.py`. Data: `data/T26_sealed_in` (gitignored; `MANIFEST.tsv`, DATA.md).

> **SEALED: no network has been loaded on it and no prediction or score computed on it. To be scored once, after the recommended configuration (model and edge input) is fixed.** Do not use it for model selection, tuning or intermediate checks.

## Why

`T24_unseen_in` was scored more than once (2026-11-28 main network, 2026-11-30 architecture comparison), so it is an ordinary test set from 2026-12-01. T26 is a new in-range set of the same recipe, generated before the final model and edge input are chosen.

## What it is

The T24 `in` recipe (`results/T24_unseen_test/README.md`) with new seed bases: 500 new structures, 125 per Ng 2-5, training ranges, production generator functions with the population's s0 patches (Ng >= 3 spacing up to 3000 mm, every selected MAC >= 0.85), Ng = 2 balcony decks matched against `ref_modes_Ng2_Balcony_v2.npz` (v2 labels, label-set `orig` and `v2` read the same values), one own excitation record per structure (white uncorrelated support acceleration, 60 s, all 15 FE modes, 1.5-20 Hz bandpass).

| | |
|---|---|
| structure parameters | `SeedSequence(20261410).spawn(4)`, one stream per Ng, gen.main's draw order |
| records | `SeedSequence([20261411, idx])`, idx 0-499 (Ng 2 -> 0-124, 3 -> 125-249, 4 -> 250-374, 5 -> 375-499) |
| files | `samples/t26in_<idx>_Ng<ng>_phase1_gnn.npz`, `test.txt`, `summary.csv`, `candidates.csv`, `chosen.json`, `generation_config.json`, `MANIFEST.tsv` |
| balcony decks at Ng = 2 | 55 of 125 |
| T2 above B2 | 500 of 500 |
| in-range acceptance (candidates up to the last kept one) | Ng 2 0.68, Ng 3 0.84, Ng 4 0.88, Ng 5 0.93 |

The caveat of T24 applies: the population's Ng = 2 balcony decks passed the MAC gate against the original template, these against v2 (EC-18).

## Gates (`gates.json`)

| gate | pass |
|---|---|
| 500 files, 125 per Ng, MANIFEST matches | yes |
| loading (EdgeGAT dataset, label sets orig = v2, node 400-d, edge 800-d / 802-d) | yes |
| labels (y_freq float32, abs = \|signed\|, min selected MAC 0.8503, templates as designed, cell test) | yes |
| records re-simulated (12), max abs diff 6.0e-08, tol 1e-5 | yes |
| no structure shared with the population, T5 fresh_test(_paperexc), T24_unseen_in, T24_unseen_out | yes |
| every parameter inside the training ranges | yes |
| seed bases unused elsewhere in the repository | yes |
| every file read-only | yes |

Overall: **pass**. Generation wall time 533 s (pass 1 18 s), gates 96 s.
