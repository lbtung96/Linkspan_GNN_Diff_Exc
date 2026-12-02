# Linkspan GNN — operational modal analysis with an excitation record per structure

A graph neural network (EdgeGATConv) that predicts the first four mode shapes and frequencies (B1, T1, B2, T2)
of linkspan bridge decks from ambient acceleration spectra, trained on a population of finite-element
structures and tested zero-shot on nine instrumented Norwegian linkspans.

This repository is the **main pipeline since 2026-11-24**. It continues an earlier one (archived, not
public) after a co-author review found two defects:

1. **One excitation record for every simulated structure.** The simulator re-seeded its white noise with the
   same seed for every structure, so all 5500 training and test structures shared one excitation realisation.
   The networks used that record as a left/right label for the deck: on structures with records of their own,
   the earlier main network fell from 0.93 to about 0.38–0.41 mean MAC. **Here every structure has its own
   record** (`SeedSequence([base, structure index])`), training structures four of them, drawn one per epoch.
   A sign-invariant shape loss and coherency + orientation edges (802-d) restore synthetic accuracy: 0.948 ±
   0.004 on unseen records (T17), level with a no-sensor class template (0.946). T17 was the candidate; the
   current main network is T25's (below): 0.971 ± 0.001 on the T24 unseen structures (sealed when scored on 2026-11-28; an ordinary test set since T26).
2. **Two field sensors interchanged in the network's inputs.** Loggers x40131 / x40133 (sensors 7 and 9) were
   swapped in the GNN field inputs at all nine bridges; the SSI labels were always correct. Only the corrected
   inputs are used here.

## The current pipeline (T23 to T25)

| | |
|---|---|
| Structures, labels | the 5500 population structures; **T23** relabels the 568 Ng = 2 balcony decks whose "B2"/"T2" were a torsion and a bending mode (`label_set="v2"`, opt-in in the library, the default of every T25 stage; `results/T23_relabel_ng2/`) |
| Records | one own record per training structure (60 s, white uncorrelated support excitation), `SeedSequence([base, idx])` |
| Network, loss | EdgeGATConv, edges coherency + orientation (802-d), sign-invariant shape loss + 0.25 × frequency MSE, 2 CPU threads |
| Main network | N = 2000 (1700 train / 300 validation, `data/splits_v2` draw 0), 5000 epochs, seeds 123–125; checkpoint = best total validation loss |
| Test sets | **T24** unseen synthetic sets (500 in range, 500 outside range), sealed and scored once on 2026-11-28 (`results/T24_unseen_test/`), an ordinary test set since 2026-12-01; **T26** sealed in-range set (500, `results/T26_sealed/`), unopened until the recommended configuration is fixed; `paper_varexc` for continuity |
| Downstream analyses | **T25** (`results/T25_downstream/`): population sweep N = 100 to 5000, edge-input ablation (EC-04), sparse measurement and the sensor-mask arms (EC-30), real-bridge zero-shot and gap decomposition, leave-one-bridge-out fine-tuning, robustness to excitation changes, admission-rule analysis (EC-18) |
| Model and edge input | **T26** (`results/T26_ablation/`): EdgeGATConv and GraphSAGE x 8 edge inputs at N = 2000, an N test (400 / 1000 / 2000 x 5 seeds), seed vs split, and why some runs do not identify the torsion modes |

T24 in-range result (mean MAC over modes, frequency MAE; T24 was sealed and scored on 2026-11-28, and is an ordinary test set since T26): main network 0.971 / 0.151 Hz;
outside the training ranges 0.953 / 0.236 Hz; on the nine real bridges zero-shot against SSI 0.521 (0.653 after
fine-tuning). Many runs at small N do not identify the torsion modes; validation shows it (T26). Details, caveats
and the stage list: [results/T25_downstream/README.md](results/T25_downstream/README.md),
[results/T26_ablation/README.md](results/T26_ablation/README.md).

## Layout

```
<library modules>        flat at the root (FE model, mode matching, simulator, GNN layers, graph builders)
pipeline/                stage scripts; see pipeline/README.md for the task map
results/<task>/          tables and a README per task (T5, T10-T25); results/paper/ = the archived paper's tables
results/reproduction/    evidence that this repository reproduces every carried-over result
experiments/             the few archive experiment modules the baselines import (E5, E14, E16-E19)
tools/                   run_stage.py (run + log + ledger), reproduce.py, verify_records.py, verify_training.py,
                         migrate_from_archive.py (how this repository was built)
docs/history/            the archive's CLAUDE.md and the review-task index
RESTRUCTURE_MANIFEST.md  what was kept, archived or changed, and the open decisions
data/, runs/, logs/      not in git (inputs, networks, logs; see DATA.md)
```

## Running

Python 3.11 with torch 2.3.0+cpu, dgl 2.2.1, numpy 1.26.4, scipy 1.17.1 — the exact environment every result
was computed in is pinned in [requirements_lock.txt](requirements_lock.txt). CPU only. From the repository root:

```bash
python tools/run_stage.py pipeline/d_train.py --list         # the T25 networks (main, sweep, ec04, mask, diag)
python tools/run_stage.py pipeline/d_score.py --nets <runs> --test-set paper_varexc   # score networks in runs/T25
python tools/run_stage.py pipeline/q_eval.py --workers 8     # e.g. score the T17 networks (history)
python tools/reproduce.py --list                            # every stage behind the results, in order
```

Data, networks and the field recordings are not in this public repository (DATA.md lists them with hashes).
T20 data removed 2026-11-25 (21.8 GB; training on deck/walker excitation brought no benefit). Regenerate with
`python tools/run_stage.py pipeline/v_fit_noise.py`, then `pipeline/v_prepare.py --check`, then
`pipeline/v_prepare.py --run --workers 16` (≈86 min, 21.8 GB); DATA.md has the seeds. The checks skip T20 meanwhile.

## Status

- **Every carried-over result (T5, T10–T20) reproduces with this repository's code** (2026-11-24): all 44
  analysis stages re-run, every number equal or within 1e-5 (the FE re-solve); the six T17 networks retrained
  bit-identical; every stored excitation record re-simulated (the T20 data was removed afterwards, 2026-11-25). Evidence: [PROVENANCE.md](PROVENANCE.md) and
  `results/reproduction/`.
- **T23–T25 (2026-11-26 to 28):** relabel, the T24 sealed test sets and the downstream re-run are done; the protocol above
  was fixed on validation evidence before the T24 sets were scored once. The current sealed set is T26's (`data/T26_sealed_in`,
  built 2026-12-01), not yet scored. What reproduces and how: PROVENANCE.md
  §5. The per-structure tables (`per_sample.csv.gz`, 152 MB) are kept locally, not in git; checksums in
  `results/T25_downstream/LOCAL_TABLES.tsv`.
- Still open (RESTRUCTURE_MANIFEST.md §5 has the history): the population was admitted with the original Ng = 2
  balcony template (the relabel is label-only; the v2 template would admit 70 more decks, EC-18); the T24 and T26
  sets' Ng = 2 balcony decks were filtered by that v2 template.
