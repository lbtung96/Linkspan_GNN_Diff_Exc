# T23 — Ng = 2 balcony B2/T2 relabel (variant R1)

Written 2026-11-26. Code: `pipeline/z_relabel.py` (template, relabel, `--gates`), `pipeline/z_gates_t23.py`,
`pipeline/z_trainer_check.py`, `pipeline/z_common.py`, `label_sets.py`; hook in `EdgeGATConv_Modal_GNN.py`.
Tables in this folder are written by those stages (`gates.json`, `counts.json`, `relabel_per_structure.csv`,
`cell_test_summary.csv`, `override_coverage.csv`, `trainer_check.json`).

## Cause

Every Ng = 2 deck **with a balcony** was matched against `ref_modes_Ng2_Balcony.npz`, whose
`ref_mode_indices_0based = [2, 3, 4, 5]`. In that template, mode 4 (4.83 Hz) is a torsion of the balcony tip
(torsion index TI = 1.0, span-energy share 0.04) and mode 5 (6.04 Hz) the span bending mode (TI = 0, span 0.70).
So the "B2" template was a torsion and the "T2" template a bending mode. The span torsion is template mode 8
(9.65 Hz, TI = 1.0, span 0.80). The no-balcony template (`[2, 3, 5, 6]`) and the Ng = 3–5 templates are correct.
With the original labels, 568 of the 1375 Ng = 2 population structures (all the balcony ones) fail the cell
test below; every other structure passes it.

## Rule (R1: full re-match against a fixed template)

- `ref_modes_Ng2_Balcony_v2.npz` (root) = the original file with indices `[2, 3, 5, 8]`; the four library fields
  that are copies of the indexed columns (`Phi_u3_target_library`, `Phi_u2_target_library`,
  `freq_hz_target_library`, `library_mode_indices`) are rebuilt the same way. Nothing else differs (the
  signature library is empty in both). The original file is byte-identical (SHA-256 `b1271734…a5c2c`).
- Each affected structure is re-solved from its `params_json` (generator `build_solver_params` / `run_solver`,
  15 modes) and re-matched with the generator's `match_target_modes` and `MODE_MATCH_CONFIG` against v2; the s0
  gate (every selected MAC ≥ 0.85) must hold. The label fields are computed as `assemble_phase1_sample_payload`
  computes them (|φ| over all FE nodes normalised by the column max; `build_signed_mode_shape_payload` against
  v2; `compute_S`). A slot whose FE mode **and** template mode are both unchanged keeps the stored column byte
  for byte; its re-solve agrees to 1.0e-8 (shape) / 7.8e-9 Hz.
- **Label-only.** Every record was simulated from all 15 FE modes (`use_all_modes=True`), so `x_psd`, the 800-d
  coherency and the orientation do not depend on the labels and are not touched. Stale under v2, documented and
  not fixed: the 8-d `edge_attr_cpsd` / `edge_attr_cpsd_resonance` and their `*_matched_freq_hz` (sampled at the
  matched frequencies; read only by edge mode `cpsd_resonance`, which no current network uses).
- The population is **not** regenerated (s0 with v2 would accept 70 previously rejected balcony decks: a
  different population). The stored sets are never rewritten.

Cell test (`z_common.cell_test`, on the 20-station × Ng sensor shape): torsion if TI > 0.5; second order if the
span-energy share (x ≤ 0.5 L) > 0.4; B1 = (bending, first), T1 = (torsion, first), B2 = (bending, second),
T2 = (torsion, second).

## Counts

| | population | T5 fresh_test |
|---|---|---|
| Ng = 2 balcony structures relabelled | 568 | 50 (+1 without v2 labels, below) |
| FE mode changed: B1 / T1 / B2 / T2 | 0 / 78 / 568 / 568 | 0 / 6 / 50 / 50 |
| label column recomputed (FE mode or template mode changed): B1 / T1 / B2 / T2 | 0 / 78 / 27 / 568 | 0 / 6 / 6 / 50 |
| new B2 = the stored "T2" mode (span bending) | 541 | 44 |
| new T2 = FE mode 6 / 7 / 8 / 9 / 10 | 27 / 151 / 346 / 40 / 4 | 2 / 10 / 31 / 7 / 0 |

The labels of every relabelled structure change (B2 and T2 always). Affected structures per split
(`counts.json`): `data/splits` N600 train 59 / val 10, N2000 train 183 / val 23, N5000 train 425 / val 88,
`test.txt` 55 of 500, pool 513 of 5000; `data/splits_v2` (WP-B) N600 59 / 10, N2000 175 / 31, N5000 438 / 75,
test 55; T5 `fresh_test` and `fresh_test_paperexc` 50 of 500 (+1 unavailable).

**One structure has no v2 labels:** T5 `fresh_test/sample_0117` (and the same structure in
`fresh_test_paperexc`). Against v2 no candidate reaches MAC 0.85 for T2; a generator run with v2 would have
rejected it. Under `label_set="v2"` it raises `label_sets.LabelUnavailable`; filter with `label_sets.available()`.
Its threshold-free match is in `relabel_per_structure.csv`.

## Gates (`gates.json`, all pass)

| gate | result |
|---|---|
| template | original byte-identical; v2 differs only in the five index fields; template cells: original B2/T2 fail, v2 all pass |
| original matcher on the re-solve reproduces the stored indices | 619 / 619 |
| re-solve vs stored (stored selection) | frequencies 7.8e-9 Hz, shapes 6.1e-8 (tol 1e-5) |
| selected MAC ≥ 0.85 | min per slot B1 0.880, T1 0.859, B2 0.850, T2 0.862 |
| T2 above B2 | 618 / 618 |
| cell test under v2 | population 5500 / 5500 (orig: 4932), fresh_test 499 / 499 available (orig: 449) |
| unaffected structures, every label field under v2 | 4932 / 4932 population, 449 / 449 fresh_test byte-identical |
| features under v2 vs orig (Phase2AEdgeDataset, 802-d) | node and edge inputs identical (568 relabelled + 100 others); node labels change in 568 / 568, unchanged in 100 / 100 |
| record pools | `records.VariantSet` over T11 `trainval_varexc` + T13 `rec1` (N600 train, 59 relabelled) builds under v2 |
| coverage | every Ng = 2 balcony sample of all 26 stored sets (population, T5, T11, T13, T17, T22) is covered and carries the same stored selection as its source (fresh_test_paperexc: labels equal fresh_test's to 3e-12, a separate generator run) |
| Leknes | v2 template, no hand fixes → `[2, 3, 4, 6]` = the hand-corrected target (orig matcher `[2, 3, 5, 4]` + swap + T2 override #6), frequencies equal the stored FE targets (4.111, 6.875, 8.437, 12.712 Hz) |
| `orig` bit-identical | `trainer_check.json`: archived runs retrained with the edited trainer match their histories number for number |

**Real bridges do not change.** `s6_decomposition`, `u_decomposition`, `r_excitation_realism` and
`infer_phase2a_deterministic_edgegat` re-derive FE targets through the generator's
`load_reference_library_for_ng_variant`, i.e. the original template (`REF_FILE_PATTERN_NG2_BALCONY` is
unchanged), plus Leknes's hand fixes; `s5_zeroshot` / `h_real` read stored targets. Nothing there reads v2.

## Which results move

Any number computed with `label_set="v2"` on a set containing Ng = 2 balcony decks: training on any N (≈ 10 % of
the training structures), synthetic test scores on `test.txt` / `paper_varexc` (55 of 500) and T5 fresh_test
(50), every per-Ng = 2 or per-mode B2/T2 breakdown. Nothing already in `results/` moves: every existing table
was computed with the stored labels, which `orig` (the default) still reads. Real-bridge targets do not move.

## Interface

```python
import label_sets as LS                         # root module
LS.LABEL_SETS                                   # ("orig", "v2")
LS.override_payload(payload: dict, label_set="orig") -> dict   # any loader: replaces LS.LABEL_FIELDS
LS.load_sample(path, label_set="orig") -> dict                 # every field of a stored sample
LS.load_eval_dataset(paths, *, edge_feature_mode, label_set="orig", shape_target_mode="signed",
                     expected_n_modes=4) -> EdgeGATConv_Modal_GNN.Phase2AEdgeDataset
LS.available(path_or_payload, label_set) -> bool              # False only for fresh_test sample_0117 under v2
LS.structure_key(params_json) -> str                          # SHA-256 of params_json, the key of data/labels_v2

import EdgeGATConv_Modal_GNN as eg
eg.set_label_set("v2")                          # module default for every Phase2AEdgeDataset built afterwards
eg.Phase2AEdgeDataset(paths, ..., label_set=None | "orig" | "v2")   # None = module default ("orig")

fr_train.Job(..., label_set="orig" | "v2")      # EdgeGAT only; written to config.json / run_summary.json
```

Data: `data/labels_v2/index.csv` (params_sha256, source, sample, sample_index, v2_status, label_file, stored /
v2 indices), `data/labels_v2/<population|fresh_test>/<stem>.npz` (the label fields, same names and dtypes as the
sample, plus `params_sha256`, `stored_matched_mode_indices`, `v2_status`, `relabel_diag_json`),
`data/labels_v2/MANIFEST.tsv` (SHA-256 per file). GraphSAGE's dataset has no hook (`fr_train` refuses
`label_set != "orig"` for GraphSAGE).
