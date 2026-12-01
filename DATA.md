# Data, networks and field files (not in git)

This repository is public; its inputs are not. Everything below is gitignored. Each file's SHA-256 is in
[DATA_MANIFEST.tsv.gz](DATA_MANIFEST.tsv.gz) and each folder's count, size and folder hash in
[data_summary.csv](data_summary.csv) (`tools/hash_data.py`; `--check` verifies a copy).

"Linked" folders are NTFS hard links to the archive `../Linkspan_GNN_OMA` (same bytes, no extra disk), marked
read-only; "copied" ones are independent copies. `tools/migrate_from_archive.py` made both.

## Inputs

| folder | what | from the archive | how |
|---|---|---|---|
| `data/population/samples_phase2_bandpass/` | the 5500 structures (1375 per Ng 2–5): parameters, FE labels, graph, and features under the **shared** record 12345 | `Final_results_for_paper/data/pop_broadband/` | linked |
| `data/splits/` | train / validation manifests per N, the 500-structure test list | `Final_results_for_paper/data/splits/` | copied |
| `data/splits_v2/` | **T25 nested splits with fixed roles** (EC-27; own data, written by `pipeline/d_splits.py`): the unions U_N are those of `data/splits`, each pool structure keeps one role (train / val, ~15 % val per Ng, low-discrepancy rule) at every N; `pool.txt` and `test.txt` identical to `data/splits`. Versioned copy and checks in `results/T25_downstream/splits/`. This is split **draw 0** (training seed 123) | `d_splits.py` | written |
| `data/splits_v2/draw1/` ... `draw7/` | **T25 per-seed split draws 1-7** (EC-27 option b, seeds 124-130 = draws 1-7; draws 1-2 from 2026-11-26, draws 3-7 added 2026-11-27 for the extra small-N sweep seeds 126-130; `pipeline/d_splits.py --draws`): per Ng, a permutation of the U_2000 members then of the other pool members (`SeedSequence([20261321, draw, Ng])`), U_N = first N/4 per Ng, roles by draw 0's rule along that order; nested in N, fixed roles within a draw, U_2000 / U_5000 the same sets as draw 0; sizes equal draw 0's. 16 lists each; copies and checks in `results/T25_downstream/splits/draw{1..7}/`, `draws_checks.json`, `draws_summary.csv` | `d_splits.py --draws` | written |
| `data/T25_pool5000/samples/` | **T25 own-record pool for N = 5000** (own data, `pipeline/d_pool5000.py`): one record per structure of U_5000 under base 20261125 (the 2000 T13 `trainval_N2000` samples, hard-linked, + 3000 new simulated ones; 60 s, 5000 npz, same file names and format as T13, read-only) | `d_pool5000.py` | 2000 linked + 3000 written |
| `data/T25_mask/pool{0..3}/samples/`, `checks/` | **T25 sensor-mask arm (EC-30 / EC-41; own data, `pipeline/d_mask_prepare.py`)**: the N = 2000 union (T13 `trainval_N2000`, its own record 20261125) under four **sparse** sensor layouts per structure (analysis 3's `outer`/`all` x n menu, no `dense` entry; layout seed 20261320), the unmeasured nodes filled by the production propagation operator; same file names, keys and labels as T13 plus five `mask_*` keys; 8000 npz, 11.5 GB (11.46 GB), written 2026-11-26 in 48 min on 6 workers; gates `results/T25_downstream/mask_arm/full_gates.json` and `full_load_check.json` pass. Serves both mask arms (`t25_mask_*`, `t25_maskflag_*`) and all three split draws (U_2000 is the same set in each). Pool 0 is also the validation input. Design: `results/T25_downstream/mask_arm/DESIGN.md` | `d_mask_prepare.py` | written |
| `data/T25_mask_pilot/` | the mask arm's pilot: 20 structures (5 per Ng) x 4 pools, 110 MB; regenerated 2026-11-26 with the sparse-only layout menu (no `dense` entry) | `d_mask_prepare.py --pilot 5` | written |
| `data/T11/trainval_varexc`, `paper_varexc` | N600 train + val, and the paper's test structures, own record each | `EC_comments/data/T11/` | linked |
| `data/T13/rec1..3`, `trainval_N2000`, `trainval_T120`, `paper_varexc_T120` | records 1–3 (N600), pool 0 and validation (N2000), 120 s records | `EC_comments/data/T13/` | linked |
| `data/T17/rec1..3_N2000` | records 1–3 of the N2000 training structures | `EC_comments/data/T17/` | linked |
| ~~`data/T20/{deck,walk}_{p0..p3,test}`, `checks/`~~ | T20's deck-forcing and walker records with a noise floor | `EC_comments/data/T20/` | **removed 2026-11-25** (see below) |
| `data/T22/<set>/samples`, `checks/` | **T22 excitation study (own data, written by `y_prepare.py --run`, not linked)**: 2 training + 10 test sets of the N600 split / the 500 paper test structures under transformed support excitation (colour, narrowband peak, spatial correlation, measurement noise, 30 s records); 600 + 600 + 10 x 500 = 6200 samples, 8.3 GB (written 2026-11-25, 19 min on 16 workers) | `y_common.SETS` | written |
| `data/T22/fdd/` | T22 phase 2b resume files of `y_fdd.py` (per set: chosen-setting FDD rows, gate rows, timing; 12 sets x 500 structures; not tracked, the tracked copy is `results/T22_excitation_study/fdd_rows.csv.gz`). `data/T22` is in `DATA_MANIFEST.tsv.gz` / `data_summary.csv` since 2026-11-25 (`tools/hash_data.py --add data/T22`; every earlier row unchanged) | `y_fdd.py` | written |
| `data/T5/fresh_test`, `fresh_test_paperexc` | 500 new structures (parameter seed 20261123) under one new record / the paper's record | `EC_comments/data/T5/` | linked |
| `data/labels_v2/` | **T23 relabel of the Ng = 2 balcony decks (own data, `pipeline/z_relabel.py --run`)**: the label fields of the 568 population and 50 fresh_test Ng = 2 balcony structures re-matched against `ref_modes_Ng2_Balcony_v2.npz` (+ 1 fresh_test structure marked infeasible), keyed by structure (SHA-256 of `params_json`, `index.csv`); applied at load time by `label_sets.py` (`label_set="v2"`); 621 files, 89 MB, `MANIFEST.tsv` | `z_relabel.py` | written |
| `data/T24_unseen_in/`, `data/T24_unseen_out/` | **T24 sealed unseen test sets (own data, `pipeline/z_gen_unseen.py --run in/out`)**: 500 new structures each (125 per Ng 2–5), in-range / one key parameter up to 25 % of the range width beyond the training range; one record each (white support noise, 60 s, all modes, bandpass; bases 20261301 / 20261303); `t24in_` / `t24out_` file names, `test.txt`, `MANIFEST.tsv`. Scored 2026-11-28; `unseen_in` scored again 2026-11-30 (architecture comparison), so from 2026-12-01 it is an ordinary test set and the sealed in-range set is `data/T26_sealed_in` | `z_gen_unseen.py` | written |
| `data/T26_sealed_in/` | **T26 sealed in-range test set (own data, `pipeline/z_gen_unseen.py --run t26`, gates `z_check_t26.py --seal`, built 2026-12-01)**: the T24 `in` recipe with new seed bases, because `T24_unseen_in` was scored more than once (it is an ordinary test set from 2026-12-01): 500 new structures (125 per Ng 2-5), training ranges, v2 labels, one own record each (white support noise, 60 s, all modes, bandpass; bases 20261410 / 20261411); `t26in_` file names, `test.txt`, `MANIFEST.tsv`; every file read-only. **Sealed: no network loaded, nothing predicted or scored; to be scored once, after the recommended model and edge input are fixed** (`results/T26_sealed/`) | `z_gen_unseen.py` | written |
| `data/field_inputs_v2/` | GNN field inputs of the nine bridges, Phase P sensor order (`s5a_field_inputs.py`) | `Final_results_for_paper/data/field_inputs_v2/` | linked |
| `data/legacy_preP/` | the pre-Phase-P field outputs and features (sensors 7 and 9 interchanged): T10 history only | `field_modal_filtering_outputs/`, `experiments/E5_real_transfer/phase3_corrected/` | linked |
| `field_measurements_raw/` | raw 128 Hz recordings and SSI-picked files of the bridges (byte-identical to the archive's external "For GNN" folder) | `field_measurements_raw/` | copied |
| `SSI_modal_infor/` | SSI labels (`mode_selection.json`, `*_Data_picked.mat`, grids) | `SSI_modal_infor/` | copied |
| `phase3_real_graphs/` | the bridges' graph packages and FE targets (with the two T2 overrides) | `phase3_real_graphs/` | copied |
| `experiments/E6_controls/task2_raw/` | FE targets read by s5 / s6 | same | copied |
| `experiments/E19_mode_identification/cache/`, `experiments/E18_population_basis/prior.npz` | the class prior and spectra the template / FDD baselines read | same | linked / copied |

**T20 data removed 2026-11-25** (21.8 GB, 17,700 files; from this repository and from the archive; training on
deck/walker excitation brought no benefit). The T20 networks (`runs/ec/ec_t20_*`), code and results stay, and so
do the T20 rows of `DATA_MANIFEST.tsv.gz` and `data_summary.csv` (`tools/hash_data.py --check` reports them as
absent, not as failures). Regenerate with `python tools/run_stage.py pipeline/v_fit_noise.py`, then
`pipeline/v_prepare.py --check`, then `pipeline/v_prepare.py --run --workers 16` (about 86 min, 21.8 GB). Seeds
are in the registry below. Check with `tools/verify_records.py --sets T20` (1e-5; not bit-identical, because the
FE re-solve reproduces to about 1e-7); the regenerated folder is then a separate copy, not linked to the archive.
Re-scoring the synthetic T20 tables needs only `deck_test` / `walk_test`; retraining needs the pools p0–p3.

## Derived data (rewritten by stages, not linked)

`data/T5/fdd`, `data/T5/predictions`, `data/T11/predictions`, `data/T13/predictions`, `data/T10`, `data/T15`,
`data/T19/sims`: written by `c_fdd`, `c_rescore` / `h_eval` / `k_eval`, `g_t10_*`, `n_mirror_test`,
`u_decomposition`.

## Networks

| folder | what |
|---|---|
| `runs/ec/ec_varexc_*` | T11 pilot arms (N600, 5000 epochs, one record per structure) |
| `runs/ec/ec_t13_*` | T13 feasibility arms (400 epochs) |
| `runs/ec/ec_t16_*` | T16 sign-test arms (400 epochs) |
| `runs/ec/ec_t17_*` | **T17: the main-network candidates** (N2000, 1000 epochs, seeds 123–125) |
| `runs/ec/ec_t20_*` | T20: deck forcing / walkers + noise floor (N2000, 1000 epochs, seeds 123–125) |
| `runs/paper/` | the archived paper's 14 networks (shared record) and its trainer-check run: history and gate references |
| `runs/repro/` | retrainings made by `tools/verify_training.py` to prove reproduction |

## Seed registry

Never reuse a base. Records are `np.random.SeedSequence([base, structure_index])` unless noted.

| seed | use |
|---|---|
| 20260507 | population parameters (generator, 5500 structures) |
| 12345 | **the archived paper's single excitation record, shared by every structure** (history only) |
| 20261123 | fresh-test parameters (T5); T5 report bootstraps (`c_report.BOOT_SEED`); T4 / T6 random layouts (archive) |
| 20261124 | `fresh_test`'s record: one int seed shared by its 500 structures |
| 20261125 | pool 0 and validation records (T11, T13, T17); T25 `pool5000` extends it to the other 3000 structures of U_5000 (the stream index is the global structure index, as before, so the 5000 records are one consistent set; no new base) |
| 20261126 | test records (`paper_varexc`, `paper_varexc_T120`) |
| 20261127 | real-bridge FE-twin records, T11 (`[base, LOOCV position, k]`) |
| 20261130 | per-epoch record draw (`default_rng([20261130, epoch])`) |
| 20261131–33 | pools 1–3 (T13, T17) |
| 20261140 | T18 FE-twin forces (`[base, bridge, k]`) |
| 20261150 | T19 FE-twin records (`[base, bridge, k]`) |
| 20261160–63, 20261169 | T20 deck forcing: pools 0–3, test |
| 20261170–73, 20261179 | T20 walkers: pools 0–3, test |
| 20261189 | T20 noise-fit noise (`[base, bridge, excitation]`) |
| 20261200 | T22 `noise_trainval` measurement noise (ALPHA_s = 0.2); the white records underneath are base 20261125 (derived from 20261125) |
| 20261201 | T22 `mixed_trainval` draws per record: colour alpha ~ U[0, 2], rho ~ U[0, 0.9], narrowband on/off (p 0.5); white records derived from 20261125 |
| 20261202 | T22 `mixed_trainval` common signal c (three rows, one per DOF direction) |
| 20261203 | T22 `mixed_trainval` narrowband stream (centre ~ U[2, 15] Hz, then the noise rows) |
| 20261209 | T22 ALPHA_s fit noise (`[base, bridge]`; the fit stage `y_fit_noise.py`) |
| 20261290 / 91 / 92 | T22 test noise at ALPHA 0.2 / 0.5 / 1.0 (`test_noise_a020` / `a050` / `a100`); white records derived from 20261126 |
| 20261293 | T22 `test_nb` narrowband stream (centre, then noise); white records derived from 20261126 |
| 20261294 / 95 / 96 | T22 common signal c at rho 0.5 / 0.9 / 1.0 (`test_rho05` / `rho09` / `rho10`); white records derived from 20261126 |
| 20261299 | T22 `y_prepare --check` narrowband template (a statistic of the check only; no data) |
| 20261300 | T24 `unseen_in` structure parameters: `SeedSequence(20261300).spawn(4)`, one stream per Ng 2–5, drawn as the generator's `main()` draws them (`z_gen_unseen.py`) |
| 20261301 | T24 `unseen_in` records (`[base, idx]`, idx 0–499) |
| 20261302 | T24 `unseen_out` structure parameters: `default_rng(SeedSequence([base, Ng, slot]))`, slot 0–124; also the Ng = 6 feasibility pilot's parameters (`[base, 6, 9999]`, solved and matched only, no data) |
| 20261303 | T24 `unseen_out` records (`[base, idx]`, idx 0–499) |
| 20261320 | T25 mask arm: sensor-layout draw per structure (`default_rng(SeedSequence([base, idx])).choice(menu, 4, replace=False)`, `d_mask_common.draw_layouts`); no excitation record (the records are 20261125's) |
| 20261321 | T25 per-seed split draws 1-7 (EC-27 option b; draws 3-7 added 2026-11-27 for training seeds 126-130, draw = seed - 123): the order within each Ng, `default_rng(SeedSequence([base, draw, Ng]))` - a permutation of the U_2000 members, then of the other pool members (`d_splits.py --draws`); no record. The zero-amplitude diagnostics (`t25_diag_amp_*`) and the EC-04 N = 1000 runs draw no new stream: same seeds / draws as the runs they copy |
| 20261340 | T25 EC-29 random sensor layouts: `default_rng(SeedSequence([base, structure index, k, draw])).choice(candidates, k, replace=False)` (`d_ec29_random.py`); no excitation record |
| 20261401 / 20261402 | T25 EC-18 label-MAC analyses (`d_ec18_admission.py`, `d_ec18_labelmac.py`): permutation-test stream (`default_rng(20261401)`, `+1` for the correlations) and bootstrap of the label-MAC correlation (20261402); no data, no record |
| 20261410 | T26 sealed in-range set structure parameters: `SeedSequence(20261410).spawn(4)`, one stream per Ng 2-5, drawn as the generator's `main()` draws them (`z_gen_unseen.py --run t26`) |
| 20261411 | T26 sealed in-range set records (`[base, idx]`, idx 0-499) |

## Folder sizes and hashes

Hashed on 2026-11-24 after the reproduction runs: **51,774 files, 48.2 GB**, in 100 folders (21.8 GB and 17,700 files
of that were `data/T20`, removed on 2026-11-25). Per folder (file
count, bytes, folder hash): [data_summary.csv](data_summary.csv). Per file: [DATA_MANIFEST.tsv.gz](DATA_MANIFEST.tsv.gz).
The derived folders and the gate runs (`runs/ec/*_gates`) were rewritten by the reproduction itself, so their
hashes are those of this repository's runs. `runs/repro/` (the retrainings) is not hashed.
