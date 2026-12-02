# Provenance

Where everything in this repository came from, what was changed on the way, and the evidence that this
repository's code reproduces every result it carries over.

## 1. Origin

This repository was built on 2026-11-24 from the earlier pipeline `Linkspan_GNN_OMA` (the *archive*: private,
frozen, not published). `tools/migrate_from_archive.py` copied code and results and hard-linked or copied the
data; every operation is logged in [docs/migration_log.json](docs/migration_log.json).

| commit | what |
|---|---|
| `270ca44` | **Batch 1**: verbatim copy at archive commit `f4e1ad5`. Code exactly as it ran there (library modules, the paper-pipeline modules the review tasks import, the T5 and T10–T20 scripts, the experiment modules the baselines import, `tools/run_stage.py`) and the T5, T10–T20 results as the reference. |
| `d145475` | Paths re-pointed to this layout (`data/`, `runs/ec`, `runs/paper`, `results/`, `logs/`). No numerical code changed. |
| `7f5a063` | The archive's in-memory patches become library and pipeline code (§2). Reproduction harness. |
| `494b1f2` | **Batch 2**: the finished T20 networks and results, at archive commit `6d14d11`. |
| `e212c48` | T10 pinned to its pre-Phase-P inputs; the fresh-test check made sign-aware; CRLF endings restored in ten files. |
| *(this commit)* | The reproduction: every carried-over result re-computed (§3). |

**One edit to history before publication.** `docs/history/EC_comments_README.md` named the three co-authors
whose review comments the tasks answer and gave a local path to the author's comment spreadsheet. The names were
replaced by the comment-ID initials already used throughout (EC, BS, JX) and the path removed, in every commit;
the commits were rewritten before the first push, with their messages, authors and dates unchanged. No other
file differs from the archive copy because of this.

Results under `results/paper/` are the archived paper's tables and figures (shared excitation record), kept as
history and as the reference for gates. They were produced by the archive's own pipeline and its regression
contract, not re-computed here.

## 2. What changed in the code, and why it changes no number

| change | where | proof |
|---|---|---|
| Paths re-pointed (200 plain string replacements; `REPO` one parent up from `pipeline/`) | `d145475` | every stage re-run below reads and writes the new layout |
| Excitation record as an argument: `simulate_white_noise_from_modal_model(..., seed=None)` (None = the module's SEED 12345, the archived shared record); `t_total` likewise. Replaces setting `SIM.SEED` / `SIM.T_TOTAL` in memory | library simulator; `h_common`, `k_common`, `h_real`, `u_decomposition`, `r_excitation_realism`, `s6.simulate_real` | every stored record re-simulated through the argument (§3.2) |
| Edge modes `cpsd_full`, `geom_orient`, `zero`, `cpsd_full_orient` (802-d) and the amplitude node input as library options (were `fr_edge_modes.install`, `p_common.install_cohorient`, `p_common.install_amp`) | `GraphSAGE_Modal_GNN.py`, `EdgeGATConv_Modal_GNN.py` | byte-identical graphs on 5 samples before committing; training histories and weights below |
| Sign-invariant shape loss as `_compute_multitask_loss(..., shape_loss="signinv")` (was `p_common.install_signinv`) | `GraphSAGE_Modal_GNN.py` | bit-equal on 20 random batches; T16/T17 retrained (§3.3) |
| Trainer as a function, `fr_train.train(Job, pools=...)`; the per-epoch record draw in `pipeline/records.py` (the code of `k_train.install_augmentation`, unchanged). Replaces swapping `fr_train.jobs` and `sys.argv` | `fr_train.py`, `records.py`, `h_/k_/p_/q_/v_train.py` | T17 retrained in full, other set-ups as 50-epoch prefixes (§3.3) |
| T10 pinned to the field inputs and the `s5_zeroshot.csv` it ran against (before Phase P interchanged sensors 7/9 back) | `g_t10_*.py`, `results/T10_channel_order/s5_zeroshot_preP.csv` (bytes of archive `9c1f5da^`) | T10 re-run bit-identical |
| `c_rescore` falls back to `fr_edge_modes` when T1's `t_edge_modes.py` is absent (T1 is archived); `fr_edge_modes` provides every mode the 14 paper networks use | `c_rescore.py` (unchanged code) | rescore tables equal except the recorded module name (§3.1) |
| Stages that study the archived shared record (`c_gen_fresh_test`, `c_fdd`, `x_plot_excitation`) keep the module seed on purpose | — | — |

## 3. Reproduction evidence

Everything here was run on 2026-11-24/25 with the interpreter pinned in `requirements_lock.txt` (CPU, torch
2.3.0+cpu), through `tools/run_stage.py` (each run is in `results/RUN_LEDGER.jsonl`).

**After this evidence was collected, `data/T20` was removed (2026-11-25, 21.8 GB, from this repository and the
archive).** Everything below about T20 records stays as recorded on 2026-11-24; it can no longer be re-run
without regenerating the data (`v_fit_noise`, `v_prepare --check`, `v_prepare --run --workers 16`, about 86 min;
DATA.md). What needs the data: `tools/verify_records.py --sets T20` (§3.2), `v_prepare --check` and `v_eval`
(§3.1: both skipped by `tools/reproduce.py` while the data is absent), and retraining the T20 networks
(`tools/verify_training.py --prefix`, §3.3: needs pools p0–p3). Unaffected: the T20 networks, `v_fit_noise`, every
other task, and `tools/hash_data.py --check` (T20 rows reported as absent). The T20 rows of `records_summary.csv`
and `records_per_sample.csv.gz` are those of the 2026-11-24 run. On the same day `v_prepare.py` changed from
`ProcessPoolExecutor(max_tasks_per_child=...)` to a fresh pool per batch (the setup stopped replacing workers
after ~1500 tasks, CLAUDE.md); checked on 40 records, every array equal to the stored file within 6.0e-8.

### 3.1 Result tables: every scoring stage re-run

`tools/reproduce.py` re-ran each stage behind the carried-over results, in the archive ledger's order and with
its arguments, writing over the committed archive copies; `tools/compare_results.py` then classified every file
whose bytes changed. Per task: [results/reproduction/RESULTS_REPRODUCED.md](results/reproduction/RESULTS_REPRODUCED.md);
per file: [results/reproduction/RESULTS_COMPARED.md](results/reproduction/RESULTS_COMPARED.md).

All 44 steps of the plan (`tools/reproduce.py --list`; T5, T10–T20) ran to exit 0 on 2026-11-24, 18:31–22:27,
while other jobs shared the machine. One earlier attempt at T10's second step failed its gate against the
post-Phase-P table; that is what led to pinning T10 (§2), and the step was re-run after the pin.

| task | stages | files rewritten | byte-identical | numbers within 1e-5 | only timing / path / module strings / row order | generated README text | not rewritten | largest numeric difference |
|---|---|---|---|---|---|---|---|---|
| T5 | 10 | 25 | 14 | 6 | 4 | 1 | 0 | 1.8e-7 (FDD MAC) |
| T10 | 2 | 7 | 7 | 0 | 0 | 0 | 2 | 0 |
| T11 | 10 | 15 | 5 | 5 | 4 | 1 | 7 | 9.5e-7 Hz (FE-twin ceiling frequency) |
| T12 | 1 | 4 | 4 (figures) | 0 | 0 | 0 | 0 | 0 |
| T13 | 8 | 14 | 6 | 2 | 5 | 1 | 3 | 5.6e-8 |
| T14 | 2 | 13 | 13 (incl. 5 figures) | 0 | 0 | 0 | 1 | 0 |
| T15 | 1 | 6 | 1 | 5 | 0 | 0 | 1 | 6.6e-7 (mirror-test MAC) |
| T16 | 2 | 7 | 6 | 0 | 1 | 0 | 2 | 0 |
| T17 | 3 | 11 | 9 | 1 | 1 | 0 | 3 | 2.1e-12 |
| T18 | 1 | 7 | 2 (figures) | 5 | 0 | 0 | 1 | 1.7e-7 (peak-to-background, value ≈ 23) |
| T19 | 1 | 5 | 0 | 5 | 0 | 0 | 1 | 1.9e-6 Hz (FE-twin predicted frequency) |
| T20 | 3 | 12 | 8 | 4 | 0 | 0 | 4 | 2.7e-7 (noise-fit peak-to-background) |

- **Every evaluation of a stored network on stored inputs is byte-identical**: T16's, T17's and T20's synthetic
  and real-bridge tables, T14's input anatomy and all its figures, T10 and T12. In T5 and T11 the scored tables
  differ only in the forward-pass timing column.
- **The numbers within 1e-5 all come from stages that re-solve the FE model** (FE twins of the real bridges,
  re-simulated test structures, FDD on re-simulated responses, the noise fit): ARPACK's `eigsh` has no fixed
  start vector, so its eigenvectors move in the 7th–8th digit, and that is what reaches the scores (at most
  1.9e-6 Hz and 1e-6 MAC, through the network).
- **The three generated READMEs** (T5 `c_report`, T11 `h_report`, T13 `k_report`) differ, by reading the diffs, only in
  their compute-time tables (minutes per stage on this run), the re-pointed paths in their usage lines, and
  gate maxima at the FE re-solve level (e.g. 1.1e-8 → 3.0e-8). T5's also carries one corrected sentence (edge
  modes are library options; it named T1's `t_edge_modes.py`).
- **Not rewritten** (25 files): hand-written READMEs, the training launch records, the data-preparation summaries
  (`prepare_summary.json`, `prepare_checks.csv`: written by the data stages, see §3.2), T11's post-processing
  logs and T10's draft provenance note.

### 3.2 Stored excitation records: re-simulated in memory

The record sets are inputs (hard-linked, read-only), written by the archive's data stages. `tools/verify_records.py`
re-simulated every one of them from the stored structure and its seed through this repository's simulator and
compared the five excitation-dependent arrays (tolerance 1e-5: the FE model is re-solved and ARPACK's `eigsh` has
no fixed start vector), and the graph and labels byte for byte.

Summary: [results/reproduction/records_summary.csv](results/reproduction/records_summary.csv); one row per record in
`records_per_sample.csv.gz`. Maximum absolute difference per set (the labels and graph are byte-identical in
every record):

| set | records | seed base | node PSD `x_psd` | coherency `edge_attr_cpsd_full` | PSD peak `x_psd_row_scale` |
|---|---|---|---|---|---|
| T11 `trainval_varexc` | 600 | 20261125 | 4.1e-7 | 3.6e-7 | 7.0e-7 |
| T11 `paper_varexc` | 500 | 20261126 | 2.5e-8 | 1.5e-7 | 4.4e-8 |
| T13 `rec1`–`rec3` | 3 × 508 | 20261131–33 | 2.8e-7 | 1.0e-6 | 8.8e-8 |
| T13 `trainval_N2000` (T17's pool 0 + validation) | 2000 | 20261125 | 4.0e-7 | 7.1e-7 | 7.1e-7 |
| T13 `trainval_T120`, `paper_varexc_T120` (120 s) | 600 + 500 | 20261125 / 20261126 | 1.9e-7 | 4.5e-7 | 2.8e-7 |
| T17 `rec1`–`rec3_N2000` | 3 × 1700 | 20261131–33 | 1.3e-7 | 8.2e-7 | 5.3e-7 |
| T20 `deck_p0`–`p3` | 2000 + 3 × 1700 | 20261160–63 | 4.8e-7 | 1.9e-7 | 1.1e-6 (relative 2.9e-7) |
| T20 `deck_test` | 500 | 20261169 | 9.0e-8 | 8.9e-8 | 1.5e-7 |
| T20 `walk_p0`–`p3` | 2000 + 3 × 1700 | 20261170–73 | 1.9e-7 | 2.3e-7 | 6.9e-3 (relative 2.0e-7) |
| T20 `walk_test` | 500 | 20261179 | 1.7e-7 | 8.9e-8 | 2.5e-3 (relative 1.5e-7) |
| **all 21 sets** | **26,024** | | | | **0 failures** |

**One tolerance was corrected after the first run.** `x_psd_row_scale` is the only key in physical units (each
node's PSD peak before normalisation: about 10 under deck forcing, up to 5×10⁵ under the T20 walkers). The
first full run judged it at 1e-5 absolute like the normalised keys and flagged 578 of the first 2240 walker
records (absolute differences up to 5.7e-3 on values up to 4.8×10⁵), while every other key passed. The key is
now judged at 1e-5 relative above 1 (the rule of `tools/compare_results.py`), and all 15,200 T20 records were
re-simulated under it: the largest relative difference is 2.9e-7. T11/T13/T17 records had already passed the
stricter absolute rule and were kept.

T5's two fresh test sets (500 new structures each) were written by the archive's generator wrapper.
`tools/verify_fresh_test.py` regenerated the first 10 structures per girder count of each set (a true prefix:
each Ng draws from its own stream): 40 + 40 structures pass, max difference 6.0e-8 and 1.5e-7. The raw
eigenvector sign differs from the stored one in 83 and 82 of 160 modes (eigsh's sign is arbitrary per solve);
the four keys taken before sign alignment agree up to that sign, and the aligned labels agree to 2.7e-11.

### 3.3 Networks: retrained through this repository's trainer

`tools/verify_training.py` retrains through the stage wrappers' own entry points (`h_train`, `k_train`,
`p_train`, `q_train`), each run in its own process with 2 torch threads, into `runs/repro/` (never over the
archived runs), and compares with the archived run: the training history number for number
(`t_gates.same_history`: epoch, every loss, MAE, sizes, seed, learning rate) and, for full runs, the weights of
`best_model.pt` and `last_model.pt` bit for bit, the best epoch and the best validation loss.
Summary: [results/reproduction/training_summary.csv](results/reproduction/training_summary.csv).

**T17, the main-network candidates: all six retrained in full** (N = 2000, 4 record pools, 1000 epochs;
2026-11-24 18:03–22:59, four at a time):

| run | history (1000 epochs) | best_model.pt | last_model.pt | best epoch (re-run / archive) |
|---|---|---|---|---|
| `ec_t17_cohorient_signinv_N2000_s123` | equal | bit-identical | bit-identical | 679 / 679 |
| `ec_t17_cohorient_signinv_N2000_s124` | equal | bit-identical | bit-identical | 754 / 754 |
| `ec_t17_cohorient_signinv_N2000_s125` | equal | bit-identical | bit-identical | 784 / 784 |
| `ec_t17_orient_signinv_N2000_s123` | equal | bit-identical | bit-identical | 362 / 362 |
| `ec_t17_orient_signinv_N2000_s124` | equal | bit-identical | bit-identical | 487 / 487 |
| `ec_t17_orient_signinv_N2000_s125` | equal | bit-identical | bit-identical | 92 / 92 |

Identical weights mean every T17, T19 and T20 number computed from these networks follows from this
repository's trainer, not only from the archived checkpoints.

**Every other training set-up: the first 50 epochs** (2026-11-24 23:00–23:26, four at a time). There is no
learning-rate schedule and no early stopping, so a 50-epoch run is the archived run's beginning; all 15
histories are equal to the archived ones number for number:

| task | runs (50 epochs each, history equal) | archived length |
|---|---|---|
| T11 | `ec_varexc_edgegat_N600`, `ec_varexc_edgegat_geomorient_N600` | 5000 epochs |
| T13 | `ec_t13_coh_K1_N600`, `_K4_N600`, `_K1_N600_T120`, `_K1_N2000`, `ec_t13_orient_K4_N600` | 400 |
| T16 | `ec_t16_none_signinv`, `_coh_signinv`, `_coh_signinv_amp`, `_cohorient`, `_cohorient_signinv`, `_orient_signinv` | 400 |
| T20 | `ec_t20_deck_cohorient_signinv_N2000_s123`, `ec_t20_walk_cohorient_signinv_N2000_s123` (one seed per excitation) | 1000 |

Together these cover every training path the archive used: one record per structure (T11), the per-epoch draw
over four record pools (T13, T16, T17, T20), 120 s records (T13), the sign-invariant loss, the 802-d edges and
the amplitude node input (T16), and T20's deck-forcing records.

## 4. Not reproduced here, and why

- **T1–T4 and T6–T9** were not carried over (archived): T1–T3 replicate the archived paper's shared-record
  protocol, T4's training was never launched, and T6–T9 (sensitivity checks, analyses of stored outputs,
  fine-tuning variants, facts read from code) concern the archived paper's networks. Their results stay in the
  archive.
- **Data-writing stages** (`h_prepare`/`k_prepare`/`q_prepare --part data`, `v_prepare --run`,
  `c_gen_fresh_test`) were not re-run into `data/`: their outputs are the hard-linked inputs. They are verified
  in memory (§3.2), the fresh test sets by prefix. `data/T20` itself was removed on 2026-11-25 (see §3).
- **Training other than T17** was verified by 50-epoch prefixes, not in full (T11's two arms trained 5000 epochs,
  T13's and T16's 400, T20's 1000 epochs on 2000 structures × 4 record pools). A prefix is the full run's
  beginning number for number, because there is no learning-rate schedule or early stopping; the evaluation
  stages then score the archived checkpoints.
- **Timing columns** (`forward_ms_median`, `forward_s`, minutes in T5's compute table) are machine noise and
  differ on every run.
- **`results/paper/`** is the archived paper's output, carried as history (§1).

## 5. Tasks added after the restructure

**T21, GraphSAGE screen (2026-11-25)**, `pipeline/w_*.py`, `results/T21_graphsage_screen/`. Not carried over from
the archive: new code, trained and scored here. It copies T16's design (T13's own-record pools, sign-invariant
loss, N = 600, 400 epochs, seed 123) and changes only the layer. Library edits, all additive:
`fr_train` lets the GraphSAGE branch use record pools (`records.py`; `VariantSet` reads the two feature
dimensions with `getattr`) and the sign-invariant loss, `GraphSAGE_Modal_GNN` gains the 802-d
`cpsd_full_orient` mode, `s5_zeroshot.evaluate` takes a checkpoint loader. Gates, all passed before training
(`results/T21_graphsage_screen/train_checks.json`, `eval_gates.json`):

- **a, old path:** the archive's four GraphSAGE jobs through `fr_train`, 3 epochs, equal the archived `runs/paper`
  histories number for number (0 differing values in each).
- **b, pool wrapper:** GraphSAGE (geom_orient + MSE, and cpsd_full_orient + sign-invariant), 2 epochs, plain vs
  K = 1 vs K = 4 copies of one pool: history, `best_model.pt` and `last_model.pt` bit-identical.
- **c, 802-d edges:** equal EdgeGAT's and equal the 800-d coherency then the 2-d orientation, exactly; the other
  modes' dimensions unchanged.
- **d, archived results:** 40 of the 44 carried-over `tools/reproduce.py` steps re-run through `run_stage.py` (all
  except the two `c_fdd` steps and the two T20 steps that need the removed data), 28 minutes: all exit 0, no result file
  DIFFERENT under `tools/compare_results.py` (20 numeric within 1e-5, 7 timing-only, 3 generated READMEs). The
  steps cover every module the edits touch: the GraphSAGE library (T5 `c_rescore` scores the paper's GraphSAGE
  ablation runs, `c_excitation_diag`, T14/T15), `fr_train` and `records.py` (the T11, T13, T16 and T17 trainer
  gates), and `s5_zeroshot` (every real-bridge scorer: T11, T13, T16, T17, T19). T5's FDD (`c_fdd`) imports none of them.
- **e, scoring:** T21's scorer re-scores T16's `ec_t16_orient_signinv` and `ec_t16_cohorient_signinv` on all
  three synthetic sets (difference 0.0 in every mean and per structure) and on the nine real bridges (36 rows
  each, difference 0).

**T23, Ng = 2 balcony relabel, and T24, sealed unseen test sets (2026-11-26, WP-A)**, `pipeline/z_*.py`,
`label_sets.py`, `results/T23_relabel_ng2/`, `results/T24_unseen_test/`. New code and data; no archived number
moves. Library edits, all additive and opt-in:

- `ref_modes_Ng2_Balcony_v2.npz` (new; the original template is byte-identical). Read only by `z_relabel.py` and
  `z_gen_unseen.py`; the generator's constants and every real-bridge path still read the original.
- `EdgeGATConv_Modal_GNN`: `LABEL_SET` / `set_label_set()` and `Phase2AEdgeDataset(..., label_set=None)`; for
  `"orig"` (the default) the payload is built exactly as before, for `"v2"` `label_sets.override_payload` replaces
  the label fields of the Ng = 2 balcony structures from `data/labels_v2/`.
- `fr_train`: `Job.label_set` (default `"orig"`, recorded in `config.json` / `run_summary.json`),
  `checkpoints/best_shape_model.pt` (lowest validation shape loss), `epoch_times.csv`, shape-best in the resume
  state (read with `.get`). Bookkeeping only; `best_model.pt` rule unchanged.

Proof that nothing moved (`results/T23_relabel_ng2/trainer_check.json`, `gates.json`): `ec_t16_cohorient_signinv`
(802-d, sign-invariant, 4 pools) and `ec_varexc_edgegat_N600` (T11) retrained for 30 epochs through
`tools/verify_training.py --job` with the edited trainer: histories equal the archived runs number for number
(0 differing values each). `tools/reproduce.py --tasks T16` (`p_train --check`, `p_eval`): both exit 0, no result
file changed (`compare_results.py`: 0 files). Under `"v2"` the node and edge inputs are identical to `"orig"` and
the labels of the 4932 unaffected population structures byte-identical; T13/T17/T22 record pools receive the same
labels per structure (`records.VariantSet` builds). T24's records re-simulate through `h_common.resimulate_payload`
(the T13 path) within 1.5e-7.

**T24 sealed unseen test sets, what reproduces (2026-11-26/28).** `pipeline/z_gen_unseen.py`, checks in
`pipeline/z_check_t24.py`, `results/T24_unseen_test/`. The two sets (500 structures each, `data/T24_unseen_in`,
`data/T24_unseen_out`) are this repository's own data, not hard-linked to the archive. They regenerate from the
registered seeds (parameters 20261300 / 20261302, records 20261301 / 20261303, DATA.md) with
`z_gen_unseen.py --run in|out`; the FE model is re-solved, so a regenerated record equals the stored one only to
the `eigsh` level (about 1e-7), not byte for byte. Checks (`checks.json`, both sets pass): 12 records per set
re-simulated through `h_common.resimulate_payload` differ by at most 1.5e-7 (coherency; `x_psd` 7e-9); loading
under both label sets, label consistency, every selected MAC >= 0.85, no structure shared with the population,
T5 or the other set, and (outside set) only the designated parameter outside its range. The sets were **scored
once, on 2026-11-28**, after epochs, seeds, checkpoint rule and label set were fixed (`results/T25_downstream/`);
no network was loaded on them before. Re-scoring them is reproducible (below) but is no longer a sealed
evaluation; a new claim that needs an unseen set needs a new one. The in-range set was scored a second time on
2026-11-30, for the architecture comparison (`score/T24_unseen_in_arch`): 15 networks whose design (model, edge
inputs, N, epochs, seeds, checkpoint rule) was fixed before they were scored. Nothing was chosen from those scores.
On 2026-12-01 the user made T24 an ordinary test set (T26 has its own sealed set); it was scored a third time on
2026-12-01/02 for T26's 71 new networks (`results/T26_ablation/score/T24_unseen_in_t26*`).

**T25 downstream re-run, what reproduces (2026-11-26 to 28).** `pipeline/d_*.py`, `results/T25_downstream/`; 104
networks in `runs/T25` (main N = 2000 x 5000 epochs, the N = 100 to 5000 sweep, EC-04 ablations, zero-amplitude
diagnostics, two mask arms, 15 GraphSAGE / EdgeGATConv architecture runs added 2026-11-30), all with label set `v2` (T23) and one own record per training structure. Library
edits are additive and opt-in (`label_set`, `shape_loss="signinv_amp"`, the `psd_mask` node mode, shape-best
checkpoint and epoch times): the default paths are unchanged, shown by 120 pre-existing job specs fingerprinted
identical before and after, by the `signinv` path retrained bit-identical for 5 epochs, and by T23's
`trainer_check.json`.

- **Bit for bit.** Inference and scoring from the stored networks (`d_score`, `d_sparse`, `d_robust`, `d_decomp`,
  `d_ec18_labelmac`) at 2 torch threads: re-scoring the main network reproduced the run-1 rows with maximum
  difference 0.0; stored per-node predictions (`*/preds/`) are regenerated by re-inference. Training with the
  same job (`d_train.py --job`), seeds, split lists and 2 threads follows the `fr_train` path verified for T17
  (§3.3); no T25 network was retrained in full to confirm it.
- **By construction.** `data/splits_v2` draws 0-7 (`d_splits.py`: nested, fixed roles, the 50 earlier list hashes
  unchanged when draws 3-7 were added; copies and checks in `results/T25_downstream/splits/`). The N = 5000
  record pool (`data/T25_pool5000`): 2000 files are T13's, hard-linked, and 3000 simulated with the same seed base
  (20261125) and stream index; gate `pool5000/gates.json`: code path vs T13 within 6e-8, all 3000 new files pass
  (labels within 1.1e-8 Hz, every copied key identical).
- **Mask data gates** (`data/T25_mask`, 8000 samples; `mask_arm/full_gates.json`, `full_load_check.json`): dense
  reproduction vs T13 within 8.9e-7, every non-excitation key byte-identical, sensor rows vs dense within 4.7e-7,
  the layouts equal analysis 3's propagated inputs exactly (2000 checked, 0.0), one epoch loads finite.
- **EC-18 replay** (`ec18/gates.json`, G1-G4): the replay of the generator's 6724 candidates reproduces the
  population (accepted = `summary.csv`, 1224 logged rejections).
- **Archive gate.** `d_decomp.py --gate`: a T17 network through the T25 path equals T19's rows (1e-5).
- **Not exact.** Timing columns (`train_times.csv`, `*_s`, forward times); anything that re-solves the FE model
  (`d_sparse`'s re-simulation of each test record, `d_decomp`'s FE twins, EC-18's v2 re-match) to about 1e-7.
- **Trained on another computer (2026-12-01).** `t25_sweep_N2000_s126`, `_N2000_s127`, `_N5000_s126` and
  `_N5000_s127` (sweep seeds 126-127, so that every sweep N has seeds 123-127) were trained on the desktop NTNU01219
  (i9-11900F, torch 2.3.0+cpu, 2 threads) from code commit `d906308`, and copied back with SHA-256 checks. They are
  not retrain-verified: a laptop retrain may differ in the last float bits. Their `config.json` holds desktop paths
  (`d_score.val_files` maps them to this repository's `data/`), and `d_train --launch` would refuse to resume them
  here. Scoring them is exact. Record: `manifest/E_remote_desktop_2026-12-01.md`; scores
  `score/T24_unseen_in_s123_127`, `score/val_s123_127`, figures `fig_sweep_s123_127`. `Paper_Results/fig_sweep` (and `fig_sweep_validation`) is this
  5-seed version (`d_figures.py --score-tag _s123_127 --plain-stems --fig-dir Paper_Results`); the 8-seed version is
  `results/T25_downstream/figures/fig_sweep`.
- **Local only.** The per-structure tables `*/per_sample.csv.gz` (152 MB; score, sparse, robust) were removed from
  the commits and are gitignored; they stay on the working machine. `results/T25_downstream/LOCAL_TABLES.tsv`
  lists path, size and SHA-256. Regenerate by re-running `d_score`, `d_sparse` and `d_robust` over every network
  (`ls runs/T25`) and compare the checksums.
- **Not carried by this repository.** The networks, `data/T25_*`, `data/splits_v2` and `data/labels_v2` are not in
  git (DATA.md).

**T26 model x edge input and torsion identification, what reproduces (2026-12-01 to 02).** `pipeline/t26_*.py`,
the T26 parts of `pipeline/d_*.py`, `results/T26_ablation/`, `results/T26_sealed/`. 71 new networks are in
`runs/T26`:
- 30 grid runs;
- 33 N-test jobs, of which 21 are new (12 are T25 runs reused as the identical job);
- 8 seed-vs-split runs.

Library and stage edits are additive:
- new edge modes `cpsd_real`, `cpsd_mag` and their `_orient` variants;
- `Job.extra` keys `split_draw` / `training_seed` / `t26_kind` recorded in `config.json` and `run_summary.json`;
- `d_score` / `d_decomp --results T26`;
- `d_score.val_curve` reads a recorded split draw;
- `d_train --collect` on `runs/T26`;
- `check_resume` reads GraphSAGE's `phase1_dir` / `n_epoch`; it had refused to resume any partial GraphSAGE run.

Pre-existing jobs are unchanged (`results/T26_ablation/train/t26_gates.json`).
- **Bit for bit.** Scoring and real-bridge decomposition from the stored networks at 2 threads (`d_score`,
  `d_decomp`, `t26_torsion`, `t26_figures`).
- **Trained on two computers.**
  - The N test and seed vs split trained on the laptop (i7-13700H) from `d7a678d`.
  - The grid trained on the desktop NTNU01219 (i9-11900F) from `d7a678d`. Its `d_train.py` was replaced by
    `6f89219`'s at 23:15 on 2026-12-01 (that commit was `9b33878` before the 2026-12-02 history rewrite, which changed only the trip record); that is a launch-check fix only, the training path is unchanged.
  - Both use torch 2.3.0+cpu and dgl 2.2.1.
  - Eleven grid runs were stopped and resumed from `checkpoints/resume.pt`, which holds every RNG state. On CPU
    the continuation is bit-identical to an uninterrupted run (`s3_check_trainer.py`).
  - The 30 grid run folders were copied back and every file matched on SHA-256 (390 files).
  - Desktop runs are not retrain-verified here: a laptop retrain may differ in the last float bits. Their
    `config.json` holds desktop paths, which `d_score.val_files` maps to `data/`.
  - Train times of the two machines are not comparable. For about one hour the desktop ran 11 trainings at once.
- **Sealed set.** `data/T26_sealed_in`: 500 in-range structures, seed bases 20261410 / 20261411, gates in
  `results/T26_sealed/gates.json`. No network has been loaded on it.
- **Local only.** `results/T26_ablation/**/per_sample.csv.gz` and `**/preds/`; checksums in
  `results/T26_ablation/LOCAL_TABLES.tsv`.
