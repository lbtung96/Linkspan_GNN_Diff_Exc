# CLAUDE.md

Guidance for Claude Code working in this repository.

This is the **main pipeline since 2026-11-24**: every simulated structure has **its own excitation record**.
It was built from the frozen archive `../Linkspan_GNN_OMA` (commit `f4e1ad5`; T20 at `6d14d11`), whose paper pipeline gave
every structure the same record (the defect found in the co-author review, EC T5). What was kept, what was
archived and why: [RESTRUCTURE_MANIFEST.md](RESTRUCTURE_MANIFEST.md). What reproduces, and how faithfully:
[PROVENANCE.md](PROVENANCE.md). The archive's own rules are in `docs/history/CLAUDE_archive.md` — read
them only for history; this file is authoritative here.

Start with [README.md](README.md) and [pipeline/README.md](pipeline/README.md).

---

## Hard rules

1. **Run everything from the repository root, through `tools/run_stage.py`** —
   `python tools/run_stage.py pipeline/<stage>.py [args]`. It sets the working directory, logs to `logs/`
   and appends to `results/RUN_LEDGER.jsonl`. Library modules read some paths relative to the working
   directory (`SSI_modal_infor/`, `phase3_real_graphs/`).

2. **Every new simulation passes an explicit excitation seed.** `simulate_white_noise_from_modal_model(...,
   seed=...)`; the pipeline uses `np.random.SeedSequence([base, structure_index])`. `seed=None` falls back to
   the module's `SEED = 12345` — the archived paper's single shared record. Only the history stages that
   *study* that record (T5 `c_gen_fresh_test`, `c_fdd`; T12 `x_plot_excitation`) may rely on the fallback.
   Never reuse a seed base: the registry is in [DATA.md](DATA.md). Test bases stay disjoint from training
   bases.

3. **Never write into a hard-linked data set.** The population (`data/population/`), the own-record sets
   (`data/T11`, `T13`, `T17`, `data/T5/fresh_test*`), `data/field_inputs_v2/` and `data/legacy_preP/`
   are hard links to the archive's files, marked read-only. `data/T25_pool5000/` (2000 files hard-linked to T13, 3000
   own), `data/T25_mask/`, the sealed `data/T26_sealed_in/` and `data/T24_unseen_in/`, `data/T24_unseen_out/` are read-only too. A stage that rewrote one in place would change the
   archive too; that is why they are read-only. New data goes to new folders. Re-simulation checks compare in
   memory (`tools/verify_records.py`). **`data/T20` was removed on 2026-11-25** (21.8 GB, from both repositories;
   training on deck/walker excitation brought no benefit). The T20 networks, code, results and the hash rows
   stay; the tools skip T20 while the folder is absent. To regenerate it, if ever needed: `v_fit_noise.py`, then
   `v_prepare.py --check`, then `v_prepare.py --run --workers 16` (about 86 min, 21.8 GB; seeds in DATA.md), and
   check with `tools/verify_records.py --sets T20`. Once regenerated, `data/T20` is this repository's own data,
   not linked to the archive.

4. **CPU torch only; 2 torch threads per training process.** Thread count is part of bit-reproducibility
   (inference differs in the last float32 bit across thread counts; the T17 real-bridge rows reproduce only
   at torch's default thread count, s6-style rows only at 2). The GPU does not help this model.

5. **Memory: at most three N = 2000 networks with four record pools training at once.** Each holds about
   7 GB resident / 9.4 GB committed. Six at once (2026-11-24) exhausted the 32 GB of RAM, killed one run and
   grew `pagefile.sys` to 59 GB, filling C:. N = 600 runs and orientation-only runs are small.

6. **Library modules stay flat at the root, with their file names.** Every internal import is
   `from <module> import ...`. Since the restructure they *may* be edited, but only additively and so that
   every archived result still reproduces bit for bit (`tools/reproduce.py`, `tools/verify_*.py`). Do not
   reformat the two lines `OUT_DIR = Path("population_dataset_modes4")` / `N_STRUCTURES_TOTAL = 800` in
   `generate_population_dataset_modes4.py`: `pipeline/s0_generate_population.py` patches them by exact match.

7. **Never hand-edit a results table.** Every table under `results/` is written by a stage.

8. **This repository is public on GitHub (`lbtung96/Linkspan_GNN_Diff_Exc`). Push code, results and docs
   only.** `data/`, `runs/`, `logs/`, `field_measurements_raw/`, `SSI_modal_infor/`, `phase3_real_graphs/`
   and `manifest/cleanup_*.md` are gitignored — keep them so. Check `git status` before every push.

9. **Close out any change that produces numbers:** run it through `run_stage.py`; re-run
   `tools/reproduce.py` for the tasks it touches (or say why not); say which numbers moved and by how much;
   update PROVENANCE.md if what reproduces changed; commit with the numbers in the message.

10. **This folder is the one home of the pipeline.** Every run, log, data set and result ends up here, on
    `main`. A git worktree beside it (e.g. `..\Linkspan_GNN_OMA_Diff_Exc_<task>`) or a clone on another computer
    (the desktop, `manifest/E_remote_desktop_2026-12-01.md`) is temporary. When its task ends, do four things:
    - merge its branch into `main`;
    - move its gitignored outputs (`runs/`, `logs/`, per-structure tables, `preds/`) into this folder, with no
      overwrites, checking `LOCAL_TABLES.tsv` checksums;
    - commit or hand over any uncommitted edits;
    - remove it (`git worktree remove`, then delete the branch).

    Worktrees here link `runs/`, `data/` and the other gitignored input folders to this folder with junctions.
    Remove every junction with `rmdir` (it removes the link only) before deleting a worktree: a recursive delete
    through a junction deletes its target. Never write the desktop's address or login into a tracked file; use
    placeholders.

---

## What the pipeline is (since 2026-11-24; protocol decided 2026-11-26, T23 to T25)

| | |
|---|---|
| Structures | the archive's 5500 (1375 per Ng 2–5, generator seed 20260507); **v2 labels** (T23: the Ng = 2 balcony B2/T2 relabel, `label_set="v2"`, the default of every T25 stage; `"orig"` stays the library default) |
| Records | one own record per training structure (60 s white support noise), `SeedSequence([base, idx])`; T22 found no training variation that helps. Older tasks (T13–T17) used four records per structure (`pipeline/records.py`) |
| Network | EdgeGATConv, edges `cpsd_full_orient` = 800-d complex coherency + 2-d orientation (802-d) |
| Loss | sign-invariant shape loss + 0.25 × frequency MSE (`Job(shape_loss="signinv")`) |
| Main network | T25: N = 2000 (1700 train / 300 validation, `data/splits_v2` draw 0), 5000 epochs, seeds 123–125, checkpoint = best total validation loss (`best_model`, chosen on validation). T17 (1000 epochs, four records) is superseded |
| Test sets | **T26 sealed in-range set** (`data/T26_sealed_in`, 500, built 2026-12-01): no network is loaded on it until the user fixes the recommended configuration; then it is scored once. T24 (`data/T24_unseen_in` / `_out`, 500 each; scored once on 2026-11-28, again 2026-11-30) is an **ordinary test set since 2026-12-01**. Choices are made on validation + `paper_varexc` |
| Downstream | T25: sweep N = 100–5000, EC-04 edge inputs, sparse measurement, two sensor-mask arms (`mask`, `maskflag`; N = 2000, 1000 epochs), real bridges, fine-tuning, robustness, EC-18 |
| Field inputs | `data/field_inputs_v2` only (Phase P: loggers x40131 / x40133 in SSI order) |

**Decided:** the above, and that the checkpoint rule is best total validation loss. **Still open:** the population was
admitted with the original Ng = 2 balcony template (the relabel is label-only; the v2 template would admit 70 of the
444 rejected decks, EC-18), and the sealed sets' Ng = 2 balcony decks were filtered by v2 (T24 README). Do not call
anything a new unseen result without a new unseen set. Results: `results/T25_downstream/README.md`; model x edge
input and torsion identification (T26): `results/T26_ablation/README.md`. **The user's decisions for the new paper,
and every point still open (framing, main network, the sealed T26 scoring): `docs/PAPER_DECISIONS.md`. Read it
before any paper or framing work, and add a dated line when the user decides something.**

## Things that are easy to get wrong

- **Torsion is not identified in many runs at small N** (validation T1 or T2 MAC < 0.8; EdgeGATConv 802-d: 7/8 runs at
  N = 100, 1/8 at N = 800, none from N = 1000; GraphSAGE coherency + orientation still 1/5 at N = 2000). It is a
  result, not a fault (user, 2026-12-01): count it, show it, keep it in every mean, never exclude or replace a seed.
  Whether a run escapes the no-torsion plateau depends on the seed-split pair (T26). Look at per-mode MAC before
  quoting a mean; `pipeline/t26_torsion.py` tabulates it for every run.
- **`d_score` and `d_decomp` rewrite their output folder:** always pass every network of that folder (`ls runs/T25`;
  T26 networks go to `results/T26_ablation` with `--results T26` and their own `--tag`).
- **Per-structure tables are local-only** (gitignored, never pushed): T25 `per_sample.csv.gz` (152 MB), T21/T22
  `*per_sample*` and T22 `fdd_rows.csv.gz` (25 MB). Checksums in each folder's `LOCAL_TABLES.tsv`; T25's regenerate
  by re-running `d_score` / `d_sparse` / `d_robust`. New per-structure tables follow the same rule.
- **Never edit `pipeline/d_common.py`, `d_train.py` or a library module while `d_train --launch` is running:** each new
  training subprocess imports the files on disk.
- **Two FE solvers; only the population one is used here.** The FE twins and the "FE target" frequencies and shapes
  in this repository come from the population-generation solver (`grid_modal_Kinematic_MPC.py`: generic default E,
  rho, support springs and sections; only geometry and added mass are set per bridge). They are not calibrated to the
  field (Hellesylt B1 is 5.42 Hz there). The user has a separate, FEMU-updated "Polished python FE solver" outside this
  repository (Hellesylt B1 3.478 Hz). Decision 2026-11-25: SSI results are not compared with the FEMU-updated model
  within the GNN identification framework. Real-bridge scores stay "vs SSI" and "vs FE target from the population
  solver"; never bring the polished solver's frequencies or shapes into a GNN comparison. When quoting an FE-vs-SSI
  gap (e.g. the 2.24 Hz mean over 9 bridges x 4 modes), say it is the generic population solver's.
- **The T26 set is sealed.** Load no network on `data/T26_sealed_in` until the user fixes the recommended configuration;
  then score it once. T24 is an ordinary test set since 2026-12-01, but no choice (epochs, seeds, checkpoint, design)
  is made on it.

- **The sign-invariant loss and the best-validation rule.** The checkpoint is chosen on the total validation
  loss; the frequency head overfits, so one orientation run picked epoch 92. A shape-only rule is an open
  decision, not a fix to apply silently.
- **Torsion's sign is undetermined without a left/right cue** (T13–T16). MSE on signed torsion labels pulls the
  prediction to zero; that is why the loss is sign-invariant. The B1 label sign also flips with Ng.
- **The shared record was a left/right label** (T14, T15). Any result computed on the paper's record
  (`runs/paper/`, `data/population` features, `fresh_test_paperexc`) is about the old pipeline.
- **Field inputs:** only `data/field_inputs_v2`. `data/legacy_preP/` has sensors 7 and 9 interchanged and is
  read only by T10's history stages and s5a's legacy gate. The E5 and E17 builders still *default* to it —
  pass the post-P root explicitly in any new code.
- **SSI labels and the two T2 FE-target overrides (Hellesylt T2 → #7, Leknes T2 → #6) are label-only**
  (archive CLAUDE.md, still true): never let them change which modes are simulated.
- **The Ng = 2 balcony B2/T2 label swap** (568 of 5500 structures label a torsion mode "B2") is still in the
  stored labels (`orig`); T23's `v2` set fixes it at load time. Every number computed with `orig` before T25 is on the
  old labels; mixing the two label sets in one comparison is wrong.
- **Fixed conventions** (unchanged from the archive): modes `["B1", "T1", "B2", "T2"]`; node features Welch PSD
  (Hamming, 2048/1024/2048, first 400 bins) row-normalised by max-abs; coherency `Pxy/sqrt(Pxx Pyy)`
  interleaved Re/Im, 800-d; bandpass 1.5–20 Hz zero-phase; real recordings 128 Hz interpolated onto the
  400-bin training grid (Δf = 0.09765625 Hz). Checkpoints: node dim 400, edge dim 800 / 802 / 2.
- **Tolerances.** Inference over stored inputs is bit-reproducible at a fixed thread count (`--atol 0`). Anything
  that re-solves the FE model (`eigsh`, no fixed start vector) reproduces to about 1e-7; use 1e-5.
- **`results/paper/` and `runs/paper/`** are the archived paper's tables and networks (shared record). They are
  gate references and history, never baselines for a new claim.
- **Never use `ProcessPoolExecutor(max_tasks_per_child=...)` here.** On this Python 3.11 / Windows setup it
  stopped replacing workers after ~1500 tasks and waited for ever, with no error (verify_records, 2026-11-24). Use
  a fresh pool per batch, as `tools/verify_records.py` now does, and write partial results as you go.
- **Re-run result files differ from the committed ones in timing columns** (`forward_ms_median`, `forward_s`,
  `*_s`, compute-time tables in generated READMEs). That is not a change in a result; `tools/compare_results.py`
  separates it from one.

## Verification

```bash
python tools/reproduce.py --list            # every analysis stage behind the carried-over results
python tools/reproduce.py --report          # results/reproduction/RESULTS_REPRODUCED.md
python tools/compare_results.py             # how each changed result file differs: timing / strings / numbers
python tools/verify_records.py              # every stored record re-simulated in memory (1e-5)
python tools/verify_training.py --report    # retrained networks vs the archived runs
```
