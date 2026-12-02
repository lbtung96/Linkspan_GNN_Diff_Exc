# Manifest: a training trip to the desktop, 2026-12-01 (T25 sweep seeds 126 and 127 at N = 2000 and 5000)

Written 2026-12-01 on the laptop after the four networks came back. Code state: `d906308` (the commit that registered
the seeds). Nothing here was pushed to GitHub.

## Purpose

Every T25 sweep N should have seeds 123-127, so that the sweep figure compares equal seed counts. N <= 1000 already had
seeds 123-130; N = 2000 and N = 5000 had only 123-125. `d906308` registered seeds 126 and 127 at those two N
(`pipeline/d_common.py`, split draws 3 and 4). The four missing runs are `t25_sweep_N2000_s126`, `_N2000_s127`,
`_N5000_s126` and `_N5000_s127`; each is a 1000-epoch EdgeGATConv run (edges `cpsd_full_orient`, `signinv` loss,
label set `v2`, 2 torch threads) on `data/T25_pool5000/samples`, checkpoint rule best total validation loss, exactly as
the other sweep runs. They were trained on a second computer because the laptop was busy.

## The machine

NTNU01219: Intel i9-11900F (8 cores / 16 threads), 64 GB RAM, Windows 10. Environment: Python 3.11.6 and the
`Linkspan_GNN_FineTuning/.venv-dgl` virtual environment, both copied from the laptop (not reinstalled): torch 2.3.0+cpu,
dgl 2.2.1, 2 torch threads per run. Working copy `C:\Tung_GNN_Runs\Linkspan_GNN_OMA_Diff_Exc`, a git checkout of
`d906308` whose `origin` is a bare repository on the same machine (how-to below).

## What was copied to the desktop, and how it was checked

- `data/T25_pool5000/samples`: 5000 `.npz` and 5000 `.check.json`, 7,187,355,547 bytes.
- 1,756 further repository and `data/` files (split lists, labels, manifests, code inputs).
- SHA-256 of every file computed on both machines and compared: 0 mismatches.

## The launch

```
python tools/run_stage.py pipeline/d_train.py --launch sweep --seeds 126 127 \
  --names t25_sweep_N2000_s126 t25_sweep_N2000_s127 t25_sweep_N5000_s126 t25_sweep_N5000_s127 --slots 7 --max-parallel 4
```

All four ran concurrently (`--slots 7`: 2.5 + 2.5 + 1 + 1 slots as the launcher accounted them). Times are the desktop's
local clock, from the run files:

| run | started | finished | `train_time_s` | best epoch | best val loss |
|---|---|---|---|---|---|
| `t25_sweep_N2000_s127` | 11:52 | 14:46 | 10417 (2.9 h) | 796 | 0.02133 |
| `t25_sweep_N2000_s126` | 11:52 | 15:08 | 11721 (3.3 h) | 543 | 0.02659 |
| `t25_sweep_N5000_s126` | 11:53 | 19:24 | 27018 (7.5 h) | 761 | 0.02010 |
| `t25_sweep_N5000_s127` | 11:53 | 19:24 | 27043 (7.5 h) | 558 | 0.02194 |

The launcher exited 0 (ledger line: `seconds` 27132.1); each run exited 0; no log contains an error. A second Claude
session (T26) started training on the same CPU later in the day, in its own worktree and its own run folders. That
slowed these runs (median epoch time 9.5 s and 7.8 s for N = 2000 seeds 126 and 127, against 5.3 to 8.6 s for seeds
123 to 125) and affects the timing columns only (`train_time_s`, `epoch_times.csv`); it does not change what is computed.

## What came back

- Four run folders into `runs/T25/` (13 files each: `config.json`, `run_summary.json`, `training_history.csv`,
  `epoch_times.csv`, `frequency_normalization.json`, `splits.json`, the three split lists and four checkpoints
  `best_model.pt`, `best_shape_model.pt`, `last_model.pt`, `resume.pt`), 52 files, 8,595,078 bytes.
- Five logs into `logs/`: `T25_train_<run>.log` (4) and `pipeline__d_train__launch_sweep___seeds_126_127___names_t.log`.
  No name collided with an existing laptop file.
- Transfer: `tar` over `ssh`, staged outside the repository, SHA-256 of all 57 files computed on both sides: 0 mismatches.
  Only then moved into place.
- Ledger: one line appended to `results/RUN_LEDGER.jsonl` (the desktop's launch line, 2026-12-01T18:24:26Z, verbatim).
  The desktop's line 888 (a 2-epoch smoke test with `--run-root C:\Tung_GNN_Runs\smoke`) was not copied. Laptop lines
  1-887 were identical to the desktop's (checked by hash) and the laptop had nothing beyond 887.
- The desktop's `train_times.csv` and `train_launch.json` (overwritten by the launcher with these four runs only) were
  not copied; `d_train --collect` rebuilt `train_times.csv` on the laptop (+4 rows).

SHA-256 of `checkpoints/best_model.pt` (all 242,722 bytes):

| run | sha256 |
|---|---|
| `t25_sweep_N2000_s126` | `116ec08e6bb73fb8c75c56f79269a8f3cac8d0872c1181713b1871fcc1592172` |
| `t25_sweep_N2000_s127` | `7fd1a5df6170685191bb386f81b9d02f78f83e3c5c363cbe0383563d6fb461b4` |
| `t25_sweep_N5000_s126` | `ad364afd8e6f2f40665697d3aae5002c83e84f1fc34d6fa85c76cc17fd99405b` |
| `t25_sweep_N5000_s127` | `4fd8bffc51fe245cd8f66157dc52679ab924e435dc0f8069cbbaa8ecf7808e5f` |

## Scoring on the laptop

`d_score` on the 40 sweep networks seeds 123-127 (`t25_sweep_N{100,200,400,600,800,1000,2000,5000}_s123..s127`), into
tagged folders so the untagged ones stay as they were:
`score/T24_unseen_in_s123_127` (sealed in-range set, 500 structures, no structure dropped) and `score/val_s123_127`
(each network on its own validation set). Figures `fig_sweep_s123_127` and `fig_sweep_validation_s123_127` in
`results/T25_downstream/figures/`; since 2026-12-02 `Paper_Results/fig_sweep` and `fig_sweep_validation` are the same 5-seed figures (`d_figures.py --score-tag _s123_127 --plain-stems --fig-dir Paper_Results`; the 8-seed version stays in `results/T25_downstream/figures/fig_sweep`; the untagged
`fig_sweep*` files were not touched, SHA-256 unchanged). The 36 older networks scored again reproduce the untagged
rows exactly in every column except the forward-time column (`fwd_ms_median`), 108 run x checkpoint rows in each set.
Per-structure tables (`per_sample.csv.gz`) and `preds/` stay local; checksums in `results/T25_downstream/LOCAL_TABLES.tsv`.

## Caveats

- **Not bit-identical to a laptop retrain.** The networks were trained on another CPU (i9-11900F; the laptop is a
  different one). Training with the same job, seeds, split lists and 2 threads follows the verified `fr_train` path
  (PROVENANCE.md, T25), but float32 results can differ across CPUs, and no retrain of these four runs was made to
  confirm it. Scoring them on the laptop is exact (same stored inputs, same checkpoint, 2 threads).
- **`config.json` holds desktop paths** (`dataset_root`, manifests, `python`). `d_score.val_files` falls back to this
  repository's `data/<tail after "data">` when the configured root does not exist (5-line change, `pipeline/d_score.py`).
  For the four runs the validation lists resolve to `data/T25_pool5000/samples` (300 and 752 structures, equal to
  `data/splits_v2/draw3` and `draw4`).
- **`d_train --launch` would refuse these folders on the laptop:** `check_resume` compares the stored `dataset_root`
  (pool) with the job's and they differ in the machine path. Do not resume or relaunch them here.
- The run folders were left on the desktop (gitignored).

## The desktop git link

Copied from the how-to written on 2026-12-01. Nothing touches GitHub.

```
Desktop bare repo: C:/Tung_GNN_Runs/git/Linkspan_GNN_OMA_Diff_Exc.git
Desktop working copy: C:\Tung_GNN_Runs\Linkspan_GNN_OMA_Diff_Exc  (.git inside, origin = the bare repo, autocrlf=true, branch main tracks origin/main)

Laptop remote config (in repo .git/config; ~/.ssh/config NOT changed)
  [remote "desktop"]
    url = ssh://<domain>%5C<user>@<desktop-ip>/C:/Tung_GNN_Runs/git/Linkspan_GNN_OMA_Diff_Exc.git
    receivepack = C:/Tung_GNN_Runs/git/grp.cmd
    uploadpack  = C:/Tung_GNN_Runs/git/gup.cmd
Why wrappers: git single-quotes the path, cmd.exe keeps the quotes and git fails. grp.cmd/gup.cmd on the desktop
run `git receive-pack|upload-pack C:/Tung_GNN_Runs/git/...git` and ignore the (quoted) argument git sends.
Use with: export GIT_SSH_COMMAND="ssh -o BatchMode=yes"   (optional, avoids password prompts hanging)

(a) Laptop: send a commit
  git commit ...
  git push desktop main          # or any branch: git push desktop <branch>
  git ls-remote desktop          # check

(b) Desktop: take the commit (ONLY when no runs are training: checkout rewrites files)
  cd C:\Tung_GNN_Runs\Linkspan_GNN_OMA_Diff_Exc
  git fetch origin
  git checkout <commit>          # detached, or:  git merge --ff-only origin/main
If results/RUN_LEDGER.jsonl (or other tracked files) are dirty, first do (c).

(c) After a trip: clean the files the runs dirtied
  git status --porcelain         # expect e.g. ' M results/RUN_LEDGER.jsonl'
  # copy the new lines/files back to the laptop first (e.g. scp the ledger lines, runs/ folders)
  git checkout -- results/RUN_LEDGER.jsonl results/T25_downstream/train/train_launch.json   # list only paths you saved
(git stash / clean are not needed; data/ runs/ logs/ are gitignored.)

(d) Is the desktop on commit X and clean?
  git rev-parse --short HEAD              # == X
  git status --porcelain                  # empty = tracked files identical to X (ignored dirs not listed)
  git diff --stat                         # what differs, if anything
  git status --porcelain --ignored --short -- data runs logs   # should show '!!' only
From the laptop in one shot (Git Bash):
  ssh -o BatchMode=yes "<domain>\<user>@<desktop-ip>" "cd /d C:\Tung_GNN_Runs\Linkspan_GNN_OMA_Diff_Exc && git rev-parse --short HEAD && git status --porcelain"

Notes
- Remote shell is cmd.exe; for PowerShell use `powershell -NoProfile -EncodedCommand <UTF-16LE base64>`.
- Desktop git is 2.27 (no `git switch`/`restore` needed; use checkout).
- Desktop RUN_LEDGER.jsonl: launch/smoke lines are appended there; merge them into the laptop's ledger by hand.
```
