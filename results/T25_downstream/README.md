# T25 — the paper's downstream analyses on the own-record pipeline (2026-11-26 to 2026-11-28)

Branch `t23-downstream-rerun`. Every table here is written by a stage (`pipeline/d_*.py`, run through
`tools/run_stage.py`); this README only points at them. Labels: T23's relabelled set (`label_set="v2"`, the Ng = 2
balcony B2/T2 fix, `results/T23_relabel_ng2/`). Sealed test sets: T24 (`results/T24_unseen_test/`).

## Protocol (decided before the sealed sets were scored)

| | |
|---|---|
| Records | one own record per training structure, white uncorrelated support excitation, 60 s (T22: no training variation helps) |
| Network | EdgeGATConv, edges `cpsd_full_orient` (802-d), sign-invariant shape loss + 0.25 × frequency MSE, 2 threads |
| Main network | N = 2000 (1700 train / 300 validation, `data/splits_v2` draw 0), 5000 epochs, seeds 123–125 |
| Sweep | N = 100 … 5000, 1000 epochs; seeds 123–125 at every N, plus 126–130 at N ≤ 1000; each seed its own nested split draw (EC-27 option b, `splits/`) |
| Checkpoint | **best total validation loss** (`best_model`), chosen by the user on validation evidence: best-shape gives +0.002–0.013 MAC but 8–10 % worse frequency MAE on every family (`score/val/val_curve.csv`). All three checkpoints are scored. |
| Test sets | `T24_unseen_in` (500, sealed, scored once on 2026-11-28 after every choice was fixed); `T24_unseen_out` (500, one parameter up to 25 % of its range width outside training); `paper_varexc` (the 500 structures used for model selection up to T22: continuity only) |

## Results (sealed `T24_unseen_in` unless stated; mean ± SD over seeds)

**Main network** (`score/T24_unseen_in/seed_table.csv`): mean MAC 0.971 ± 0.001 (B1 0.979, T1 0.961, B2 0.973, T2
0.971), frequency MAE 0.151 Hz. Outside-range set: 0.953, 0.236 Hz. Training 8.2–9.5 h per seed (3 in parallel);
validation shape loss still falling slowly at epoch 5000, frequency term flat (`figures/fig_loss_curves`).

**Sweep** (`score/T24_unseen_in`, `figures/fig_sweep`). Below about 1000 structures the torsion modes often fail
to train (T1 or T2 MAC < 0.8):

| N | 100 | 200 | 400 | 600 | 800 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|---|---|
| runs with T1 or T2 < 0.8 | 8/8 | 7/8 | 4/8 | 3/8 | 1/8 | 0/8 | 0/3 | 0/3 |
| mean MAC, all runs | 0.684 | 0.735 | 0.825 | 0.838 | 0.920 | 0.960 | 0.969 | 0.975 |
| best run by validation | 0.844 | 0.883 | 0.948 | 0.957 | 0.962 | 0.966 | 0.972 | 0.975 |

Frequency MAE falls monotonically (0.41 Hz at N100 to 0.12 Hz at N5000). Validation detects the failed runs
(their own-validation MAC 0.62–0.76).

Equal seed count (added 2026-12-01): seeds 123–127 at every N, seeds 126–127 at N = 2000 and 5000 trained on another
computer (`manifest/E_remote_desktop_2026-12-01.md`). Tables `score/T24_unseen_in_s123_127`, `score/val_s123_127`;
figures `figures/fig_sweep_s123_127`, `figures/fig_sweep_validation_s123_127` (the untagged sweep tables and figures
above are unchanged). `Paper_Results/fig_sweep` is the 5-seed (seeds 123-127) version; the 8-seed `figures/fig_sweep` is the all-seeds record.

**EC-04 edge inputs** (N = 1000, 3 seeds; N = 600 in the same tables): real part + orientation 0.961, orientation
only 0.949, full complex + orientation (= sweep N1000) 0.960, **magnitude + orientation 0.461 (T1, T2 ≈ 0 in
every seed, at N600 and N1000)**. Phase is required; the real part carries it.

**Model and edge inputs** (added 2026-11-30; `score/T24_unseen_in_arch`, `score/val_arch`, `decomp_arch`,
`figures/fig_arch_inputs`, `fig_arch_modeshapes`). N = 2000, 1000 epochs, seeds 123-125 with the sweep's split
draws; EdgeGATConv with coherency + orientation is the sweep's N2000 network. "No edge features" is a constant zero
edge vector. GraphSAGE turns each edge vector into one weight on its messages; EdgeGATConv uses the whole vector in
attention. Mean MAC on T24 in (per seed) / real bridges (a) / (b) / (c) as above:

| model | no edge features | orientation only | coherency + orientation |
|---|---|---|---|
| GraphSAGE | 0.538 (0.530-0.544) / 0.469 / 0.362 / 0.279 | 0.972 (0.971-0.972) / 0.852 / 0.498 / 0.307 | 0.841 (0.584, 0.971, 0.968) / 0.727 / 0.340 / 0.271 |
| EdgeGATConv | 0.470 (0.470-0.471) / 0.422 / 0.337 / 0.305 | 0.961 (0.960-0.962) / 0.871 / 0.683 / 0.547 | 0.969 / 0.896 / 0.719 / 0.533 |

Without edge features, neither model learns torsion (T1, T2 MAC 0.01-0.13). GraphSAGE's coherency seed 123 fails
torsion (T1 0.20, T2 0.21; its validation MAC is 0.593, so validation catches it). On simulated structures,
GraphSAGE with orientation equals EdgeGATConv (0.972 vs 0.969). On the real bridges it does not: with sensors and
propagation it scores 0.498 against 0.683-0.719, and zero-shot against SSI 0.27-0.31 against 0.53-0.55. The
mode-shape grid uses the seed-123 networks, so its GraphSAGE coherency column shows the failed seed.

**Torsion failure diagnostic** (`t25_diag_amp_*`, shape loss `signinv_amp`, λ = 1, τ = 0.9): the amplitude penalty
restores the predicted torsion amplitude (median norm ratio 0.08 → 0.62 in the magnitude arm, 0.65 → 0.84 at
N200) but not the shape (magnitude arm T1/T2 MAC still ≈ 0; its T2 slot becomes B2-like, MAC 0.68 vs B2; small-N
runs 0.64–0.74 vs 0.61–0.74). The failure is in identifying the torsion shape, not a zero point of the loss.

**Sparse measurement** (`sparse/T24_unseen_in`, EC-30): mean MAC by sensors (outer girders, n per line; every girder):

| sensors | 2 | 4 | 8 | 16 | 14 (all) | 42 (all) | every node | none |
|---|---|---|---|---|---|---|---|---|
| main (dense-trained) | 0.432 | 0.835 | 0.885 | 0.909 | 0.906 | 0.936 | 0.971 | 0.505 |
| mask arm (sparse-trained) | 0.807 | 0.916 | 0.952 | 0.958 | 0.955 | 0.962 | 0.934 | 0.580 |
| mask arm + node flag | 0.805 | 0.908 | 0.951 | 0.958 | 0.955 | 0.962 | 0.943 | 0.602 |

**Real bridges** (9, Phase-P field inputs, `decomp/summary_groups.csv`): (a) simulated, every FE node vs FE target
/ (b) sensors + propagation vs FE / (c) measured zero-shot vs SSI: main 0.888 / 0.727 / 0.521; mask 0.845 / 0.841 /
0.504; mask + flag 0.875 / 0.856 / 0.600; sweep N5000 0.922 / 0.778 / 0.582; orientation-only N1000 – / – / 0.593.
Archive paper network (shared record): 0.772 / 0.379 / 0.254.

**Fine-tuning** (`finetune/paired_summary.csv`, nested leave-one-out, sign-invariant loss, from `best_model`;
"full" averaged over the 8 validation-bridge rotations): main 0.521 → 0.653 (+0.13, 8/9 bridges), mask 0.504 →
0.749 (+0.25, 9/9; head-only 0.774), mask + flag 0.600 → 0.759 (+0.16); frequency error vs SSI −0.42 to −0.56 Hz.
Rotating the validation bridge moves the gain by about ±0.02. Archive: 0.254 → 0.248.

**Robustness** (`robust/`, T22 sets, main network): colour α = 1 / 2 / narrowband 0.961 / 0.909 / 0.861; noise
ALPHA 0.2 / 0.5 / 1.0 0.868 / 0.841 / 0.852; support correlation ρ = 0.5 / 0.9 / 1.0 0.947 / 0.793 / 0.665. The
mask arms hold up better under noise (0.89–0.93); mask + flag is the most robust at ρ = 1.0 (0.736).

**EC-18 admission** (`ec18/`): a replay of the generator's 6724 candidates reproduces the population exactly
(gates G1–G4). Acceptance Ng2 67.3 % (balcony 56.1 %), Ng3 86.3 %, Ng4 85.2 %, Ng5 93.3 %. The bottom-beam position
drives rejection (KS retained vs proposal 0.06–0.17); retained parameters become correlated (Spearman L vs bottom
position −0.30 at Ng2, −0.08 to −0.16 at Ng3–5, from ≈ 0). With the v2 template 70 of the 444 rejected Ng2 balcony
decks would pass. Network MAC vs label-matching MAC: Spearman ≈ 0.5 per mode; failure share 2.5 % for labels
matched at 0.85–0.90 vs ≈ 0.5 % above.

## Caveats

- `paper_varexc` chose designs up to T22 and is not an unseen set; quote T24 for claims.
- The sweep's N2000 point (1000 epochs) is a separate network from the main network (5000 epochs).
- Sweep seeds and split draws are confounded by design (EC-27 option b).
- The mask arms train 1000 epochs and are compared with the same-seed sweep N2000 networks; the main network
  (5000 epochs) is the dense reference in the sparse table above.
- Nine bridges: per-bridge numbers are small-sample; bootstrap intervals are over bridges.
- The population was admitted with the original Ng2 balcony template (EC-18); the relabel is label-only.

## Stages

`d_train` (jobs, scheduler, `--collect`), `d_score` (`--split val`, `--test-set`), `d_sparse`, `d_decomp`,
`d_finetune`, `d_robust`, `d_figures`, `d_ec18_admission`, `d_ec18_labelmac`; data preparation `d_splits`,
`d_pool5000`, `d_mask_prepare`. `d_score` and `d_decomp` rewrite their folder: always pass every network
(`ls runs/T25`). Per-node predictions (`*/preds/`) are kept locally (gitignored), regenerable bit for bit.
