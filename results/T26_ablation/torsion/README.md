# T26 - torsion identification across training runs

Written by `pipeline/t26_torsion.py` (do not edit by hand).  Runs: every EdgeGATConv / GraphSAGE run under runs\T25, runs\T26 trained on v2 labels (mock / gate runs skipped).

**179 runs; torsion identified in 104, not identified in 75.**  Runs that do not identify torsion are a result: they are counted, shown and kept in every mean; nothing is excluded or replaced.

## Thresholds (measured on these runs)

* MAC rule: validation T1 and T2 MAC >= 0.8 (fixed).
* No-torsion plateau P = 0.0950 (median over 6 no-edge runs of their median validation shape loss from epoch 100; by model: edgegat 0.0993, graphsage 0.0921).
* Converged level C = 0.0100 (median minimum validation shape loss of the 101 torsion-identified 1000-epoch runs).
* Escape threshold T = 0.0525 ((P + C) / 2); escape epoch = first epoch whose 5-epoch trailing median validation shape loss is below T.

## Definitions

```
  torsion_identified   validation MAC of best_model (the run's own validation set, v2 labels, mean over the
                       structures) >= 0.8 for BOTH T1 and T2.  Fixed rule, not tuned.  The same rule on T24_unseen_in
                       where the run was scored there (column torsion_identified_T24in).  Runs that do not meet it are
                       a result: they are counted and kept in every mean, never excluded.
  validation MAC       from d_score's tables (score/val*/summary.csv, ckpt best_model); a run without such a row is
                       scored here with d_score.score_task (its own validation structures, nothing written into d_score's
                       folders; cached in val_computed.csv).
  plateau P            the no-torsion plateau, measured: median over the no-edge runs (edge mode "zero") of each run's
                       median validation shape loss over epochs >= 100.
  converged level C    median over the torsion-identified 1000-epoch runs of their minimum validation shape loss.
  threshold T          (P + C) / 2, midway between them.
  escape epoch         first epoch e at which the median of the validation shape loss over epochs e-4..e is below T
                       (a 5-epoch trailing median, so that one noisy epoch does not count).  "never" if it never happens.
  direction classes    of a directed edge src -> dst, from its stored angle theta = edge_attr_geom[:, 1] = atan2(dy, dx)
                       of dst - src (x longitudinal, y transverse; checked against coords_xy_mm): L+ (theta ~ 0), L- (180),
                       T+ (90: src on the -y side of dst), T- (270), D (any other angle: diagonals), +-10 degrees.
                       Fine classes (for variance shares): theta rounded to whole degrees.
  GraphSAGE mechanism  w = sigmoid(edge_encoder(edge_x)), the per-edge weight before EdgeWeightNorm, on n_mech validation
                       structures (n_mech/4 per girder count, the first in the run's val list).  w_<class>: mean per
                       class; eta2_dir: share of the variance of w explained by the fine direction class (1 - within /
                       total); lr_asym = |w(T+) - w(T-)| / (w(T+) + w(T-)); lr_sep = |w(T+) - w(T-)| / SD(w).
  EdgeGATConv mechanism  (1) edge embedding h_e = edge_encoder(edge_x) (shared by the three layers): emb_eta2 = share of
                       its total variance (trace) explained by the fine direction class; lr_sep = || mean h_e(T+) -
                       mean h_e(T-) || / sqrt(trace Cov h_e).  (2) per layer l and head k, from dgl EdgeGATConv
                       (get_attention=True, the network's own forward replicated and checked against model() to 1e-5):
                       attention a_ij; attn_eta2 = share of the variance of a explained by the fine direction class;
                       attn_lr = mean over destination nodes with exactly one T+ and one T- in-edge of ln(a_T+ / a_T-)
                       (a consistent left/right preference; its absolute value is the index); ee_lr = mean edge-only
                       attention logit (attn_edge . fc_edge(h_e)) on T+ minus on T-; msg_lr (per layer) = || mean
                       fc_edge(h_e)(T+) - mean (T-) || / sqrt(trace Cov fc_edge(h_e)), the edge term of the message.
                       attn_lr_max = max over layers and heads of |attn_lr|.
  lr_sep (both models) is the common left/right index: the separation of the two transverse directions in the edge
                       encoder's output, in units of that output's total SD.  It is undefined (NaN) for edge mode zero.
  first-layer norms    W1 = first Linear of the edge encoder: mean column L2 norm over the orientation inputs (the last
                       two columns of an *_orient / geom_orient input) and over the coherency inputs; and the mean over
                       edges of ||W1[:, orient] x_orient|| and ||W1[:, coherency] x_coherency|| (what each input group adds
                       to the first pre-activation), their ratio w1_orient_over_coh, and w1_dead_units_share = share of
                       the first layer's ReLU units that are inactive (pre-activation <= 0) on every one of these edges.
  constant edge output if the edge encoder's output has mean squared deviation <= 1e-12 over the edges, no edge
                       information reaches the message passing (edge_out_constant = True): lr_sep, eta2_dir, msg_lr are
                       then 0 (not NaN).  For edge mode zero (no edge input at all) they are NaN.
```

## Files

* `runs.csv` - one row per run: metadata read from the run folder, validation MAC per mode (and source table), `torsion_identified`, the same on T24_unseen_in where scored, curve features, mechanism measures.
* `mech_attention.csv` - EdgeGATConv attention measures per run x layer x head.
* `identified_share.csv` - k / n runs with torsion identified per model x edge input x N x epochs x loss x node input x record pools x training pool, with the seeds / split draws of the runs that did not.
* `escape_epochs.csv` - escape epochs per group, identified and not identified runs separately.
* `asymmetry_assoc.csv` - Spearman correlation of each mechanism index with min(T1, T2) validation MAC, and its mean for identified / not identified runs (per model; all runs and runs with an orientation input).
* `seed_split.csv` - the t26seedsplit design (EdgeGATConv, coherency + orientation, N = 600, 1000 epochs: split draw 0 x seeds 123-127, seed 123 x draws 0-4) plus every other (seed, draw) pair of that configuration; cells not trained yet say `not run`.
* `thresholds.json`, `val_computed.csv` (validation MAC of runs that no d_score table holds, scored here; cache).
* Figures: `results/T26_ablation/figures/fig_torsion_share.*`, `fig_torsion_curves.*`, `fig_torsion_asymmetry.*`.

## Identified share (validation, best_model)

| model | edge input | N | epochs | loss | node | pool | identified k/n | not identified (seed/draw) |
|---|---|---:|---:|---|---|---|---:|---|
| edgegat | cpsd_full | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_full_orient | 100 | 1000 | signinv | psd | T25_pool5000 | 1/8 | s123/d0;s125/d2;s126/d3;s127/d4;s128/d5;s129/d6;s130/d7 |
| edgegat | cpsd_full_orient | 100 | 1000 | signinv_amp | psd | T25_pool5000 | 0/1 | s125/d2 |
| edgegat | cpsd_full_orient | 200 | 1000 | signinv | psd | T25_pool5000 | 1/8 | s124/d1;s125/d2;s126/d3;s127/d4;s128/d5;s129/d6;s130/d7 |
| edgegat | cpsd_full_orient | 200 | 1000 | signinv_amp | psd | T25_pool5000 | 0/2 | s124/d1;s125/d2 |
| edgegat | cpsd_full_orient | 400 | 1000 | signinv | psd | T25_pool5000 | 4/8 | s124/d1;s126/d3;s127/d4;s129/d6 |
| edgegat | cpsd_full_orient | 400 | 1000 | signinv_amp | psd | T25_pool5000 | 0/1 | s124/d1 |
| edgegat | cpsd_full_orient | 600 | 1000 | signinv | psd | T25_pool5000 | 10/16 | s123/d0;s123/d4;s126/d0;s126/d3;s127/d0;s130/d7 |
| edgegat | cpsd_full_orient | 600 | 1000 | signinv_amp | psd | T25_pool5000 | 0/1 | s123/d0 |
| edgegat | cpsd_full_orient | 800 | 1000 | signinv | psd | T25_pool5000 | 7/8 | s128/d5 |
| edgegat | cpsd_full_orient | 1000 | 1000 | signinv | psd | T25_pool5000 | 8/8 | - |
| edgegat | cpsd_full_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| edgegat | cpsd_full_orient | 2000 | 1000 | signinv | psd | T25_mask/pool0 | 3/3 | - |
| edgegat | cpsd_full_orient | 2000 | 1000 | signinv | psd_mask | T25_mask/pool0 | 3/3 | - |
| edgegat | cpsd_full_orient | 2000 | 5000 | signinv | psd | T13/trainval_N2000 | 3/3 | - |
| edgegat | cpsd_full_orient | 5000 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| edgegat | cpsd_mag | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_mag_orient | 600 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_mag_orient | 600 | 1000 | signinv_amp | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_mag_orient | 1000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_mag_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_real | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| edgegat | cpsd_real_orient | 600 | 1000 | signinv | psd | T25_pool5000 | 3/3 | - |
| edgegat | cpsd_real_orient | 1000 | 1000 | signinv | psd | T25_pool5000 | 3/3 | - |
| edgegat | cpsd_real_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 3/3 | - |
| edgegat | geom_orient | 400 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| edgegat | geom_orient | 600 | 1000 | signinv | psd | T25_pool5000 | 3/3 | - |
| edgegat | geom_orient | 1000 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| edgegat | geom_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| edgegat | zero | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| graphsage | cpsd_full | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| graphsage | cpsd_full_orient | 400 | 1000 | signinv | psd | T25_pool5000 | 2/5 | s123/d0;s124/d1;s126/d3 |
| graphsage | cpsd_full_orient | 1000 | 1000 | signinv | psd | T25_pool5000 | 3/5 | s124/d1;s125/d2 |
| graphsage | cpsd_full_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 4/5 | s123/d0 |
| graphsage | cpsd_mag | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| graphsage | cpsd_mag_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 3/3 | - |
| graphsage | cpsd_real | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
| graphsage | cpsd_real_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 2/3 | s124/d1 |
| graphsage | geom_orient | 400 | 1000 | signinv | psd | T25_pool5000 | 3/5 | s123/d0;s124/d1 |
| graphsage | geom_orient | 1000 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| graphsage | geom_orient | 2000 | 1000 | signinv | psd | T25_pool5000 | 5/5 | - |
| graphsage | zero | 2000 | 1000 | signinv | psd | T25_pool5000 | 0/3 | s123/d0;s124/d1;s125/d2 |
