# T21 — GraphSAGE screen: does the layer matter under the new protocol? (2026-11-25)

> One seed (123), N = 600, 400 epochs: a screen, not a result. T16's design with one change, the layer.

Scripts: `w_common.py`, `w_train.py`, `w_eval.py` (all through `tools/run_stage.py`). Runs: `runs/ec/ec_t21_*`.

## Design

- **Data, loss, budget: T16's.** T13's own-record data (508 N600 training structures × four own records, one drawn
  per epoch with `EPOCH_SEED` 20261130, so the draws are T16's; 92 validation structures under record r0), the
  sign-invariant shape loss, 400 epochs, seed 123, batch 16, Adam 1e-3, frequency weight 0.25, best-validation
  checkpoint on the total validation loss, 2 torch threads. No new simulation, no new seed base.
- **Layer: `GraphSAGEEdgeWeighted`** (the paper's ablation architecture). An edge MLP maps each edge vector to
  *one scalar*, which goes through a sigmoid and `EdgeWeightNorm("both")`; the result weights SAGEConv "pool"
  messages. Edges can therefore only re-weight messages. EdgeGATConv uses the edge vector in the attention and
  the message itself.
- **Four arms**, edges as in T16: none (zeros), orientation (2-d), coherency (800-d), coherency + orientation (802-d).
- **Code.** `fr_train` lets the GraphSAGE branch use record pools and the sign-invariant loss (the guard that
  refused them is gone); `GraphSAGE_Modal_GNN` has the 802-d `cpsd_full_orient` mode, built as EdgeGAT builds it;
  `s5_zeroshot.evaluate` takes a checkpoint loader. All additive.

**Gates** (`train_checks.json`, `eval_gates.json`, all pass, before any arm was trained):
- (a) the archive's four GraphSAGE jobs through the edited trainer, 3 epochs, equal the archived paper histories: 0 differing values;
- (b) GraphSAGE plain vs record pools with K = 1 and K = 4 copies of one pool, 2 epochs, for geom_orient + MSE and for cpsd_full_orient + sign-invariant: history and best/last weights bit-identical;
- (c) the 802-d edges equal EdgeGAT's and equal the 800-d coherency followed by the orientation, exactly, on six samples across the four record pools;
- (d) 40 of the 44 carried-over `reproduce.py` steps re-run: all exit 0, nothing DIFFERENT (PROVENANCE.md §5);
- (e) T21's scorer re-scores T16's `ec_t16_orient_signinv` and `ec_t16_cohorient_signinv`: every mean MAC and frequency MAE on the three synthetic sets, and all 36 real-bridge rows each, differ by 0.

## Results

### Synthetic

500 paper test structures, each under a record of its own (`paper_varexc`, primary). `fresh_test` and `paper` agree within 0.02 (`eval_summary.csv`). Best epoch is the checkpoint scored.

| arm | mean MAC | B1 | T1 | B2 | T2 | f MAE (Hz) | best epoch |
|---|---|---|---|---|---|---|---|
| GraphSAGE, no edges | 0.492 | 0.96 | 0.056 | 0.82 | 0.12 | 0.324 | 394 |
| EdgeGAT, no edges (T16) | 0.445 | 0.91 | 0.007 | 0.78 | 0.08 | 0.391 | |
| **GraphSAGE, orientation** | **0.887** | 0.97 | 0.87 | 0.85 | 0.87 | 0.321 | 393 |
| EdgeGAT, orientation (T16) | 0.893 | 0.96 | 0.93 | 0.83 | 0.85 | 0.375 | |
| GraphSAGE, coherency | 0.506 | 0.97 | 0.055 | 0.84 | 0.16 | 0.288 | 386 |
| EdgeGAT, coherency (T16) | 0.678 | 0.95 | 0.45 | 0.85 | 0.47 | 0.297 | |
| GraphSAGE, coherency + orientation | 0.529 | 0.96 | 0.115 | 0.84 | 0.20 | 0.296 | 388 |
| EdgeGAT, coherency + orientation (T16) | 0.901 | 0.95 | 0.91 | 0.86 | 0.89 | 0.294 | |

### Paired contrasts

`paper_varexc`, bootstrap 95 % over the 500 structures (`eval_contrasts.csv`):

| contrast | Δ mean MAC | Δ T1 | Δ T2 |
|---|---|---|---|
| none: GraphSAGE − EdgeGAT | +0.047 [0.041, 0.053] | +0.049 | +0.041 |
| orientation: GraphSAGE − EdgeGAT | −0.006 [−0.013, 0.001] | −0.059 | +0.014 |
| coherency: GraphSAGE − EdgeGAT | −0.172 [−0.183, −0.160] | −0.398 | −0.305 |
| coherency + orientation: GraphSAGE − EdgeGAT | **−0.372** [−0.381, −0.363] | −0.790 | −0.688 |
| GraphSAGE: orientation − no edges | +0.395 [0.384, 0.405] | +0.813 | +0.741 |
| GraphSAGE: coherency − orientation | −0.381 [−0.394, −0.367] | −0.814 | −0.702 |
| GraphSAGE: coherency + orientation − orientation | −0.358 [−0.371, −0.345] | −0.754 | −0.661 |

### Real bridges

Zero-shot, mean MAC vs SSI over the 9 bridges × 4 modes (`real_zeroshot.csv`, `real_summary.csv`; T16 rows are T16's own).

| edges | GraphSAGE vs SSI | B1 | T1 | B2 | T2 | vs FE | EdgeGAT vs SSI (T16) | vs FE |
|---|---|---|---|---|---|---|---|---|
| none | 0.214 | 0.72 | 0.02 | 0.07 | 0.05 | 0.206 | 0.260 | 0.212 |
| orientation | 0.346 | 0.73 | 0.19 | 0.29 | 0.18 | 0.283 | 0.547 | 0.536 |
| coherency | 0.285 | 0.63 | 0.17 | 0.30 | 0.04 | 0.252 | 0.352 | 0.305 |
| coherency + orientation | 0.267 | 0.68 | 0.11 | 0.21 | 0.07 | 0.226 | 0.560 | 0.523 |

## Reading

- **With orientation edges the layer does not matter on synthetic data.** GraphSAGE reaches 0.887, EdgeGAT 0.893; the difference is −0.006 with an interval that includes 0. GraphSAGE's frequencies are better (0.321 vs 0.375 Hz) and its T1 worse (0.87 vs 0.93). Orientation is what gives torsion a left/right frame, and a scalar re-weighting of messages is enough to use it.
- **GraphSAGE cannot use the coherency.** With coherency (alone or beside orientation) T1 stays at 0.06–0.12 and the mean at 0.51–0.53, no better than with no edges at all (0.49). Adding coherency to orientation *costs* 0.36 in GraphSAGE where it adds 0.008 in EdgeGAT. Consistent with the architecture (not tested here): the coherency's phase is the cross-deck sign cue, and a positive, normalised scalar per edge cannot carry a sign, whereas EdgeGAT's attention and messages see the whole edge vector. Training loss of the three GraphSAGE arms without orientation sits at the same plateau (shape 0.09), so this is not a validation-only effect.
- **The no-edge control is better for GraphSAGE** (+0.047) mainly through B1 and B2 and frequencies; T1 is still near 0.
- **Real bridges follow the synthetic ordering and widen it.** GraphSAGE's best arm (orientation) reaches 0.346 vs SSI against EdgeGAT's 0.547–0.560; the coherency arms are at 0.27–0.29. Its no-edge arm (0.214) is below T16's (0.260), and its coherency arms are only 0.05–0.07 above its own no-edge arm. No GraphSAGE arm reaches the T16 orientation or coherency + orientation arms.
- **Screen verdict:** GraphSAGE is not a better layer here. It matches EdgeGAT only when handed the orientation, and that input does not need a graph layer that reads edge vectors. For the main candidate (T17) EdgeGAT stays.

## Caveats

- One seed, N = 600, 400 epochs. The best epochs (386–394 of 400) show the runs were still improving; every number is a screen at an unconverged budget, and the order of the arms at 5000 epochs or N = 2000 is not known.
- GraphSAGE's hyperparameters are the paper's (64-d hidden); they were not tuned for the sign-invariant setting, nor for coherency inputs (for instance, a signed edge weight would change the architecture, not a hyperparameter).
- Differences of a few hundredths between arms with different seeds are not resolved by this design: the intervals are over structures, not over training seeds.
- The T16 EdgeGAT rows in the tables and contrasts are T16's stored per-structure and real-bridge rows, not retrained; gate (e) shows the T21 scorer reproduces them exactly.
- Field inputs carry no PSD scale, as in T16; the amplitude node input is not part of T21.
