# T22 batch 1 — one excitation record or four per training structure? (2026-11-25)

> T22 (excitation study), batch 1. Not part of `PAPER_RESULTS.md`. N = 600, 400 epochs, three seeds:
> a screen under the own-record protocol, not a final protocol.

Scripts, run through `tools/run_stage.py`: `pipeline/y_train.py` (`--gates`, `--launch`) and `pipeline/y_eval.py` (`--gate`, then the full run).
Runs: `runs/ec/ec_t22_K{1,4}_{cohorient,orient}_signinv_N600_s{seed}` (10 new) plus T16's two seed-123 networks.

## Question

T16 and T17 train each structure on **four** own excitation records, one drawn per epoch (T13's augmentation).
Does that matter? Train the same networks on **one** record per structure (K = 1) and compare, over three seeds.

## Design

T16's `cohorient_signinv` and `orient_signinv` arms exactly; only the number of records and the training seed change.

| | |
|---|---|
| Network, loss | EdgeGAT; sign-invariant shape loss + 0.25 × frequency MSE |
| Data | N = 600: 508 training structures (`N600_train`), 92 validation (`N600_val`) |
| Training | 400 epochs, paper hyperparameters, best-validation checkpoint on the total loss, 2 torch threads per process |
| Edge inputs | `cpsd_full_orient` (800-d coherency + 2-d orientation) and `geom_orient` (2-d orientation) |
| K = 1 | the single record r0 (`data/T11/trainval_varexc`, base 20261125, 60 s); validation on r0 |
| K = 4 | T16's pools: r0 + T13 rec1, rec2, rec3, one drawn per structure per epoch (`records.EPOCH_SEED`, the same draw for every seed, as in T17); validation on r0 |
| Seeds | 123, 124, 125 (torch / numpy; split and data fixed) |

K = 4 with seed 123 **is** T16's `ec_t16_cohorient_signinv` / `ec_t16_orient_signinv` (not retrained).
Ten runs were trained here, all at once (K1 × 2 × 3 seeds; K4 × 2 × seeds 124, 125). 12 networks are scored.

**Test sets.**
- `paper_varexc` (primary): the 500 paper test structures, each under its own record (T11).
- `fresh_test`: 500 new structures under one new shared record (T5).
- `paper_varexc_T120`: the same 500 structures and seeds, 120 s records (T13).

**Real bridges.** Zero-shot on the nine, Phase P inputs, as T16 / T17: MAC vs SSI and vs the FE target, frequency MAE vs SSI. Torch's default thread count.

**Statistics.** Seed mean ± SD (n = 3, ddof 1) with min–max. Paired contrasts on `paper_varexc`: each structure's metric is averaged over the 3 seeds first, then the difference is bootstrapped (95 %, 2000 resamples) over the 500 structures, as in T17. The real-bridge contrasts are seed means per bridge.

## Gates

All pass (`train_gates.json`, `eval_gate_c.json`, `eval_gates.json`).

| gate | check | result |
|---|---|---|
| a | K = 4, seed 123, 2 epochs through `y_train` vs T16's `training_history.csv` (first 2 epochs), both edge inputs | 0 differing values |
| b | K = 1, 2 epochs through `y_train` vs the plain trainer (no record pools) on the same pool: history, best and last weights, both edge inputs | 0 differing values, 49/49 tensors identical |
| c | T16's two seed-123 networks re-scored by `y_eval`: eval_summary rows, 3000 per-sample rows (T16's three sets), 72 real-bridge rows (torch default threads) | max abs difference 0.0 |

The full evaluation re-checked the two sets it shares with T16 and the real rows: again 0.0.

## Results

### Training

| run | best epoch | wall time (min) |
|---|---|---|
| K1 coh+orient, s123 / s124 / s125 | 203 / 186 / 195 | 29.2 / 29.2 / 29.3 |
| K1 orientation, s123 / s124 / s125 | 93 / 185 / 118 | 30.8 / 31.1 / 31.1 |
| K4 coh+orient, s123 (T16) / s124 / s125 | 122 / 278 / 139 | (T16: 15.8) / 31.1 / 31.1 |
| K4 orientation, s123 (T16) / s124 / s125 | 326 / 369 / 367 | (T16: 17.4) / 31.4 / 31.4 |

The new runs took about twice as long as T16's: ten processes (20 torch threads) shared 20 logical CPUs, and a scoring job ran beside them for the first minutes. Times are not comparable with T16's.
K = 1 selects its checkpoint earlier than K = 4 in the orientation arm (93–185 against 326–369): with one fixed record the validation loss turns up sooner.

### Synthetic: `paper_varexc` (500 structures, own record each)

Mean ± SD over three seeds; min–max in brackets (`eval_seeds.csv`, per run `eval_summary.csv`).

| arm | mean MAC | B1 | T1 | B2 | T2 | f MAE (Hz) |
|---|---|---|---|---|---|---|
| coh+orient, K = 1 | 0.900 ± 0.003 (0.896–0.902) | 0.947 | 0.916 | 0.856 | 0.880 | 0.337 ± 0.005 |
| coh+orient, K = 4 | **0.909 ± 0.011** (0.901–0.921) | 0.950 | 0.918 | 0.869 | 0.897 | **0.297 ± 0.009** |
| orientation, K = 1 | 0.875 ± 0.003 (0.872–0.878) | 0.944 | 0.900 | 0.816 | 0.839 | 0.435 ± 0.014 |
| orientation, K = 4 | 0.891 ± 0.001 (0.890–0.893) | 0.958 | 0.923 | 0.834 | 0.850 | 0.381 ± 0.005 |

The other two test sets agree (mean MAC, K = 1 / K = 4):

| test set | coh+orient | orientation |
|---|---|---|
| `fresh_test` | 0.896 ± 0.003 / 0.909 ± 0.009 | 0.880 ± 0.003 / 0.892 ± 0.003 |
| `paper_varexc_T120` | 0.908 ± 0.003 / 0.910 ± 0.011 | 0.879 ± 0.002 / 0.894 ± 0.001 |

Individual seeds, `paper_varexc` mean MAC: K1 coh+orient 0.901 / 0.896 / 0.902; K4 coh+orient 0.901 (T16) / 0.921 / 0.904; K1 orientation 0.875 / 0.878 / 0.872; K4 orientation 0.893 (T16) / 0.890 / 0.891.

### Paired contrasts, `paper_varexc` (`eval_contrasts.csv`)

Seed-averaged per structure, bootstrap 95 % over 500 structures. Positive = first minus second is higher.

| contrast | Δ mean MAC | Δ B1 | Δ T1 | Δ B2 | Δ T2 | Δ f MAE (Hz) |
|---|---|---|---|---|---|---|
| **K1 − K4, coh+orient** | **−0.009** [−0.013, −0.005] | −0.003 | −0.002 | −0.013 | −0.017 | +0.040 [+0.030, +0.051] |
| **K1 − K4, orientation** | **−0.016** [−0.022, −0.011] | −0.014 | −0.023 | −0.018 | −0.011 | +0.054 [+0.040, +0.067] |
| coh+orient − orient, K = 1 | +0.025 [+0.017, +0.033] | +0.003 | +0.016 | +0.041 | +0.041 | −0.098 [−0.114, −0.081] |
| coh+orient − orient, K = 4 | +0.017 [+0.011, +0.025] | −0.008 | −0.005 | +0.036 | +0.047 | −0.084 [−0.102, −0.067] |

Per-mode intervals that exclude zero: K1 − K4 coh+orient at B1, B2, T2 (not T1); K1 − K4 orientation at B1, T1, B2 (not T2). On `fresh_test` K1 − K4 is −0.012 [−0.016, −0.009] (coh+orient) and −0.013 [−0.018, −0.007] (orientation); on `paper_varexc_T120` −0.003 [−0.006, 0.000] and −0.015 [−0.020, −0.010].

### Real bridges, zero-shot (`real_seeds.csv`, `real_summary.csv`)

Mean MAC vs SSI over 9 bridges × 4 modes; mean ± SD over seeds, per-mode seed means.

| arm | vs SSI (min–max) | B1 | T1 | B2 | T2 | vs FE | f MAE vs SSI (Hz) |
|---|---|---|---|---|---|---|---|
| coh+orient, K = 1 | 0.555 ± 0.047 (0.501–0.589) | 0.80 | 0.61 | 0.42 | 0.39 | 0.516 ± 0.048 | 1.77 ± 0.19 |
| coh+orient, K = 4 | 0.561 ± 0.004 (0.557–0.565) | 0.81 | 0.61 | 0.40 | 0.43 | 0.515 ± 0.012 | 1.83 ± 0.19 |
| orientation, K = 1 | 0.597 ± 0.010 (0.586–0.606) | 0.82 | 0.70 | 0.42 | 0.45 | 0.567 ± 0.024 | 1.99 ± 0.03 |
| orientation, K = 4 | 0.541 ± 0.019 (0.519–0.556) | 0.78 | 0.64 | 0.32 | 0.43 | 0.504 ± 0.028 | 1.97 ± 0.04 |

K1 − K4 per bridge, seed means (`real_contrasts.csv`, `real_per_bridge.csv`):

| bridge | coh+orient K1 | K4 | Δ | orientation K1 | K4 | Δ |
|---|---|---|---|---|---|---|
| Eidsdal | 0.621 | 0.640 | −0.019 | 0.674 | 0.625 | +0.050 |
| Festoya | 0.551 | 0.521 | +0.030 | 0.517 | 0.586 | −0.069 |
| Hellesylt | 0.514 | 0.507 | +0.007 | 0.612 | 0.458 | +0.154 |
| Hundeidvik | 0.612 | 0.611 | +0.001 | 0.658 | 0.572 | +0.086 |
| Leknes | 0.559 | 0.558 | +0.001 | 0.556 | 0.571 | −0.014 |
| Liabygda | 0.660 | 0.630 | +0.030 | 0.701 | 0.551 | +0.150 |
| Linge | 0.530 | 0.489 | +0.041 | 0.556 | 0.548 | +0.008 |
| Saebo | 0.553 | 0.593 | −0.040 | 0.499 | 0.389 | +0.110 |
| Stranda | 0.396 | 0.498 | −0.102 | 0.602 | 0.565 | +0.037 |
| **mean Δ (K1 − K4)** | | | **−0.006** | | | **+0.057** |
| bridges where K1 is higher | | | 6 of 9 | | | 7 of 9 |

In the coh+orient arm four of the six "improved" bridges move by 0.01 or less; one bridge (Stranda, −0.102) carries the mean.

## Reading

- **Four records help on synthetic data, modestly.** At K = 1 mean MAC on `paper_varexc` is 0.009 lower for coherency + orientation (CI excludes 0) and 0.016 lower for orientation. Frequency MAE is worse by 0.04–0.05 Hz (0.34 vs 0.30 and 0.44 vs 0.38 Hz). The pattern holds on `fresh_test`; at 120 s test records the coh+orient gap shrinks to −0.003 (CI touching 0).
- **The cost of one record is small next to the other levers.** The paper's network, trained on the shared record, scores 0.406 on `paper_varexc` (T11); one own record already gives 0.90. N = 2000 with 1000 epochs reaches 0.948 (T17).
- **Seed spread.** Synthetic SDs are at most 0.011. The K = 4 coherency + orientation arm is the noisiest (0.901–0.921); the gap to K = 1 rests on its two higher seeds (0.921, 0.904) and T16's seed 0.901 equals the K = 1 mean (0.900).
- **Coherency still adds to orientation at both K** (+0.025 at K = 1, +0.017 at K = 4, mostly in B2 and T2, with better frequencies). The gain is a little larger at K = 1, because K = 4 lifts the orientation arm more.
- **Real bridges: no benefit from four records.** The coh+orient means are level (0.555 vs 0.561), and the orientation arm is higher at K = 1 (0.597 ± 0.010 vs 0.541 ± 0.019, K1 above K4 on 7 of 9 bridges). The orientation arm's difference is about 3 SD of the K = 4 spread, but only three seeds each. Synthetic gains do not carry to the field here, consistent with T17's finding that the real-bridge gap lies in the input path and not in what the network learned. Frequency MAE vs SSI is about 1.8–2.0 Hz for every arm.
- **Real-bridge seed spread is large** for coh+orient K = 1 (0.501–0.589), as in T17 (SD 0.068). Differences below about 0.05 should not be read.

## Caveats

- N = 600, 400 epochs, three seeds per arm (K = 4 seed 123 is T16's run). The checkpoint rule (total validation loss) picks early epochs in the orientation arms. The best epoch differs by arm and seed, so some difference may come from the stopping point rather than the data.
- Validation is on r0 for both K (as T16), so at K = 1 the validation record is drawn from the training record's base; the validation structures are disjoint from the training ones.
- Wall times were inflated by running ten processes together.
- Bootstrap CIs resample test structures, not seeds; seed-to-seed variation is reported separately as SD and is not in the CIs.
- Synthetic test records are the same white-noise model as training. K = 4 vs K = 1 says nothing about robustness to other excitation models (later T22 batches).
