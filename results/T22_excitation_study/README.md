# T22 — excitation study: what the training excitation must contain (phase 1 + 2a, 2026-11-25)

> T22 (excitation study). Not part of `PAPER_RESULTS.md`. N = 600, 400 epochs, three seeds per arm: a screen under the own-record protocol, not a final protocol.
> Phase 1 built the data (`data/T22`, `y_common`, `y_fit_noise`, `y_prepare`). Batch 1 (`K1_vs_K4/README.md`) compared one and four records per training structure. **Phase 2a (this file)** trains the remaining arms and scores every network on every test set.
> **Phase 2b (FDD comparison and modal-excitation analysis): not run yet — placeholder, see the end.**

Scripts, run through `tools/run_stage.py`: `pipeline/y_train.py` (`--gates2`, `--launch2`) and `pipeline/y_eval.py` (default run). Runs: `runs/ec/ec_t22_{T120,noise,mixed}_{cohorient,orient}_signinv_N600_s{123,124,125}` (18 new), the 12 networks of batch 1 re-scored.

## Questions and where they are answered

| aspect | question | section |
|---|---|---|
| EC-36 | does a longer training record, or measurement noise in the training records, help? what happens at other test lengths and noise levels? | training-side contrasts (T120, noise); robustness (length, noise) |
| EC-05 | what if the real excitation is coloured, narrowband or spatially correlated? which modes lose out? | robustness (colour, correlation, per mode); the mixed arm |
| number of records | one or four records per training structure | batch 1 (`K1_vs_K4/README.md`); K4 re-scored here |

## Design

| | |
|---|---|
| Network, loss | EdgeGATConv; sign-invariant shape loss + 0.25 × frequency MSE |
| Data | N = 600: 508 training structures, 92 validation (`N600_train`, `N600_val`) |
| Training | 400 epochs, paper hyperparameters, best-validation checkpoint on the total loss, 2 torch threads per process, seeds 123 / 124 / 125 |
| Edge inputs | `cpsd_full_orient` (800-d coherency + 2-d orientation) and `geom_orient` (2-d orientation) |
| Excitation | support excitation only (independent base acceleration at every support DOF) |

Training arms (every arm trains on **one** record per structure except K4; each validates on its own pool's 92 validation structures):

| arm | pool | what is different from K1 |
|---|---|---|
| K1 | `data/T11/trainval_varexc` (r0) | the reference: white noise, 60 s, base 20261125 |
| K4 | r0 + T13 rec1–3 | four records per structure, one drawn per epoch (batch 1; seed 123 is T16's network) |
| T120 | `data/T13/trainval_T120` | the same white records, 120 s |
| noise | `data/T22/noise_trainval` | r0 plus measurement noise at every graph node, ALPHA_s = 0.2 (sigma = 0.2 × the in-band RMS of the deck response; matches the field's background coherency, `noise_fit.json`) |
| mixed | `data/T22/mixed_trainval` | r0 with a random colour (PSD ∝ f^-α, α ~ U[0, 2]), spatial correlation (ρ ~ U[0, 0.9]) and, with probability 0.5, a narrowband part (centre U[2, 15] Hz, mixing weight 0.5) per record |

Test sets (13), each the 500 paper test structures under their own records, white 60 s unless stated:

| factor | sets |
|---|---|
| reference | `paper_varexc` (T11), plus `fresh_test` (T5: 500 new structures, one shared record) |
| length | `test_T30` (30 s), `paper_varexc_T120` (120 s) |
| noise | `test_noise_a020`, `a050`, `a100` (absolute ALPHA 0.2 / 0.5 / 1.0 = field-like, 2.5×, 5×) |
| colour | `test_col1`, `test_col2` (α = 1, 2), `test_nb` (narrowband part, weight 0.5) |
| correlation | `test_rho05`, `rho09`, `rho10` (ρ = 0.5, 0.9, 1.0: at 1.0 every support moves identically per direction) |

**Statistics.** Seed mean ± SD (n = 3, ddof 1) with min–max (`eval_cross.csv`). Contrasts (`contrasts_train.csv`, `contrasts_robust.csv`): each structure's metric is averaged over the three seeds of an arm first, then the difference is bootstrapped (95 %, 2000 resamples) over the 500 structures, as in T17. Intervals do not include seed variation (SD is reported separately); with n = 3 seeds, large differences matter, differences of about 0.01 do not carry much weight. Real bridges: zero-shot on the nine, Phase P inputs, torch's default thread count, as T16 / T17.

## Gates

All pass (`train_gates.json`, `eval_gates.json`; phase-1 gates in `prepare_check.json`, `prepare_summary.json`, `noise_fit.json`).

| gate | check | result |
|---|---|---|
| phase 1 | every T22 sample's graph and labels equal the paper population's; node and edge inputs finite; counts 600 + 600 + 10 × 500 (`y_prepare --check`, `--run`) | pass (`prepare_check.json`, `prepare_summary.json`: `graph_equal_all`, `labels_graphs_identical_all`, `finite_all`) |
| 2a (a) | per new pool (T120, noise, mixed) and edge input: 2 epochs through `y_train` equal the plain trainer on that pool (history, best and last weights) | 0 differing values, 49/49 tensors identical, 6 of 6 |
| 2a (b) | each new pool loads 508 training and 92 validation structures; node dim 400; edge dim 802 / 2; finite | 6 of 6 |
| 2a (c) | the 12 batch-1 networks re-scored by the extended `y_eval` against the committed `K1_vs_K4` tables: 18 000 per-sample rows, 36 summary rows, 432 real-bridge rows (full precision, in memory) | max abs difference 0.0 |
| 2a (c') | T16's two seed-123 networks against T16's tables (2000 per-sample, 4 summary, 72 real rows) | max abs difference 0.0 |

`K1_vs_K4/` was not rewritten.

## Training

18 runs, two waves of 9 at once (coherency + orientation first, then orientation), 25–27 min per wave on 20 logical CPUs. Best epoch by arm and seed (`training_summary.csv`): T120 coh+orient 106 / 173 / 145, orient 93 / 106 / 240; noise coh+orient 120 / 373 / 275, orient 119 / 185 / 112; mixed coh+orient 285 / 55 / 138, orient 53 / 91 / 127. The best validation loss is not comparable across arms (different validation pools).

## Results: the cross table

Mean MAC over the 500 structures and four modes, mean ± SD over three seeds (`eval_cross.csv`; all 13 sets, per mode and frequency MAE are in the file). Bold: the arm's own training condition.

**Coherency + orientation**

| test set | K1 | K4 | T120 | noise | mixed |
|---|---|---|---|---|---|
| `paper_varexc` | 0.900 ± 0.003 | 0.909 ± 0.011 | 0.892 ± 0.003 | 0.359 ± 0.014 | 0.758 ± 0.168 |
| `paper_varexc_T120` | 0.908 ± 0.003 | 0.910 ± 0.011 | **0.900 ± 0.003** | 0.360 ± 0.014 | 0.765 ± 0.169 |
| `test_noise_a020` | 0.835 ± 0.019 | 0.834 ± 0.040 | 0.832 ± 0.004 | **0.863 ± 0.071** | 0.688 ± 0.167 |
| `test_col1` | 0.873 ± 0.011 | 0.880 ± 0.010 | 0.856 ± 0.007 | 0.363 ± 0.023 | **0.779 ± 0.170** |
| `test_col2` | 0.789 ± 0.026 | 0.794 ± 0.009 | 0.759 ± 0.013 | 0.361 ± 0.028 | **0.772 ± 0.171** |
| `test_nb` | 0.762 ± 0.005 | 0.767 ± 0.013 | 0.754 ± 0.003 | 0.357 ± 0.007 | **0.709 ± 0.167** |
| `test_rho05` | 0.853 ± 0.010 | 0.864 ± 0.009 | 0.847 ± 0.013 | 0.340 ± 0.025 | **0.778 ± 0.171** |
| `test_rho09` | 0.723 ± 0.029 | 0.727 ± 0.020 | 0.720 ± 0.050 | 0.334 ± 0.021 | **0.749 ± 0.176** |
| `test_rho10` | 0.649 ± 0.032 | 0.642 ± 0.020 | 0.647 ± 0.065 | 0.325 ± 0.019 | 0.697 ± 0.184 |

**Orientation**

| test set | K1 | K4 | T120 | noise | mixed |
|---|---|---|---|---|---|
| `paper_varexc` | 0.875 ± 0.003 | 0.891 ± 0.001 | 0.875 ± 0.008 | 0.874 ± 0.002 | 0.814 ± 0.001 |
| `paper_varexc_T120` | 0.879 ± 0.002 | 0.894 ± 0.001 | **0.877 ± 0.007** | 0.880 ± 0.002 | 0.819 ± 0.002 |
| `test_noise_a020` | 0.875 ± 0.003 | 0.891 ± 0.001 | 0.875 ± 0.008 | **0.874 ± 0.002** | 0.813 ± 0.001 |
| `test_col1` | 0.829 ± 0.026 | 0.867 ± 0.011 | 0.813 ± 0.042 | 0.822 ± 0.020 | **0.849 ± 0.005** |
| `test_col2` | 0.742 ± 0.032 | 0.761 ± 0.020 | 0.702 ± 0.039 | 0.728 ± 0.017 | **0.847 ± 0.006** |
| `test_nb` | 0.705 ± 0.015 | 0.714 ± 0.013 | 0.705 ± 0.010 | 0.708 ± 0.008 | **0.747 ± 0.003** |
| `test_rho05` | 0.849 ± 0.006 | 0.868 ± 0.007 | 0.847 ± 0.012 | 0.848 ± 0.005 | **0.845 ± 0.004** |
| `test_rho09` | 0.774 ± 0.010 | 0.797 ± 0.015 | 0.777 ± 0.016 | 0.773 ± 0.015 | **0.849 ± 0.004** |
| `test_rho10` | 0.748 ± 0.008 | 0.766 ± 0.016 | 0.755 ± 0.013 | 0.748 ± 0.014 | 0.837 ± 0.003 |

Per mode on `paper_varexc` (seed means, B1 / T1 / B2 / T2), coherency + orientation: K1 0.947 / 0.916 / 0.856 / 0.880; T120 0.943 / 0.910 / 0.848 / 0.867; noise 0.491 / 0.265 / 0.402 / 0.277; mixed 0.897 / 0.667 / 0.772 / 0.696. Orientation: K1 0.944 / 0.900 / 0.816 / 0.839; noise 0.946 / 0.902 / 0.813 / 0.836; mixed 0.891 / 0.831 / 0.748 / 0.784.

### Training-side contrasts: arm − K1, same edge input (`contrasts_train.csv`)

Positive Δ MAC = the arm is better; Δ f MAE negative = the arm is better. Bootstrap 95 % in brackets; `*` = a per-mode interval that excludes zero. All 13 sets are in the file; the `kind` column marks `primary` and `matched`.

| arm − K1 | test set | Δ MAC | B1 / T1 / B2 / T2 | Δ f MAE (Hz) |
|---|---|---|---|---|
| **coh+orient** | | | | |
| K4 | `paper_varexc` | **+0.009** [+0.005, +0.013] | +0.003* / +0.002 / +0.013* / +0.017* | −0.040 [−0.051, −0.030] |
| T120 | `paper_varexc` | −0.008 [−0.012, −0.003] | −0.004* / −0.006* / −0.008* / −0.013* | +0.012 [−0.002, +0.024] |
| T120 | `paper_varexc_T120` (matched) | −0.007 [−0.012, −0.003] | −0.004* / −0.005* / −0.006 / −0.014* | +0.008 [−0.003, +0.019] |
| noise | `paper_varexc` | **−0.541** [−0.553, −0.528] | −0.456* / −0.651* / −0.455* / −0.602* | +0.396 [+0.376, +0.416] |
| noise | `test_noise_a020` (matched) | **+0.029** [+0.020, +0.038] | +0.039* / +0.061* / +0.065* / −0.051* | −0.081 [−0.095, −0.067] |
| mixed | `paper_varexc` | **−0.142** [−0.148, −0.136] | −0.050* / −0.249* / −0.084* / −0.184* | +0.094 [+0.078, +0.110] |
| mixed | `test_col1` (matched) | −0.094 [−0.100, −0.088] | −0.012* / −0.192* / −0.013* / −0.158* | +0.024 [+0.010, +0.039] |
| mixed | `test_col2` (matched) | −0.017 [−0.026, −0.009] | +0.048* / −0.096* / +0.095* / −0.115* | −0.080 [−0.099, −0.061] |
| mixed | `test_nb` (matched) | −0.053 [−0.062, −0.044] | +0.003 / −0.146* / +0.036* / −0.105* | −0.132 [−0.158, −0.106] |
| mixed | `test_rho05` (matched) | −0.075 [−0.083, −0.067] | +0.004 / −0.186* / +0.018* / −0.135* | −0.055 [−0.075, −0.036] |
| mixed | `test_rho09` (matched) | +0.025 [+0.012, +0.037] | +0.074* / −0.059* / +0.184* / −0.099* | −0.241 [−0.268, −0.214] |
| **orientation** | | | | |
| K4 | `paper_varexc` | +0.016 [+0.011, +0.022] | +0.014* / +0.023* / +0.018* / +0.011 | −0.054 [−0.067, −0.040] |
| T120 | `paper_varexc` | +0.001 [−0.004, +0.006] | −0.001 / −0.005* / +0.002 / +0.007 | −0.008 [−0.023, +0.007] |
| T120 | `paper_varexc_T120` (matched) | −0.001 [−0.006, +0.003] | +0.001 / −0.003 / 0.000 / −0.002 | 0.000 [−0.014, +0.013] |
| noise | `paper_varexc` | −0.001 [−0.003, +0.001] | +0.002* / +0.001 / −0.003 / −0.003 | −0.001 [−0.008, +0.005] |
| noise | `test_noise_a020` (matched) | −0.001 [−0.003, +0.001] | +0.002* / +0.002 / −0.003 / −0.003 | −0.001 [−0.008, +0.005] |
| mixed | `paper_varexc` | **−0.061** [−0.068, −0.054] | −0.053* / −0.069* / −0.068* / −0.055* | +0.174 [+0.149, +0.199] |
| mixed | `test_col1` (matched) | +0.021 [+0.014, +0.027] | +0.037* / +0.050* / +0.004 / −0.008 | +0.034 [+0.011, +0.057] |
| mixed | `test_col2` (matched) | **+0.105** [+0.097, +0.114] | +0.120* / +0.169* / +0.101* / +0.031* | −0.120 [−0.142, −0.097] |
| mixed | `test_nb` (matched) | +0.042 [+0.031, +0.053] | +0.052* / +0.056* / +0.036* / +0.026* | −0.179 [−0.220, −0.139] |
| mixed | `test_rho05` (matched) | −0.004 [−0.012, +0.003] | +0.003 / +0.007 / −0.002 / −0.025* | +0.017 [−0.004, +0.038] |
| mixed | `test_rho09` (matched) | **+0.075** [+0.063, +0.087] | +0.078* / +0.110* / +0.092* / +0.019* | −0.169 [−0.195, −0.142] |

### Robustness: condition − `paper_varexc`, per arm (`contrasts_robust.csv`)

Mean-MAC change when the test excitation departs from the reference, same networks, same 500 structures; bootstrap 95 % over structures (intervals about ±0.005 to ±0.016; see the file). Per-mode values are in the file.

Coherency + orientation, K1 (T17-style reference arm); K4, T120 and mixed in the cross table:

| factor | condition | K1 coh+orient | K1 orientation |
|---|---|---|---|
| length | 30 s | −0.015 | −0.006 |
| length | 120 s | +0.008 | +0.004 |
| noise | ALPHA 0.2 | −0.065 | 0.000 |
| noise | ALPHA 0.5 | −0.116 | −0.002 |
| noise | ALPHA 1.0 | −0.196 | −0.025 |
| colour | α = 1 | −0.027 | −0.046 |
| colour | α = 2 | −0.111 | −0.133 |
| colour | narrowband | −0.138 | −0.170 |
| correlation | ρ = 0.5 | −0.046 | −0.026 |
| correlation | ρ = 0.9 | −0.176 | −0.101 |
| correlation | ρ = 1.0 | −0.251 | −0.126 |

Which modes lose (K1 and K4, change in per-mode MAC at the harshest condition of each factor):

| network | ρ = 1.0 (B1 / T1 / B2 / T2) | α = 2 | narrowband | ALPHA 1.0 |
|---|---|---|---|---|
| K1 coh+orient | −0.164 / −0.304 / **−0.351** / −0.185 | −0.076 / −0.146 / −0.166 / −0.056 | −0.081 / −0.166 / −0.189 / −0.117 | −0.188 / **−0.316** / −0.152 / −0.128 |
| K4 coh+orient | −0.155 / −0.302 / **−0.396** / −0.214 | −0.064 / −0.143 / −0.175 / −0.075 | −0.079 / −0.159 / −0.200 / −0.129 | −0.152 / **−0.292** / −0.178 / −0.146 |
| K1 orientation | −0.119 / −0.180 / −0.146 / −0.061 | −0.122 / −0.186 / −0.151 / −0.074 | −0.162 / −0.224 / −0.177 / −0.115 | −0.029 / −0.031 / −0.024 / −0.016 |

The same pattern holds for the T120 networks. Rows for the noise and mixed arms are in the file; the noise arm's reference is itself out of distribution (see below), so its differences to `paper_varexc` mostly measure that.

## Real bridges, zero-shot (`real_seeds.csv`, `real_contrasts.csv`, `real_per_bridge.csv`)

Mean MAC over 9 bridges × 4 modes; mean ± SD over three seeds (min–max); per-mode seed means; frequency MAE vs SSI (Hz).

| arm | vs SSI | B1 / T1 / B2 / T2 | vs FE target | f MAE vs SSI |
|---|---|---|---|---|
| coh+orient K1 | 0.555 ± 0.047 (0.501–0.589) | 0.80 / 0.61 / 0.42 / 0.39 | 0.516 ± 0.048 | 1.77 ± 0.19 |
| coh+orient K4 | 0.561 ± 0.004 | 0.81 / 0.61 / 0.39 / 0.43 | 0.515 ± 0.012 | 1.83 ± 0.19 |
| coh+orient T120 | 0.545 ± 0.002 | 0.80 / 0.58 / 0.39 / 0.41 | 0.497 ± 0.019 | 1.83 ± 0.19 |
| coh+orient noise | **0.281 ± 0.021** (0.264–0.304) | 0.64 / 0.31 / 0.04 / 0.13 | 0.281 ± 0.033 | 2.00 ± 0.31 |
| coh+orient mixed | 0.447 ± 0.126 (0.317–0.569) | 0.71 / 0.45 / 0.38 / 0.25 | 0.477 ± 0.148 | 1.84 ± 0.08 |
| orientation K1 | 0.597 ± 0.010 | 0.82 / 0.70 / 0.42 / 0.45 | 0.567 ± 0.024 | 1.99 ± 0.03 |
| orientation K4 | 0.541 ± 0.019 | 0.78 / 0.64 / 0.32 / 0.43 | 0.504 ± 0.028 | 1.97 ± 0.04 |
| orientation T120 | 0.582 ± 0.056 (0.528–0.639) | 0.81 / 0.68 / 0.42 / 0.42 | 0.539 ± 0.066 | 2.11 ± 0.06 |
| orientation noise | 0.594 ± 0.017 | 0.83 / 0.69 / 0.41 / 0.44 | 0.571 ± 0.032 | 1.88 ± 0.11 |
| orientation mixed | 0.615 ± 0.027 (0.587–0.641) | 0.77 / 0.71 / 0.52 / 0.46 | 0.642 ± 0.023 | 1.92 ± 0.04 |

Arm − K1 (same edge input), mean of the per-bridge seed means; bridges where the arm is higher (vs SSI):

| arm | coh+orient | orientation |
|---|---|---|
| K4 | +0.006 (3 of 9) | −0.057 (2 of 9) |
| T120 | −0.010 (4 of 9) | −0.016 (5 of 9) |
| noise | **−0.275** (0 of 9) | −0.003 (3 of 9) |
| mixed | −0.108 (3 of 9) | +0.017 (5 of 9) |

Vs the FE target, orientation mixed is +0.075 over K1 (7 of 9 bridges); every other difference vs FE is within ±0.06 except the coherency noise arm (−0.236). The SD over bridges of every difference is 0.02–0.19, larger than most of the means, and the seed SDs are 0.01–0.13; per-bridge values are in `real_contrasts.csv`. The mixed arm's Saebo value is low in both edge inputs (0.143 and 0.163, against 0.50–0.55 for K1).

## Reading

- **Record length (EC-36).** Training on 120 s records does not help: coherency + orientation is 0.008 below K1 on `paper_varexc` and 0.007 below on its own matched condition (`paper_varexc_T120`), both with intervals excluding zero; orientation is level (+0.001, −0.001). On the real bridges T120 is level with K1 (−0.010, −0.016, inside the spread). Every network gains 0.002–0.008 on 120 s test records and loses 0.004–0.023 on 30 s ones (largest for the T120 coherency network, −0.023), whatever it was trained on. Within this design, length is not a lever for the network; it is a property of the test record.
- **Measurement noise (EC-36).** For the orientation input the noise changes almost nothing: the orientation noise arm equals K1 on the white and noise sets (0.874 vs 0.875 on `paper_varexc`; within the seed spread on colour and correlation), and the orientation K1 network is itself insensitive to noise up to ALPHA 0.5 (≤ 0.002) and loses 0.025 at ALPHA 1.0. Coherency is the part that noise corrupts: K1 coh+orient loses 0.065 / 0.116 / 0.196 at ALPHA 0.2 / 0.5 / 1.0 (T1 most, −0.32 at the highest level). Training on noise at ALPHA_s recovers +0.029 [+0.020, +0.038] at ALPHA 0.2 (two seeds at 0.904, one at 0.782), and the noise arm also scores 0.814 / 0.745 at ALPHA 0.5 / 1.0, above K1 at the highest level (0.704). **The cost is large**: the coherency noise arm scores 0.359 on noise-free `paper_varexc` (−0.541) and 0.281 on the real bridges (0 of 9 bridges above K1, vs SSI), although ALPHA_s was fitted to the field's background coherency. A network trained only on noisy coherency does not transfer to clean coherency, and in this run it does not transfer to the field either; what in the field coherency it misses is not examined here. A mixture of clean and noisy records was not trained.
- **Colour, narrowband and correlation (EC-05).** Departures from white, independent support noise hurt every K1 / K4 / T120 network, and more as the departure grows: α = 2 −0.11 to −0.17, narrowband −0.14 to −0.17, ρ = 0.9 −0.10 to −0.18, ρ = 1.0 −0.13 to −0.27 (coh+orient is hurt more than orientation by correlation, orientation more than coh+orient by colour; the narrowband mix is the worst of the three colour options for both). Per mode, coherency networks lose most in **B2 and T1** under ρ = 1.0 (K1: B2 −0.35, T1 −0.30; B1 −0.16, T2 −0.19; K4: B2 −0.40, T1 −0.30), and T1 first under noise (−0.32 at ALPHA 1.0). So torsion does suffer under ρ → 1 (T1 −0.30), but the second bending mode B2 loses more (−0.35 to −0.40), T2 loses about as much as B1 (−0.19 to −0.21 vs −0.16), so "torsion first" holds for T1 only. The orientation network loses less under ρ → 1 and T1 again most (−0.18).
- **The mixed arm** is the only arm that is trained on these departures. In the orientation input it pays 0.061 on `paper_varexc` (0.814 vs 0.875, all four modes down by 0.05–0.07) and gains on the departures it was trained for: +0.105 at α = 2, +0.075 at ρ = 0.9, +0.042 narrowband, +0.021 at α = 1; at ρ = 0.5 it is level (−0.004). Seeds agree to ±0.006. Its orientation network is also the highest at ρ = 1.0 (0.837 vs 0.748), outside the training range (ρ ≤ 0.9). With coherency the mixed arm is unstable: 0.758 ± 0.168 on `paper_varexc` (seeds 0.861, 0.564, 0.849; the 0.564 seed has best epoch 55 and loses T1 and T2, 0.26 and 0.40), and its two good seeds are 0.04–0.05 below K1 on the clean set (T1 0.88 and 0.86 vs 0.92). On its matched conditions coh+orient mixed is below K1 on five of six (−0.017 at α = 2 to −0.094 at α = 1, mostly T1 and T2; B2 gains at α = 2 and ρ = 0.9) and above it only at ρ = 0.9 (+0.025), and these means include the collapsed seed. Three seeds do not support a statement of where the mixture helps coherency.
- **Number of records.** See `K1_vs_K4/README.md`; K4 in this table is the same network set. K4 − K1 is +0.009 (coh+orient) and +0.016 (orientation) on `paper_varexc`, frequency MAE −0.04 and −0.05 Hz; For orientation K4 is above K1 on every colour and correlation test set (by 0.008 to 0.038); for coh+orient it is level with K1 within the seed spread (−0.007 to +0.011). K4 is not a lever on the real bridges (+0.006 and −0.057 vs K1).
- **Real bridges: no synthetic variation gives a consistent gain over K1.** Only the orientation mixed arm moves the right way (+0.017 vs SSI, +0.075 vs FE), within the seed and bridge spread. The synthetic differences up to 0.1 (mixed orientation on `test_col2`) do not appear as a field difference.
- **Orientation input vs coherency (K1).** On clean white tests coherency adds to orientation (+0.025). The advantage shrinks or reverses under the departures: coh+orient stays ahead at α = 1, 2 and narrowband (+0.044, +0.048, +0.057), is level at ρ = 0.5 (+0.004), and is behind at ρ = 0.9 (−0.051), ρ = 1.0 (−0.10) and at every noise level (−0.040 at ALPHA 0.2, −0.089 at 0.5, −0.146 at 1.0).

## Caveats

- N = 600, 400 epochs, three seeds per arm (K4 seed 123 is T16's run). Bootstrap intervals resample structures, not seeds. Seed SDs of the mean MAC on `paper_varexc` are 0.001–0.014, except the coherency mixed arm (0.168).
- Validation uses each arm's own pool, so best epochs and validation losses differ in meaning across arms. The checkpoint rule (total validation loss) picks early epochs for several runs (orientation T120 93, mixed 53, mixed coh+orient 55).
- The arms differ from K1 in the training excitation only; the mixed arm changes three things at once, and its draws are a single design (alpha ~ U[0, 2], rho ~ U[0, 0.9], narrowband p 0.5). Test sets use one realisation per structure.
- Test noise is added at absolute levels (0.2 / 0.5 / 1.0 × the in-band deck RMS); the noise arm was trained at 0.2 and is evaluated on the same level at ALPHA 0.2, a test seed disjoint from its training seed.
- Supports only. No deck forcing (T20: no benefit).
- Real bridges: nine structures, per-bridge MAC is a small-sample statistic; the mean over bridges is not a significance test.
- The Ng = 2 balcony label swap (568 structures) is still in the labels (manifest §5.5).

## Files

`eval_summary.csv` (run × set: mean MAC, per mode, frequency MAE; 390 rows), `eval_per_sample.csv.gz` (per structure, 7 significant digits), `eval_cross.csv` (arm × edge input × set: mean, SD, min, max), `contrasts_train.csv`, `contrasts_robust.csv`, `real_zeroshot.csv`, `real_summary.csv` (per run), `real_seeds.csv`, `real_per_bridge.csv`, `real_contrasts.csv`, `training_summary.csv`, `train_gates.json`, `train_launch.json`, `eval_gates.json`. Phase 1: `noise_fit*.csv/json`, `prepare_*.json`. Batch 1: `K1_vs_K4/`.

## Phase 2b (placeholder)

- **FDD comparison: phase 2b.** Not run.
- **Modal-excitation analysis: phase 2b.** Not run.
