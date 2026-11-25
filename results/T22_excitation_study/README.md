# T22 — excitation study: what the training excitation must contain (phase 1 + 2a + 2b, 2026-11-25)

> T22 (excitation study). Not part of `PAPER_RESULTS.md`. N = 600, 400 epochs, three seeds per arm: a screen under the own-record protocol, not a final protocol.
> Phase 1 built the data (`data/T22`, `y_common`, `y_fit_noise`, `y_prepare`). Batch 1 (`K1_vs_K4/README.md`) compared one and four records per training structure. **Phase 2a** trains the remaining arms and scores every network on every test set. **Phase 2b** (no training) runs FDD on the same records, measures how strongly each mode is excited, diagnoses two phase-2a findings and answers the excitation parts of EC-05 and EC-36 (sections "Phase 2b" and "Answers to EC-05 and EC-36").

Scripts, run through `tools/run_stage.py`: `pipeline/y_train.py` (`--gates2`, `--launch2`) and `pipeline/y_eval.py` (default run). Runs: `runs/ec/ec_t22_{T120,noise,mixed}_{cohorient,orient}_signinv_N600_s{123,124,125}` (18 new), the 12 networks of batch 1 re-scored.

## Questions and where they are answered

| aspect | question | section |
|---|---|---|
| EC-36 | does a longer training record, or measurement noise in the training records, help? what happens at other test lengths and noise levels? | training-side contrasts (T120, noise); robustness (length, noise) |
| EC-05 | what if the real excitation is coloured, narrowband or spatially correlated? which modes lose out? | robustness (colour, correlation, per mode); the mixed arm |
| number of records | one or four records per training structure | batch 1 (`K1_vs_K4/README.md`); K4 re-scored here |
| EC-05 | is broadband excitation enough: are all modes excited, and how do classical identification and the network degrade under coloured / correlated / noisy input? | phase 2b: modal excitation, FDD on the same records; "Answers to EC-05 and EC-36" |
| EC-36 (excitation parts) | excitation, record length, noise | "Answers to EC-05 and EC-36"; phase 2a above |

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

## Phase 2b: FDD on the same records (`y_fdd.py`, `y_deck.py`, `y_modal.py`)

**What.** Conventional FDD, as in T5 (EC-25), on the very records the networks are scored on. For each of the 12 FDD sets (`paper_varexc`, `paper_varexc_T120` and the ten `data/T22` test sets) and each of the 500 paper test structures, the acceleration record comes from `y_common` (`V.solve(path)`, `Y.simulate_record(S, Y.record_spec(set, idx))`: the code that wrote the networks' inputs). T5's `c_fdd.py` cannot express these records (one integer seed per set). The identification is T5's "FDD every deck node" layout, unchanged (E19's `evaluate`, `ident.py`, `popbasis.py`): every graph node except the Ng + 2 supports is measured, the population labeller picks and labels the peaks, each shape is the deflection at the picked peak, scored with the Hermitian MAC on the deck nodes. **The settings are T5's, chosen on its 300 validation decks and not tuned here** (read from T5's `fdd_checks.json`): rank labeller prominence theta 0.8; pop-shape theta 0.3, lam 0; population theta 0.3, lam 3. The population labeller is the main FDD row (it uses E18's class shape prior and a frequency prior from the training split; the rank labeller uses neither). The networks are scored on the same deck nodes (`y_deck.py`: y_eval's inference, MAC over the support-free node set; seed means per structure). `fresh_test` is not in this comparison (its structures differ).

**FDD frequency error** is the mean |f picked − f label| over the modes the labeller labelled, wrong picks included (T5's convention; an unlabelled mode is skipped, so this flatters FDD when many modes are unlabelled; the identified rate is the other side). The networks' frequency MAE is over all four modes. **Identified**: the FE mode nearest the picked peak is the target mode.

**Gates** (`fdd_checks.json`, `deck_gates.json`, `modal_gates.json`; all pass):

| gate | check | result |
|---|---|---|
| (a) records | for all 12 × 500 structures the re-simulated node PSDs equal the stored network inputs (`x_psd`), the re-solved graph equals the stored one, the matched frequencies equal the stored ones, every support mask has Ng + 2 nodes; on 10 structures per set the 800-d edge coherency also equals the stored one | `x_psd` max diff 1.9e-7 (worst set `paper_varexc_T120`; T5's gate is 1e-5), frequencies 2.7e-8 Hz, edge coherency 1.2e-7 (float32); graph and masks: all |
| (b) T5's rows | T5's stored FDD rows (`fdd_rows.csv`, split `paper`, layout `all`: given, template, rank, pop-shape, population) reproduced on 40 paper structures (10 per Ng) with the paper's record written as a y_common call (seed 12345, 60 s, no options) | 800 of 800 rows; max MAC difference 2.4e-9, max picked-frequency difference 1.8e-15 Hz, 0 differences in the correct / labelled flags; population mean MAC 0.956981 in both |
| deck MAC | the networks' all-node MAC and frequency MAE recomputed by `y_deck` equal y_eval's `eval_per_sample.csv.gz` rows (108 000 rows: 18 networks, 12 sets × 500 structures) | 5.0e-8 (the file stores 7 digits); frequency 5e-7 relative; every deck MAC finite |
| un-normalisation | stored `x_psd` × `x_psd_row_scale` equals the Welch PSD of the re-simulated record, 2 structures per set | 1.4e-10 relative |

**Runtimes** (`fdd_timing.csv`): `y_fdd` 33.2 min for 6000 structure-records with 16 workers on 20 logical CPUs (per structure inside the pool: FE re-solve 0.13–0.27 s, record 0.6–1.7 s, FDD and labelling 1.6–2.9 s, in total 2.5–4.8 s; T5 timed the FDD step alone at 0.26 s median); gate (b) 0.5 min; `y_deck` 8.8 min (18 networks × 13 sets, 12 workers); `y_modal` 2.5 min. The full 500 structures per set were run (no subset).

### FDD, mean MAC over the 500 structures (`fdd_summary.csv`, `fdd_vs_network.csv`)

FDD with the population labeller (deck nodes), per mode:

| test set | B1 | T1 | B2 | T2 | mean MAC | identified | f err (Hz) |
|---|---|---|---|---|---|---|---|
| `paper_varexc` (white, 60 s) | 0.999 | 0.944 | 0.949 | 0.975 | 0.967 | 0.922 | 0.199 |
| `paper_varexc_T120` (120 s) | 0.999 | 0.939 | 0.954 | 0.952 | 0.961 | 0.911 | 0.237 |
| `test_T30` (30 s) | 0.998 | 0.925 | 0.947 | 0.974 | 0.961 | 0.908 | 0.179 |
| noise ALPHA 0.2 | 0.911 | 0.853 | 0.890 | 0.942 | 0.899 | 0.861 | 0.490 |
| noise ALPHA 0.5 | 0.715 | 0.676 | 0.783 | 0.766 | 0.735 | 0.711 | 1.436 |
| noise ALPHA 1.0 | 0.547 | 0.527 | 0.590 | 0.608 | 0.568 | 0.554 | 2.466 |
| colour alpha 1 | 0.999 | 0.944 | 0.949 | 0.973 | 0.966 | 0.921 | 0.201 |
| colour alpha 2 | 0.999 | 0.943 | 0.947 | 0.973 | 0.966 | 0.922 | 0.200 |
| narrowband | 0.999 | 0.944 | 0.950 | 0.971 | 0.966 | 0.917 | 0.192 |
| rho 0.5 | 0.999 | 0.883 | 0.973 | 0.971 | 0.956 | 0.895 | 0.242 |
| rho 0.9 | 0.998 | 0.774 | 0.970 | 0.957 | 0.925 | 0.846 | 0.339 |
| rho 1.0 | 0.996 | 0.525 | 0.965 | 0.806 | 0.823 | 0.691 | 0.747 |

Mean MAC on the same deck nodes and the same structures, FDD against the networks (K1 and K4: seed means):

| test set | FDD population | FDD rank | K1 coh+orient | K4 coh+orient | K1 orient | K4 orient |
|---|---|---|---|---|---|---|
| `paper_varexc` | 0.967 | 0.875 | 0.901 | 0.910 | 0.875 | 0.891 |
| `paper_varexc_T120` | 0.961 | 0.887 | 0.909 | 0.911 | 0.879 | 0.894 |
| `test_T30` | 0.961 | 0.861 | 0.887 | 0.897 | 0.870 | 0.887 |
| noise ALPHA 0.2 | 0.899 | 0.904 | 0.835 | 0.835 | 0.875 | 0.891 |
| noise ALPHA 0.5 | 0.735 | 0.922 | 0.784 | 0.792 | 0.873 | 0.889 |
| noise ALPHA 1.0 | 0.568 | 0.790 | 0.705 | 0.717 | 0.851 | 0.843 |
| colour alpha 1 | 0.966 | 0.871 | 0.875 | 0.883 | 0.848 | 0.873 |
| colour alpha 2 | 0.966 | 0.863 | 0.795 | 0.802 | 0.770 | 0.782 |
| narrowband | 0.966 | 0.867 | 0.781 | 0.788 | 0.722 | 0.729 |
| rho 0.5 | 0.956 | 0.830 | 0.855 | 0.866 | 0.850 | 0.868 |
| rho 0.9 | 0.925 | 0.709 | 0.726 | 0.730 | 0.775 | 0.797 |
| rho 1.0 | 0.823 | 0.599 | 0.653 | 0.647 | 0.749 | 0.767 |

Frequency error on white records (Hz; FDD: labelled modes, wrong picks included; networks: MAE over the four modes): 0.199 (FDD population), 0.654 (FDD rank), 0.337 / 0.435 (K1 coh+orient / orient), 0.297 / 0.381 (K4). All sets are in `fdd_vs_network.csv`.

The paired difference network − FDD (population) on white records is −0.066 [−0.077, −0.055] (K1 coh+orient) and −0.091 [−0.105, −0.078] (K1 orient); the K1 networks are below FDD on every set except the two noisier ones (`fdd_vs_network_paired.csv`). The FDD rank labeller (no population information) is level with the K1 orientation network on white records (0.875).

### Degradation: each condition minus `paper_varexc` (same structures; `fdd_vs_network_delta.csv`)

Change in mean deck MAC; bootstrap 95 % over structures for the FDD column (intervals for every column are in the file):

| condition | FDD population | FDD rank | K1 coh+orient | K4 coh+orient | K1 orient | K4 orient |
|---|---|---|---|---|---|---|
| 120 s | −0.006 [−0.012, −0.001] | +0.011 | +0.008 | +0.002 | +0.004 | +0.003 |
| 30 s | −0.005 [−0.011, +0.000] | −0.015 | −0.014 | −0.013 | −0.006 | −0.004 |
| noise ALPHA 0.2 | −0.067 [−0.084, −0.051] | +0.029 | −0.065 | −0.075 | −0.000 | +0.000 |
| noise ALPHA 0.5 | −0.231 [−0.263, −0.200] | +0.047 | −0.117 | −0.118 | −0.002 | −0.002 |
| noise ALPHA 1.0 | −0.399 [−0.437, −0.361] | −0.086 | −0.196 | −0.192 | −0.025 | −0.048 |
| colour alpha 1 | −0.000 [−0.001, +0.000] | −0.004 | −0.026 | −0.027 | −0.028 | −0.019 |
| colour alpha 2 | −0.001 [−0.004, +0.001] | −0.012 | −0.105 | −0.108 | −0.105 | −0.109 |
| narrowband | −0.001 [−0.006, +0.003] | −0.008 | −0.120 | −0.122 | −0.153 | −0.163 |
| rho 0.5 | −0.010 [−0.016, −0.005] | −0.045 | −0.046 | −0.044 | −0.026 | −0.024 |
| rho 0.9 | −0.042 [−0.051, −0.033] | −0.167 | −0.175 | −0.179 | −0.101 | −0.094 |
| rho 1.0 | −0.144 [−0.159, −0.129] | −0.276 | −0.248 | −0.263 | −0.126 | −0.125 |

Identification and frequency error under the same changes (FDD: identified rate and f err; networks: f MAE), change vs white:

| condition | FDD identified | FDD f err (Hz) | K1 coh+orient f MAE | K1 orient f MAE |
|---|---|---|---|---|
| 120 s | −0.011 | +0.037 | −0.022 | −0.025 |
| 30 s | −0.013 | −0.020 | +0.014 | +0.026 |
| noise ALPHA 0.2 / 0.5 / 1.0 | −0.060 / −0.210 / −0.368 | +0.291 / +1.236 / +2.266 | +0.079 / +0.168 / +0.292 | +0.001 / +0.015 / +0.135 |
| colour alpha 1 / 2 / narrowband | −0.001 / +0.000 / −0.004 | +0.002 / +0.001 / −0.007 | +0.029 / +0.122 / +0.301 | +0.048 / +0.161 / +0.472 |
| rho 0.5 / 0.9 / 1.0 | −0.026 / −0.075 / −0.231 | +0.042 / +0.140 / +0.548 | +0.107 / +0.329 / +0.445 | +0.053 / +0.236 / +0.314 |

Per mode at the harshest condition of each factor (change in per-mode MAC, B1 / T1 / B2 / T2):

| condition | FDD population | K1 coh+orient | K1 orientation |
|---|---|---|---|
| rho 1.0 | −0.003 / **−0.419** / +0.017 / −0.169 | −0.164 / −0.301 / **−0.351** / −0.177 | −0.119 / −0.179 / −0.147 / −0.060 |
| noise ALPHA 1.0 | **−0.452** / −0.417 / −0.358 / −0.367 | −0.187 / **−0.314** / −0.152 / −0.130 | −0.029 / −0.031 / −0.024 / −0.015 |
| colour alpha 2 | +0.000 / −0.001 / −0.001 / −0.002 | −0.070 / −0.136 / −0.164 / −0.052 | −0.086 / −0.138 / −0.137 / −0.059 |
| narrowband | −0.000 / −0.000 / +0.001 / −0.005 | −0.075 / −0.156 / −0.164 / −0.086 | −0.151 / −0.209 / −0.157 / −0.096 |

(The K1 rows are deck-node values; they differ in the third digit from the all-node values of the robustness table above.)

**Reading.**

- On noise-free white records FDD (population labeller) is ahead of every network: 0.967 against 0.901 / 0.875 (K1) and 0.910 / 0.891 (K4), with a smaller frequency error (0.199 Hz against 0.30–0.44 Hz). The class prior inside the labeller is part of that (the class template alone, no record, scores 0.946 on these structures).
- **Colour and narrowband inputs do not move FDD** (−0.001 at alpha 2 and with a narrowband part) and cost the networks 0.03 to 0.16 (K1 and K4, both edge inputs).
- **Spatial correlation** hurts both, FDD less (rho 1.0: −0.144 against −0.248 / −0.126 for K1 coh+orient / orientation). FDD loses T1 (−0.419) and T2 (−0.169) and keeps B1 and B2; the coherency network loses B2 most (−0.351) and T1 (−0.301). T1 is the mode whose peak disappears: under rho 1.0 it has under 5 % of the peak height in 80 % of the structures (modal-excitation section).
- **Noise hurts FDD more than either network at the higher levels.** At ALPHA 0.5 and 1.0 FDD loses 0.231 and 0.399, K1 coh+orient 0.117 and 0.196, K1 orientation 0.002 and 0.025; the networks end above FDD (K1 coh+orient − FDD +0.049 [+0.014, +0.085] at ALPHA 0.5, +0.137 [+0.095, +0.180] at ALPHA 1.0; orientation +0.138 and +0.283). At ALPHA 0.2 (field-like) FDD is still ahead (0.899 against 0.835 coherency and 0.875 orientation). FDD also mis-picks: the identified rate falls to 0.554 and the frequency error rises to 2.47 Hz at ALPHA 1.0, against 0.57–0.63 Hz for the networks. The FDD settings were chosen on noise-free records and not re-tuned for the noise sets (see caveats). The rank labeller, with the same prominence threshold, behaves differently (it gains at ALPHA 0.2 and 0.5, +0.029 and +0.047; B2 0.696 → 0.895 at ALPHA 0.5; not examined further).
- **Record length**: 30 s and 120 s change FDD by at most 0.006 and the networks by at most 0.014 (FDD is 0.006 lower at 120 s than at 60 s, the networks 0.002–0.008 higher).

## Phase 2b: modal excitation (`y_modal.py`; EC-05, "adequate modal excitation")

**Definition** (T18's, `r_excitation_realism.py`, applied to the population structures). The PSD of every graph node is the stored `x_psd` times `x_psd_row_scale` (undoing the row normalisation; checked against the re-simulated Welch PSD, 1.4e-10 relative). It is summed over the deck nodes (the supports carry the injected excitation). The peak of a mode is the largest value of the summed PSD within ±0.2 Hz of the mode's label frequency; the share is that peak over the sum of the four peaks. Mean share (10th percentile) per mode and test set, and the share of structures in which a mode has less than 5 % (`modal_share_summary.csv`, `modal_share_per_sample.csv.gz`):

| test set | B1 | T1 | B2 | T2 | structures with < 5 % share: B1 / T1 / B2 / T2 |
|---|---|---|---|---|---|
| `paper_varexc` (white, 60 s) | 5 % (1 %) | 9 % (2 %) | 18 % (7 %) | **67 %** (49 %) | 65 % / 42 % / 4 % / 0 % |
| 120 s | 5 % (1 %) | 10 % (2 %) | 18 % (8 %) | 67 % (51 %) | 62 % / 40 % / 2 % / 0 % |
| 30 s | 5 % (1 %) | 9 % (1 %) | 18 % (6 %) | 68 % (45 %) | 63 % / 43 % / 6 % / 0 % |
| noise ALPHA 0.2 | 5 % (1 %) | 9 % (2 %) | 18 % (7 %) | 67 % (49 %) | 64 % / 41 % / 4 % / 0 % |
| noise ALPHA 0.5 | 6 % (1 %) | 10 % (2 %) | 18 % (7 %) | 67 % (49 %) | 61 % / 40 % / 4 % / 0 % |
| noise ALPHA 1.0 | 6 % (2 %) | 10 % (3 %) | 18 % (8 %) | 65 % (48 %) | 51 % / 33 % / 2 % / 0 % |
| colour alpha 1 | 11 % (3 %) | 13 % (3 %) | 21 % (8 %) | 55 % (38 %) | 24 % / 20 % / 4 % / 1 % |
| colour alpha 2 | 20 % (7 %) | 16 % (6 %) | 23 % (8 %) | 41 % (25 %) | 4 % / 9 % / 3 % / 1 % |
| narrowband | 8 % (0 %) | 11 % (0 %) | 20 % (1 %) | 60 % (10 %) | 71 % / 56 % / 26 % / 5 % |
| rho 0.5 | 8 % (1 %) | 7 % (1 %) | 44 % (17 %) | 41 % (22 %) | 43 % / 62 % / 4 % / 1 % |
| rho 0.9 | 10 % (1 %) | 6 % (0 %) | **65 %** (17 %) | 19 % (5 %) | 36 % / 78 % / 6 % / 11 % |
| rho 1.0 | 11 % (1 %) | 5 % (0 %) | **71 %** (19 %) | 13 % (0 %) | 38 % / **80 %** / 6 % / **63 %** |

- **Under the paper's own white, independent support excitation the four modes are not equally excited.** T2 takes 67 % of the peak height on average (49 % or more in 90 % of the structures), B2 18 %, T1 9 % and B1 5 %: B1 has under 5 % of the peak height in 65 % of the structures and T1 in 42 %. The FE twins of the nine real bridges under the same excitation gave 11 / 16 / 13 / **60** % (T18); the field recordings 47 / 41 / 7 / 6 %.
- Length and noise leave the shares alone (ALPHA 1.0 raises B1 and T1 slightly, to 6 % and 10 %). Colour moves share from T2 to B1 and T1 (alpha 2: 20 / 16 / 23 / 41 %). A narrowband part makes the shares erratic (10th percentile of B1 and T1 0 %, of T2 10 %): the resonance takes the peak height. Spatial correlation moves it to B2 (44 % at rho 0.5, 71 % at rho 1.0) and away from T2 (13 % at rho 1.0, below 5 % in 63 % of the structures) and T1 (5 %, below 5 % in 80 %): a base motion common to the supports of a direction does not drive the antisymmetric modes.

### MAC against share (`mac_vs_share.csv`)

Deck-node MAC of each (structure, mode) in bins of its share, pooled over the 12 sets (24 000 mode instances; n in brackets), K1 networks (seed means) and FDD population:

| share of the peak height | FDD population | K1 coh+orient | K1 orientation |
|---|---|---|---|
| < 5 % | 0.865 (6411) | 0.810 | 0.837 |
| 5–15 % | 0.903 (6245) | 0.820 | 0.841 |
| 15–30 % | 0.884 (4197) | 0.832 | 0.844 |
| > 30 % | 0.908 (7147) | 0.785 | 0.799 |

The pooled bins mix modes, structures and conditions (the > 30 % bin is mostly T2 under white or coloured excitation and B2 under correlation), so the per-mode values are the informative ones (n in brackets; the last row is the Spearman rank correlation of share and MAC):

| FDD population | B1 | T1 | B2 | T2 |
|---|---|---|---|---|
| < 5 % | 0.910 (2910) | 0.835 (2725) | 0.852 (361) | 0.763 (415) |
| 5–15 % | 0.937 (2102) | 0.874 (2015) | 0.896 (1662) | 0.904 (466) |
| 15–30 % | 0.968 (781) | 0.789 (910) | 0.884 (2081) | 0.932 (425) |
| > 30 % | 0.994 (207) | 0.528 (350) | 0.949 (1896) | 0.916 (4694) |
| Spearman | 0.27 | 0.16 | 0.53 | 0.38 |

| K1 coh+orient | B1 | T1 | B2 | T2 |
|---|---|---|---|---|
| < 5 % | 0.883 | 0.789 | 0.446 | 0.763 |
| 5–15 % | 0.885 | 0.819 | 0.739 | 0.817 |
| 15–30 % | 0.889 | 0.799 | 0.828 | 0.819 |
| > 30 % | 0.874 | 0.699 | 0.714 | 0.815 |
| Spearman | −0.08 | 0.02 | 0.02 | 0.15 |

(K1 orientation: the same pattern, Spearman −0.04 / −0.04 / 0.11 / 0.19; B2 under 5 %: 0.405. K4 is in the file.)

Conditions matter more than the pooled bins suggest, so four subsets (all modes, the same bins from < 5 % to > 30 %; Spearman in brackets):

| subset | FDD population | K1 coh+orient | K1 orientation |
|---|---|---|---|
| white 60 s | 0.992 / 0.975 / 0.922 / 0.961 (0.30) | 0.933 / 0.890 / 0.899 / 0.881 (0.01) | 0.921 / 0.864 / 0.886 / 0.835 (−0.07) |
| noise ALPHA 0.5 | 0.662 / 0.776 / 0.762 / 0.746 (0.48) | 0.819 / 0.763 / 0.805 / 0.760 (0.03) | 0.918 / 0.865 / 0.882 / 0.834 (−0.06) |
| noise ALPHA 1.0 | 0.499 / 0.608 / 0.552 / 0.586 (0.32) | 0.689 / 0.667 / 0.732 / 0.746 (0.24) | 0.898 / 0.843 / 0.855 / 0.820 (−0.01) |
| rho 1.0 | 0.703 / 0.900 / 0.929 / 0.945 (0.70) | 0.674 / 0.746 / 0.783 / 0.528 (−0.09) | 0.761 / 0.793 / 0.823 / 0.684 (−0.02) |

- **For FDD the MAC rises with the share where excitation is short**: at rho 1.0 the MAC is 0.703 for modes with under 5 % of the peak height and 0.945 for those with over 30 % (Spearman 0.70); with noise at ALPHA 0.2 / 0.5 / 1.0 the Spearman is 0.60 / 0.48 / 0.32, and the order of the noise-induced losses at ALPHA 0.2 is the order of the shares (B1 −0.088, T1 −0.091, B2 −0.059, T2 −0.033, against shares of 5 / 9 / 18 / 67 %). On noise-free white records a low share costs FDD nothing in B1 (0.999 for shares under 5 %, 323 structures) and little in T1 (0.991 under 5 %, 210 structures).
- **For the networks the MAC does not follow the share** in the same way (Spearman −0.2 to +0.2 per mode; about 0 at the noise levels for orientation): their losses under colour, narrowband and correlation are not the weak modes' losses alone. The exception in these tables is B2 with under 5 % of the peak height under white excitation (21 structures: coherency 0.70, orientation 0.54, FDD 0.91; for 5–15 % 0.83 / 0.78 / 0.97).
- Not everything is explained by the share. Under white excitation T1's MAC falls as its share rises, in FDD (0.991, 0.972, 0.846, 0.545 for the four bins; 210, 195, 75, 20 structures) and in the networks (coherency 0.928, 0.923, 0.895, 0.811). Which structures have a dominant T1, and why they identify worse, is not examined here.
- The share is relative to the other three modes; it is not a signal-to-noise ratio. The bins pool different structures and conditions; the Spearman values are descriptive, not tests.

## Phase 2b: two diagnostics of the phase 2a findings

Measurements only; explanations are marked as hypotheses.

### (a) The noise coherency + orientation networks (0.90 on noisy data, 0.36 on clean, 0.28 on the real bridges)

Median |coherency| of the 800-d edge input (`diag_coherency.csv`): per structure the median over all graph edges and the four mode bins (the label frequencies for synthetic sets, the SSI frequencies for the real bridges), and over background bins (1.5–20 Hz, more than three bins away from the modes); then the median over structures (over the nine bridges for the real inputs):

| input | median \|γ\| at the modes | at background bins |
|---|---|---|
| `noise_trainval` (the noise arm's training pool, 600 structures) | 0.969 | **0.787** |
| `test_noise_a020` | 0.971 | 0.789 |
| `test_noise_a050` | 0.871 | 0.564 |
| `test_noise_a100` | 0.677 | 0.422 |
| `paper_varexc` (clean, white) | 0.999 | 0.970 |
| real bridges, field inputs (`data/field_inputs_v2`; the nine bridge medians range 0.996–0.999 and 0.974–0.993) | 0.998 | 0.989 |
| T18's measure (mean \|γ\| over all sensor pairs), field recordings | 0.941 | 0.477 |
| T18's measure, FE twins, supports, ALPHA 0 / 0.2 | 0.980 / 0.960 | 0.650 / 0.464 |

Deck–deck edges give the same numbers within 0.02 (in the file). The real graphs' edges all touch an unmeasured node (no two sensors are adjacent: 0 of 3 490 edges join two measured sensors), whose record is the sensors' harmonic propagation (E5's builder), so the real input coherency is that of interpolated records and not the pair coherency of T18. T22's ALPHA_s was fitted to the latter (field 0.477, FE twins at ALPHA 0.2 0.464). On the graph edges the noise arm's training pool has a background coherency of 0.79, below the clean synthetic data (0.97) and the real inputs (0.99).

*Hypothesis (not tested):* the noise coherency networks learned to read inputs whose background coherency lies near 0.79, and clean or real inputs (0.97–0.99) lie outside that range. A pool mixing clean and noisy records was not trained.

Per-mode frequency error (Hz, absolute error against the label; seed mean of the three noise coherency + orientation networks) and per-mode all-node MAC, against K1 coh+orient (`diag_noise_freq.csv`):

| set | network | f err B1 / T1 / B2 / T2 | mean | MAC B1 / T1 / B2 / T2 |
|---|---|---|---|---|
| `noise_trainval` (92 validation structures) | noise | 0.112 / 0.318 / 0.334 / 0.497 | 0.315 | 0.960 / 0.909 / 0.875 / 0.751 |
| | K1 | 0.184 / 0.393 / 0.355 / 0.605 | 0.384 | 0.919 / 0.850 / 0.803 / 0.792 |
| `paper_varexc` | noise | **0.423 / 0.609 / 0.574 / 1.326** | **0.733** | **0.491 / 0.265 / 0.402 / 0.277** |
| | K1 | 0.143 / 0.334 / 0.348 / 0.522 | 0.337 | 0.947 / 0.916 / 0.856 / 0.880 |
| `test_noise_a020` | noise | 0.121 / 0.345 / 0.337 / 0.534 | 0.334 | 0.957 / 0.900 / 0.861 / 0.735 |
| | K1 | 0.185 / 0.418 / 0.420 / 0.639 | 0.416 | 0.918 / 0.839 / 0.796 / 0.786 |
| `test_noise_a050` | noise | 0.167 / 0.412 / 0.412 / 0.612 | 0.401 | 0.944 / 0.838 / 0.762 / 0.711 |
| | K1 | 0.264 / 0.558 / 0.469 / 0.728 | 0.505 | 0.864 / 0.743 / 0.764 / 0.762 |
| `test_noise_a100` | noise | 0.265 / 0.542 / 0.491 / 0.696 | 0.498 | 0.904 / 0.731 / 0.659 / 0.685 |
| | K1 | 0.385 / 0.688 / 0.525 / 0.918 | 0.629 | 0.759 / 0.599 / 0.705 / 0.752 |
| real bridges (vs SSI) | noise | 1.007 / 1.056 / 2.073 / 3.870 | 2.001 | 0.645 / 0.307 / 0.040 / 0.131 |
| | K1 | 0.590 / 1.200 / 2.034 / 3.270 | 1.774 | 0.801 / 0.612 / 0.420 / 0.387 |

On `paper_varexc` every mode is affected, none is spared: the frequency error is 3.0× (B1), 1.8× (T1), 1.6× (B2) and 2.5× (T2) that of K1, and the MAC falls in all four modes (B1 0.49, not only the torsion modes). On the noisy sets the noise networks have the lower frequency error in every mode at every level (mean 0.334 against 0.416 at ALPHA 0.2), the higher MAC in B1 and T1 (and in B2 up to ALPHA 0.5) and the lower MAC in T2 (0.735 against 0.786 at ALPHA 0.2). On the real bridges B1 is 0.16 and T1 0.31 below K1, and B2 and T2 are near zero (0.04, 0.13; K1 0.42, 0.39). The orientation noise arm equals K1 on clean data (0.874 against 0.875, phase 2a), so the clean-data failure is tied to the coherency input.

### (b) Mixed coherency + orientation, seed 124 (`diag_mixed_history.csv`, `diag_mixed_summary.csv`)

| seed | best epoch | best val loss: total / shape / freq | val total at epoch 10 / 25 / 50 / 100 / 200 / last | train total, last | val total, min after epoch 100 |
|---|---|---|---|---|---|
| 123 | 285 | 0.107 / 0.033 / 0.298 | 0.212 / 0.192 / 0.142 / 0.125 / 0.122 / 0.122 | 0.029 | 0.107 |
| 124 | **55** | **0.165 / 0.088** / 0.310 | 0.200 / 0.177 / 0.170 / 0.181 / 0.182 / 0.188 | 0.042 | 0.167 |
| 125 | 138 | 0.107 / 0.038 / 0.276 | 0.208 / 0.143 / 0.120 / 0.118 / 0.127 / 0.121 | 0.029 | 0.107 |

- All three seeds start together (val total 0.40 at epoch 0, 0.20–0.21 at epoch 10). Seed 124 stops improving at about epoch 25 (0.177) and stays between 0.165 and 0.205 for the remaining 375 epochs, while seeds 123 and 125 continue to about 0.12 (epoch 50: 0.142 and 0.120). The gap is in the shape part of the loss (0.088 against 0.033 and 0.038 at the best epoch); the frequency part is similar in all three (0.31, 0.30, 0.28). The validation loss of seed 124 sits on a plateau, not on noise about a falling curve (standard deviation over epochs 100–399: 0.005; 0.004 for the other seeds), and its training loss also ends higher (0.042 against 0.029).
- *Hypothesis (not tested):* a poor optimisation outcome of this seed on the shape head (the training pool, split and hyperparameters are the same for the three seeds; only the initialisation and the order of the batches differ), not a property of the data. A fourth seed or another learning-rate schedule would show whether it recurs.

## Answers to EC-05 and EC-36 (excitation parts)

**EC-05: "Broadband random excitation is not sufficient on its own."** The statements below are measured on the T22 data (N = 600 networks; FDD and the networks scored on the same 500 simulated structures, support excitation only; a simulated linear model) and are not field results.

- *Assumed linear, time-invariant regime over each record.* The simulator is a linear, time-invariant modal model with constant modal damping, driven by support acceleration over a record of 60 s (30 s and 120 s in the length tests); nothing in this study tests non-linear or time-varying behaviour. Within the linear model the record length is a minor factor: 30 s and 120 s change FDD's mean MAC by −0.005 and −0.006 and the networks' by −0.004 to −0.014 and +0.002 to +0.008 (tables above). The stationarity of real ambient excitation over a record is not examined (T18 compares spectra, not stationarity).
- *Adequate modal observability and excitation.* Observability: in this comparison every deck node is measured (FDD) or every graph node is a network input; sparse layouts are T5's (two and four sensors on the paper's shared record: FDD MAC 0.838 and 0.965) and T19's. Excitation: **modes are not automatically excited.** Under the paper's white support excitation T2 takes 67 % of the peak height and B1 5 % (65 % of the structures have under 5 % in B1, 42 % in T1); under fully correlated supports T1 has under 5 % in 80 % of the structures and T2 in 63 %, and B2 takes 71 % (modal-excitation table). How this shows in identification: on noise-free records FDD still identifies weakly excited modes (B1: MAC 0.999 for shares under 5 %), but it fails where the excitation drops: T1 under correlated supports (−0.419 at rho 1.0), and the weakest modes first under noise (MAC loss at ALPHA 0.2: B1 −0.088, T1 −0.091, B2 −0.059, T2 −0.033). The networks lose B2 and T1 under correlation and T1 under noise.
- *How coloured or correlated inputs affect the interpretation of response spectra.* Colour (PSD ∝ f^−α, α up to 2) moves peak height from T2 to B1 and T1 (T2 67 % → 41 % at α = 2) and leaves FDD unchanged (−0.001), but costs the networks 0.03 to 0.16 in MAC (they learned the white-noise peak-height pattern; the mixed orientation network recovers part of it, +0.105 at α = 2, at a cost of 0.061 on white records: phase 2a). A narrowband component adds a spectral peak that is not a mode and makes the shares erratic (10th percentile of B1 and T1 0 %); FDD is unchanged (−0.001), the networks lose 0.12 to 0.16. Spatial correlation between supports removes the excitation of the antisymmetric modes and moves it to B2: FDD loses T1 (−0.42) and T2 (−0.17), the coherency network loses B2 most (−0.35) and T1 (−0.30), the orientation network 0.06 to 0.18 per mode. Which modes appear in a response spectrum, and at what relative height, depends on the input's colour and spatial correlation as well as on the structure; a method that reads shape from the peak degrades where a mode's share vanishes.

**EC-36: excitation, record length and noise.**

- *Record length.* Training on 120 s records instead of 60 s gives no benefit (phase 2a: −0.008 coherency, +0.001 orientation on `paper_varexc`). Scoring at other lengths: networks −0.014 / −0.006 at 30 s and +0.008 / +0.004 at 120 s (K1 coherency / orientation); FDD −0.005 and −0.006. Identification is stable between 30 s and 120 s in this linear model.
- *Measurement noise.* Noise is the condition that hurts FDD most (MAC −0.067 / −0.231 / −0.399 at ALPHA 0.2 / 0.5 / 1.0, identified rate 0.86 / 0.71 / 0.55, frequency error 0.49 / 1.44 / 2.47 Hz) and the coherency network next (−0.065 / −0.117 / −0.196), while the orientation network barely moves (−0.000 / −0.002 / −0.025). Training on noise at ALPHA_s = 0.2 helps the coherency network on noisy tests (0.863 against 0.835 at ALPHA 0.2) and breaks it on clean and real inputs (0.359 on `paper_varexc`, 0.281 on the real bridges); the diagnostic above shows that the input range it was trained on (background coherency 0.79) lies away from the clean synthetic (0.97) and the real inputs (0.99).
- *Excitation.* The training excitation matters for what a network transfers to (mixed arm, phase 2a), and no training variation in this study gives a consistent gain on the nine real bridges.

## Caveats

- N = 600, 400 epochs, three seeds per arm (K4 seed 123 is T16's run). Bootstrap intervals resample structures, not seeds. Seed SDs of the mean MAC on `paper_varexc` are 0.001–0.014, except the coherency mixed arm (0.168).
- Validation uses each arm's own pool, so best epochs and validation losses differ in meaning across arms. The checkpoint rule (total validation loss) picks early epochs for several runs (orientation T120 93, mixed 53, mixed coh+orient 55).
- The arms differ from K1 in the training excitation only; the mixed arm changes three things at once, and its draws are a single design (alpha ~ U[0, 2], rho ~ U[0, 0.9], narrowband p 0.5). Test sets use one realisation per structure.
- Test noise is added at absolute levels (0.2 / 0.5 / 1.0 × the in-band deck RMS); the noise arm was trained at 0.2 and is evaluated on the same level at ALPHA 0.2, a test seed disjoint from its training seed.
- Supports only. No deck forcing (T20: no benefit).
- Real bridges: nine structures, per-bridge MAC is a small-sample statistic; the mean over bridges is not a significance test.
- The Ng = 2 balcony label swap (568 structures) is still in the labels (manifest §5.5).
- Phase 2b: FDD uses T5's settings, chosen on noise-free validation records of the old shared excitation, and no setting was re-tuned for the noise, colour or correlation sets; a re-tuned prominence threshold could change FDD's noise columns. The population labeller uses E18's class shape prior and a frequency prior from the training split: it is not a pure data-driven FDD, and the class template alone scores 0.946.
- Phase 2b: FDD and the networks are compared on the deck nodes (supports excluded) and on noise-free synthetic structures plus noise sets at three absolute levels; SSI was not run (T5); `fresh_test` is not in the FDD comparison; one record per structure and condition (no record-to-record spread beyond the 500 structures).
- Phase 2b: the mode share is a relative peak height measured at the label frequency of the FE mode (in the noisy sets the peak includes noise); it is not a signal-to-noise ratio, and the share bins pool different modes, structures and conditions. The coherency diagnostic compares graph-edge coherency; the real inputs' edges involve propagated records and are not T18's sensor-pair measure. The two diagnostics are measurements; every explanation in them is a hypothesis.

## Files

`eval_summary.csv` (run × set: mean MAC, per mode, frequency MAE; 390 rows), `eval_per_sample.csv.gz` (per structure, 7 significant digits), `eval_cross.csv` (arm × edge input × set: mean, SD, min, max), `contrasts_train.csv`, `contrasts_robust.csv`, `real_zeroshot.csv`, `real_summary.csv` (per run), `real_seeds.csv`, `real_per_bridge.csv`, `real_contrasts.csv`, `training_summary.csv`, `train_gates.json`, `train_launch.json`, `eval_gates.json`. Phase 1: `noise_fit*.csv/json`, `prepare_*.json`. Batch 1: `K1_vs_K4/`. Phase 2b: see "What ran in phase 2b" at the end.

## What ran in phase 2b

```bash
python tools/run_stage.py pipeline/y_fdd.py --gate-b --workers 16     # gate (b): T5's FDD rows reproduced (0.5 min)
python tools/run_stage.py pipeline/y_fdd.py --workers 16              # 12 sets x 500 structures (33 min)
python tools/run_stage.py pipeline/y_deck.py --workers 12             # networks: deck-node MAC and per-mode frequency errors (8.8 min)
python tools/run_stage.py pipeline/y_modal.py                         # shares, FDD vs networks, MAC vs share, diagnostics (2.5 min)
```

New files: `fdd_rows.csv.gz`, `fdd_summary.csv`, `fdd_timing.csv`, `fdd_checks.json`, `deck_per_sample.csv.gz`, `deck_gates.json`, `fdd_vs_network.csv`, `fdd_vs_network_delta.csv`, `fdd_vs_network_paired.csv`, `modal_share_per_sample.csv.gz`, `modal_share_summary.csv`, `mac_vs_share.csv`, `modal_gates.json`, `diag_coherency.csv`, `diag_noise_freq.csv`, `diag_mixed_history.csv`, `diag_mixed_summary.csv`. No network was trained and no phase-2a number changed. `data/T22/fdd/` (not tracked) holds the resume files of `y_fdd`; `data/T22` is in `DATA_MANIFEST.tsv.gz` since this phase (`tools/hash_data.py --add data/T22`).
