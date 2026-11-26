# T25 mask arms: sensor masks and propagation during training (EC-30, EC-41)

Status (2026-11-26): decisions of 2026-11-26 applied (sparse-only menu, second arm with a measured flag, 1000 epochs,
per-seed split draws). Pilot regenerated with the sparse-only menu and the full data written; all gates pass. Nothing trained.
Code: `pipeline/d_mask_common.py` (layouts, masked inputs), `pipeline/d_mask_prepare.py` (data, gates, load check),
`pipeline/d_mask_train.py` (the two arms' job definitions, used through `d_train.py`'s WP-C hook).

## The question

EC-30: *"Priority experiment: train with sensor masks and the same propagation pipeline used at inference, then compare
against dense-trained inference at matched sensor counts. [...] Without this control, the reported decline cannot be
attributed to unavoidable sensor sparsity rather than reconstruction bias and train–test mismatch."* EC-41 asks for this
experiment before submission if feasible.

How to read the result. If the mask-trained network closes most of the gap between dense and sparse inputs at a given
sensor count, the decline in analysis 3 came from the mismatch between training and test inputs. If it does not, the
limit is the information that survives sparse measurement plus propagation. The operator ceiling (the true shapes passed
through the same propagation) bounds both networks. T22 matters for the field: on the real bridges no input edge joins
two measured sensors, so every field input is a propagated input. Field inputs therefore come from the distribution this
arm trains on.


## What stays fixed: only the masking changes

The comparison network is the sweep's N = 2000 network of the same seed (`t25_sweep_N2000_s<seed>`): the same protocol,
the same split draw, the same 1000 epochs. The main network (5000 epochs) is not the matched comparator.

| | sweep N2000 (dense) | mask arm | maskflag arm |
|---|---|---|---|
| structures, roles | U_2000, the seed's split draw (123: `data/splits_v2`, 124: `draw1`, 125: `draw2`) | same | same |
| record | one own record per structure, `SeedSequence([20261125, idx])`, 60 s white support noise | **the same record** (re-simulated; no new excitation seed) | same |
| labels | label set v2 | byte-identical label keys; v2 | same |
| network, loss | EdgeGAT, `cpsd_full_orient` (802-d), sign-invariant + 0.25 x frequency MSE | same | same |
| node input | PSD (400-d) | PSD (400-d) | PSD + measured flag (401-d, `psd_mask`) |
| epochs, seeds, threads | 1000, 123-125, 2 | same | same |
| inputs | the dense stored features | four sparse sensor layouts per structure (K = 4 pools); one drawn per structure per epoch | same data |

U_2000 is the same set in every split draw, so one data set serves all three seeds (only the train / validation roles
differ). The arms use one record per structure rather than T17's four, so they isolate the masking. T22 batch 1 found no
benefit on the real bridges from four records.

## Layouts

**Menu: sparse only.** Analysis 3's layouts, built by its own code (`stage3_sensor_sweep.station_nodes`, imported
unchanged): n stations per girder line at x = L(1 - k/n), with n in {1, 2, 3, 4, 5, 6, 8, 10, 12}. The front beam is
always measured and the hinge line never. Two families: `outer` (two outer girders, 2n sensors) and `all` (every girder,
Ng*n sensors). Entries that resolve to the same node set as an earlier entry are dropped. That happens only at Ng = 2,
where `all` = `outer`, so the menu has 9 entries at Ng = 2 and 18 otherwise. Every layout could be built in the pilot.

**Why no `dense` entry (decision 2026-11-26).** The dense end of the comparison is the dense-trained network's: EC-30's
contrast is dense-trained vs mask-trained at matched sensor counts, and a dense-trained network already exists for every
seed. Keeping `dense` in the menu (about 5 % of presentations) would blur that contrast. `DENSE_IN_MENU = True` in
`d_mask_common.py` restores the earlier menu (the pilot built with it was deleted).

**Draw.** For each structure, `default_rng(SeedSequence([20261320, idx])).choice(len(menu), 4, replace=False)`. Pool k
holds the k-th draw, so each structure gets four different layouts, uniform over the menu. Every structure of U_2000 is
written to all four pools, whatever its train/val role, so the data do not depend on the split draw. Seed 20261320 is
registered in DATA.md.

**Why uniform over analysis 3's levels.** The matched comparison is scored on exactly these layouts, so training on
them answers the reviewer's question as asked.

**Real bridges.** The real layouts have 14-16 sensors on both edges at about 7-8 irregular stations (x/L about 0.2-1.0,
denser near the front beam). That is closest to `outer` with n = 8 (16 sensors), inside the training range but not
on its grid. For every network the bridges test an unseen layout geometry.

## Masked inputs

These are analysis 3's inputs, bit for bit. The record is re-simulated from `params_json` with the structure's own seed
(`h_common.resimulate_payload`). Then:

1. Welch PSD at the sensors, propagated by the clamped harmonic extension (50 iterations, FE graph), then row-normalised
   and cut to 400 bins.
2. The bandpassed time series is propagated the same way, and the complex coherency is computed on every edge.

This is E14 stage 2's `propagated_inputs`, extended to also return the row scale and the 8-d CPSD arrays, so that no
excitation-dependent key in a masked sample keeps its dense value. Orientation is computed from `edge_attr_geom` when the
sample is loaded. It is never propagated. Each sample is the
T13 sample with `h_common.EXC_KEYS` replaced and five keys added (`mask_layout`, `mask_family`, `mask_n_per_line`,
`mask_sensor_nodes`, `mask_pool`).

## Validation and checkpoints

`fr_train.train(pools=...)` builds the training set as a `records.VariantSet` over the four pools (one layout drawn per
structure per epoch, `default_rng([20261130, epoch])`) but the validation set ONCE, as a plain `Phase2AEdgeDataset` over
`pools[0]` (checked in the code: `val_set = eg.Phase2AEdgeDataset(val_paths)`, `val_paths` resolved in `pool = pools[0]`;
the mock run's `variant_draws.csv` shows the per-epoch draw on the training set only). So validation is each validation
structure's pool-0 masked layout, fixed across epochs; it differs between seeds only through the split draw's roles.
WP-A's three checkpoints (best total, best shape, last) are saved; the reported checkpoint follows the sweep's rule.
After training, both arms and the dense network should also be scored on their validation structures with dense inputs
and with every layout (inference only; `d_score --split val`, `d_sparse`).

## The measured flag (maskflag arm)

EC-30 names *"a sparse-input model with a missingness mask"*. The second arm adds one node column: 1 = measured sensor,
0 = node filled by propagation (`node_feature_mode = "psd_mask"`, 401-d; library: `EdgeGATConv_Modal_GNN`, additive,
the `psd`/`amp` paths unchanged - `tools/verify_training.py` retrainings of `ec_t13_coh_K4_N600` and
`ec_t16_coh_signinv_amp` reproduce the archived histories number for number). Training reads the flag from each sample's
`mask_sensor_nodes`; no new data. Every evaluation path reads the node mode from the run folder and builds the flag from
what that case measures:

| path | flag = 1 at |
|---|---|
| `d_score` / `d_robust` (stored dense test inputs) | every node |
| `d_sparse` | `full`: every node; `zeros`: none; a layout: its sensor nodes |
| `d_decomp` (`u_decomposition.infer_job`) | ceiling: every FE node; prop_hybrid / zeroshot_hybrid: the hybrid graph's sensor nodes; prop_fegraph / zeroshot_fegraph (no sensor node in the FE subgraph): the FE nodes nearest the sensors |
| `d_finetune` (field inputs, hybrid graph) | the sensor nodes |

The plain mask arm cannot tell a measured node from a propagated one (it can partly infer it: propagated rows are
smoother). The maskflag arm can, so the pair separates "training on sparse inputs" from "knowing which inputs are measured".

## The matched comparison

| what | networks | inputs |
|---|---|---|
| synthetic | sweep N2000 (dense) vs mask vs maskflag, 3 seeds each (same seed = same split draw), the reported checkpoint | `d_sparse.py` on the same test structures and records (the unseen in-range set, 125 per Ng, and `paper_varexc`): `full`, `zeros`, and `outer`/`all` x n in LEVELS, built by the same E14 operator; the pilot checks that the arms' training inputs equal it (max diff 0.0) |
| real bridges | the same 9 networks | `data/field_inputs_v2`, the nine bridges, zero-shot (`d_decomp`) and fine-tuned (`d_finetune`) |

Report MAC per mode and frequency error against the number of sensors per family; paired differences per structure
(arm - dense) with bootstrap CIs over structures, and mean +- sd over seeds. The operator ceiling is a reference line.

## Training jobs and cost

`d_mask_train.job_specs()`: `t25_mask_v2_N2000_s{123,124,125}` and `t25_maskflag_v2_N2000_s{123,124,125}`; the sweep's
N2000 `fr_train.Job` with `pools = data/T25_mask/pool{0..3}/samples`, the seed's split-draw N2000 lists, 1000 epochs,
2 threads, node mode `psd` / `psd_mask`. Launch: `d_train.py --launch mask --slots 2` (requires `full_gates.json` and
`full_load_check.json` to pass).

- **Training.** T17 (N 2000, four pools, 2 threads) took about 9.3-10.5 s per epoch: about 2.6-2.9 h per 1000-epoch run.
  Six runs, two at a time on this machine (about 17 GB free; each ~7 GB resident / 9.4 GB committed): about 8-9 h wall.
- **Data.** 8000 samples, about 11.5 GB.

## Pilot (20 structures, 5 per Ng, `data/T25_mask_pilot`, sparse-only menu, regenerated 2026-11-26)

`pilot_gates.json`, `pilot_samples.csv`, `pilot_load_check.json`. All gates pass.

- Dense reproduction (re-simulated vs stored T13): x_psd 5.3e-9, coherency 1.2e-7, CPSD8 6.0e-8, row-scale relative
  2.2e-9, labels 1.0e-9 Hz / 6.4e-10 (all <= 1e-5). Graph and edges are equal.
- Every non-excitation key is byte-identical to T13 in all 80 samples; the key set is T13's plus the five `mask_*` keys.
- x is (n, 400), coherency (E, 800); finite; row max exactly 1; |edge| <= 1.0; no node unreached.
- Sensor rows vs the dense rows: <= 9.0e-8. Every one of the 80 samples is sparse and differs from the dense input.
- E14 identity: all 80 layouts equal `stage2_n10000_layouts.propagated_inputs` exactly (0.0).
- Loading: `records.build_variant_set(Phase2AEdgeDataset, cpsd_full_orient)`: node dim 400, edge dim 802; labels, graphs,
  node ids and orientation equal T13's in every pool; one `EpochLoader` epoch finite. With `psd_mask` the flag column
  equals `mask_sensor_nodes` exactly and columns 0-399 equal the `psd` input.
- Worker time per structure 2.7 / 3.9 / 5.2 / 6.5 s at Ng 2 / 3 / 4 / 5; disk per sample 0.88 / 1.25 / 1.58 / 2.02 MB.
- Mock training (3 epochs, 16 train / 4 val pilot structures, labels v2): both arms train; maskflag checkpoint node dim 401.

## Full data (`data/T25_mask`, written 2026-11-26)

2000 structures x 4 pools = 8000 samples, 11.5 GB, 48 min wall on 6 workers. `full_gates.json`: all pass. Dense
reproduction worst x_psd 4.1e-7, coherency 8.9e-7, labels 1.2e-7 Hz (<= 1e-5); every non-excitation key byte-identical to
T13; dims, finiteness, row max 1, |edge| <= 1, no unreached node; sensor rows vs dense <= 4.7e-7; E14 identity on the
first layout of every structure (2000 checked): 0.0. `full_load_check.json`: pass (node 400 / edge 802, labels / graphs /
orientation equal T13 in every pool, 8000/8000 inputs sparse, one epoch of 125 batches finite).

## Decisions taken (2026-11-26) and still open

Taken: sparse-only menu; uniform over analysis 3's layouts; the maskflag arm added; 1000 epochs against the sweep's N2000
networks; checkpoint chosen on masked validation (pool 0), as the sweep's rule.
Open: weighting toward field-like counts or irregular layouts (would change the "same layouts as analysis 3" framing).
