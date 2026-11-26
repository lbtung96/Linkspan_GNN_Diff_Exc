# T25 mask arm: sensor masks and propagation during training (EC-30, EC-41)

Status (2026-11-26): code and pilot only. Nothing has been trained and the full data set has not been written.
Code: `pipeline/d_mask_common.py` (layouts, masked inputs), `pipeline/d_mask_prepare.py` (data, gates, load check),
`pipeline/d_mask_train.py` (the job definition, used through `d_train.py`'s WP-C hook).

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

| | main network (dense) | mask arm |
|---|---|---|
| structures, roles | N 2000, `data/splits_v2` N2000 train / val | same |
| record | one own record per structure, `SeedSequence([20261125, idx])`, 60 s white support noise | **the same record** (re-simulated; no new excitation seed) |
| labels | T13 labels (the label set chosen for the main network, `orig` or `v2`) | byte-identical keys; the same label set |
| network, loss | EdgeGAT, `cpsd_full_orient` (802-d), node PSD (400-d), sign-invariant + 0.25 × frequency MSE | same |
| epochs, seeds, threads | 5000, 123–125, 2 | same |
| inputs | the dense stored features | four sensor layouts per structure (K = 4 pools); one is drawn per structure per epoch |

The arm uses one record per structure rather than T17's four, so it isolates the masking. T22 batch 1 found no benefit
on the real bridges from four records.

## Layouts

**Menu.** Analysis 3's layouts, built by its own code (`stage3_sensor_sweep.station_nodes`, imported unchanged): n
stations per girder line at x = L(1 − k/n), with n ∈ {1, 2, 3, 4, 5, 6, 8, 10, 12}. The front beam is always measured
and the hinge line never. Two families: `outer` (two outer girders, 2n sensors) and `all` (every girder, Ng·n sensors).
**`dense`** (every node measured) is one more entry. Entries that resolve to the same node set as an earlier entry are
dropped. That happens only at Ng = 2, where `all` = `outer`, so the menu has 10 entries at Ng = 2 and 19 otherwise.
Every layout could be built (no two stations snapped to one node) in a dry run over 50 structures and in the pilot.
Sensors per graph: 2–60, which is 3.5–56 % of the nodes.

**Draw.** For each structure, `default_rng(SeedSequence([20261320, idx])).choice(len(menu), 4, replace=False)`. Pool k
holds the k-th draw, so each structure gets four different layouts, uniform over the menu. Every structure of the
N 2000 union is written to all four pools, whatever its train/val role. The data therefore do not depend on the
split file. Seed 20261320 is registered in DATA.md.

**Why uniform over analysis 3's levels.** The matched comparison is scored on exactly these layouts, so training on
them answers the reviewer's question as asked. A dense input is drawn for about 5 % of presentations per epoch (10 % at
Ng = 2). That keeps the full-sensor end of the comparison inside the training distribution at little cost.

**Real bridges.** The real layouts have 14–16 sensors on both edges at about 7–8 irregular stations (x/L ≈ 0.2–1.0,
denser near the front beam). That is closest to `outer` with n = 8 (16 sensors), inside the training range but not
on its grid. For both networks the bridges test an unseen layout geometry.

## Masked inputs

These are analysis 3's inputs, bit for bit. The record is re-simulated from `params_json` with the structure's own seed
(`h_common.resimulate_payload`). Then:

1. Welch PSD at the sensors, propagated by the clamped harmonic extension (50 iterations, FE graph), then row-normalised
   and cut to 400 bins.
2. The bandpassed time series is propagated the same way, and the complex coherency is computed on every edge.

This is E14 stage 2's `propagated_inputs`, extended to also return the row scale and the 8-d CPSD arrays, so that no
excitation-dependent key in a masked sample keeps its dense value. Orientation is computed from `edge_attr_geom` when the
sample is loaded. It is never propagated. `dense` entries copy the stored T13 arrays byte for byte. Each sample is the
T13 sample with `h_common.EXC_KEYS` replaced and five keys added (`mask_layout`, `mask_family`, `mask_n_per_line`,
`mask_sensor_nodes`, `mask_pool`).

## Validation and checkpoints

`fr_train` reads the validation files from `pools[0]`. Validation is therefore one fixed masked draw per validation
structure, from the training distribution, and it is the same for every epoch and every seed. WP-A's three checkpoints
(best total, best shape, last) are saved. The reported checkpoint follows the same rule as the main network, chosen on
validation. For the record, both networks should also be scored after training on the validation structures with dense
inputs and with every layout. That is inference only.

## Mask indicator: none by default

Node inputs stay 400-d. The checkpoint format, the evaluation code and the field inputs are then identical for both
networks, and the comparison is matched in the inputs it sees.

**What is lost:** the network cannot tell a measured node from a propagated one. It cannot learn to trust measured rows
more, and it cannot learn that propagated rows (convex mixtures of the sensor PSDs) and propagated edges (coherency
near 1 between two propagated nodes) carry less information. It can partly infer this anyway, because propagated rows
are smoother.

EC-30 also names *"a sparse-input model with a missingness mask"*. If wanted, that is a second arm needing **no new
data**: every sample stores `mask_sensor_nodes`. It needs one library change (WP-A's file): a node-feature mode such as
`psd_mask` that appends a 0/1 column (401-d; 1 everywhere for dense samples). It costs one more 3-seed training. The
dense network cannot take that input, so the comparison would be mask arm vs mask + indicator.

## The matched comparison

| what | networks | inputs |
|---|---|---|
| synthetic | main (dense) vs mask arm, 3 seeds each, the reported checkpoint | WP-D's `d_sparse.py` on the same test structures and records (the unseen in-range set, 125 per Ng, and `paper_varexc`): `full`, `zeros`, and `outer`/`all` × n ∈ LEVELS, built by the same E14 operator; the pilot checks that the mask arm's training inputs equal it (max diff 0.0) |
| real bridges | the same 6 networks | `data/field_inputs_v2`, the nine bridges, zero-shot |

Report MAC per mode and frequency error against the number of sensors per family. Give the paired difference per
structure (mask − dense) with bootstrap CIs over structures, and the mean ± sd over seeds. The operator ceiling is a
reference line. Store per-node predictions, as in every T25 evaluation. `d_sparse.py --nets` takes both network
families, so no new evaluation code is needed.

## Training job and cost

`d_mask_train.job_specs()`: `t25_mask_N2000_s{123,124,125}` (or `t25_mask_v2_*`). This is the main network's
`fr_train.Job` with `pools = data/T25_mask/pool{0..3}/samples`, the `splits_v2` N2000 lists, 5000 epochs, 2 threads,
and the per-epoch draw `EPOCH_SEED` 20261130 (records.py). Launch: `d_train.py --launch mask`.

- **Training.** T17 (N 2000, four pools, `cpsd_full_orient`, 2 threads, three at once) took 9,345–10,489 s per
  1000 epochs, about 9.3–10.5 s per epoch. 5000 epochs is therefore **about 13–15 h per run, and 13–15 h wall for the
  3 seeds at once** (about 42 run-hours, 6 cores). Memory matches T17: about 7 GB resident / 9.4 GB committed per run.
  Three at once take the whole rule-5 budget, so the arm cannot overlap the main network's or the large sweep's
  training.
- **Cheaper alternative.** Run 1000 epochs (about 3 h wall for 3 seeds) and compare with the sweep's separate N = 2000
  network (1000 epochs, same roles). I recommend 5000 epochs against the main network, because analysis 3 in the paper
  uses the main network, with a short mock first, as for every T25 run.
- **Data.** 8000 samples, 11.5 GB, about 6 worker-CPU-hours. That is 1.0 h wall on 6 workers in the ideal case and
  about 1.5–2 h at the pilot's throughput (with the full run's lighter E14 check).

## Pilot (20 structures, 5 per Ng, `data/T25_mask_pilot`, 110 MB)

`pilot_gates.json`, `pilot_samples.csv`, `pilot_load_check.json`. All gates passed.

- Dense reproduction (re-simulated vs stored T13): x_psd 4.5e-9, coherency 1.2e-7, CPSD8 6.0e-8, row-scale relative
  2.0e-9, labels 1.1e-9 Hz / 7.6e-10 (all ≤ 1e-5). Graph and edges are equal.
- Every non-excitation key (labels, graph, parameters) is byte-identical to T13 in all 80 samples. The key set is T13's
  plus the five `mask_*` keys.
- x is (n, 400) and the coherency is (E, 800). Every value is finite, the row max is exactly 1, |edge| ≤ 1.0 and no
  node is unreached.
- Sensor rows vs the dense rows: ≤ 9.0e-8. `dense` entries equal T13 exactly. Sparse inputs differ from the dense ones
  (median max diff 1.0).
- E14 identity: all 75 sparse layouts equal `stage2_n10000_layouts.propagated_inputs` exactly (0.0).
- Loading: `records.build_variant_set(Phase2AEdgeDataset, cpsd_full_orient)` over the four pools gives node dim 400 and
  edge dim 802. Frequency labels, graphs, node labels and ids, and the orientation columns equal the T13 dataset in
  every pool. One `EpochLoader` epoch (2 batches, 20 graphs) is finite.
- Time per structure: re-simulation 4.2 s. Each sparse layout takes 0.85 / 1.34 / 1.99 / 2.71 s at Ng 2 / 3 / 4 / 5.
  The worker time per structure is 6.0 / 8.2 / 12.4 / 16.9 s. Disk per sample is 0.88 / 1.25 / 1.58 / 2.02 MB.

## Open decisions (user)

1. Keep `dense` in the menu (about 5 % of presentations) or train on sparse inputs only.
2. Uniform over n, or weighted toward field-like counts (14–16 sensors)? Add jittered/irregular layouts so that the
   real bridges' layout geometry is covered? Either one changes the "same layouts as analysis 3" framing.
3. Add the missingness-indicator arm (EC-30 names it)? It needs no new data, only a 401-d node mode in the library and
   one more 3-seed training.
4. 5000 epochs (matched to the main network, 13–15 h) or 1000 (matched to the sweep's N = 2000 point, about 3 h).
5. Checkpoint rule on masked validation (as designed), or on the mean of masked and dense validation.
