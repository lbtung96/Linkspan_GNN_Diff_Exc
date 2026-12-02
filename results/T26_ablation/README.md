# T26 - which GNN model, which edge input, and why some runs do not identify torsion

Asked 2026-12-01. The archived paper chose EdgeGATConv with coherency edges (MAC 0.866) on the shared-record
pipeline. T26 asks the same questions again on the current pipeline (one own excitation record per structure,
v2 labels, sign-invariant loss, best-validation checkpoint):

1. Which model, which edge input, and which combination is best?
2. Why do some training runs not identify the torsion modes, and is that a small-N effect?

**Rules.**
- A run that does not identify torsion (validation T1 or T2 MAC < 0.8) is a result. It is counted, shown, and
  kept in every mean; no seed is excluded or replaced.
- Choices are made on validation and `paper_varexc`. T24 in-range is an ordinary test set here; it was scored
  sealed on 2026-11-28.
- The new sealed set `data/T26_sealed_in` (`results/T26_sealed/`) has not been opened.

## Design

| part | runs | what |
|---|---|---|
| grid | 48 (30 new + 18 reused T25) | {EdgeGATConv, GraphSAGE} x 8 edge inputs, N = 2000, 1000 epochs, seeds 123-125 (split draws 0-2) |
| N test | 45 (21 new + 24 reused T25) | GraphSAGE orientation, GraphSAGE coherency + orientation, EdgeGATConv orientation x N 400 / 1000 / 2000 x seeds 123-127; EdgeGATConv coherency + orientation is the T25 sweep |
| seed vs split | 9 (8 new + 1 reused) | EdgeGATConv coherency + orientation, N = 600: split draw 0 x seeds 123-127, and seed 123 x draws 0-4 |

**Edge inputs:**
- none: a zero vector
- orientation: cos and sin of the edge angle (2-d)
- coherency: complex, Re/Im interleaved (800-d)
- real part of the coherency (400-d)
- magnitude of the coherency (400-d)
- each coherency variant + orientation (802 / 402 / 402-d)

GraphSAGE turns each edge vector into one weight on its messages; EdgeGATConv uses the whole vector in attention
and messages.

**Where each part trained:**
- The grid trained on the desktop NTNU01219 (i9-11900F).
- The N test and seed vs split trained on the laptop (i7-13700H).
- Both machines use torch 2.3.0+cpu, dgl 2.2.1, 2 threads per run.
- Run lists, job names and reuse rules are in `pipeline/d_common.py` (`t26_jobs`, `t26_run_of`).

## 1. Model x edge input (N = 2000)

Mean over seeds 123-125. Columns:
- the three synthetic sets: validation, T24 in-range, `paper_varexc`;
- the nine real bridges: (a) simulated, every FE node vs FE target; (b) sensors + propagation vs FE target;
  (c) measured, zero-shot vs SSI;
- the number of seeds that identify torsion.

| model | edge input | val | T24 in | paper_varexc | real (a) | real (b) | real (c) | torsion identified |
|---|---|---|---|---|---|---|---|---|
| EdgeGATConv | none | 0.471 | 0.470 | 0.469 | 0.422 | 0.337 | 0.305 | 0/3 |
| EdgeGATConv | orientation | 0.963 | 0.961 | 0.961 | 0.871 | 0.683 | **0.547** | 3/3 |
| EdgeGATConv | coherency | 0.698 | 0.697 | 0.698 | 0.627 | 0.502 | 0.330 | 0/3 |
| EdgeGATConv | real | 0.494 | 0.494 | 0.496 | 0.468 | 0.387 | 0.303 | 0/3 |
| EdgeGATConv | magnitude | 0.470 | 0.470 | 0.470 | 0.415 | 0.337 | 0.299 | 0/3 |
| EdgeGATConv | coherency + orient. | 0.969 | 0.969 | 0.969 | **0.896** | **0.719** | 0.533 | 3/3 |
| EdgeGATConv | real + orient. | 0.969 | 0.968 | 0.969 | 0.890 | 0.715 | 0.514 | 3/3 |
| EdgeGATConv | magnitude + orient. | 0.475 | 0.473 | 0.473 | 0.437 | 0.357 | 0.300 | 0/3 |
| GraphSAGE | none | 0.537 | 0.538 | 0.537 | 0.469 | 0.362 | 0.279 | 0/3 |
| GraphSAGE | orientation | **0.972** | **0.972** | **0.969** | 0.852 | 0.498 | 0.307 | 3/3 |
| GraphSAGE | coherency | 0.686 | 0.689 | 0.681 | 0.584 | 0.347 | 0.274 | 0/3 |
| GraphSAGE | real | 0.559 | 0.555 | 0.554 | 0.479 | 0.354 | 0.262 | 0/3 |
| GraphSAGE | magnitude | 0.548 | 0.543 | 0.546 | 0.474 | 0.363 | 0.286 | 0/3 |
| GraphSAGE | coherency + orient. | 0.845 | 0.841 | 0.840 | 0.727 | 0.340 | 0.271 | 2/3 |
| GraphSAGE | real + orient. | 0.852 | 0.851 | 0.848 | 0.741 | 0.352 | 0.287 | 2/3 |
| GraphSAGE | magnitude + orient. | 0.971 | 0.969 | 0.968 | 0.866 | 0.467 | 0.324 | 3/3 |

What the table shows:
- **No combination identifies torsion without orientation.** Full coherency alone reaches T1/T2 ≈ 0.45 with both
  models; real part or magnitude alone stays near zero.
- **On synthetic structures, the best five cells are within 0.01:** GraphSAGE orientation 0.972, GraphSAGE
  magnitude + orientation 0.971, EdgeGATConv coherency + orientation 0.969, EdgeGATConv real + orientation 0.969,
  EdgeGATConv orientation 0.963. The three synthetic sets agree to within 0.005 in every cell.
- **On the real bridges, EdgeGATConv with orientation is ahead of every GraphSAGE cell:** (b) 0.68-0.72 against
  ≤ 0.50, and (c) 0.51-0.55 against ≤ 0.32. GraphSAGE's torsion does not carry over: its T1/T2 on (b) are ≤ 0.15/0.36.
- **Coherency on top of orientation (EdgeGATConv):** +0.025 on (a) and +0.036 on (b), -0.014 on (c). The (c)
  change is within the seed spread: coherency + orientation gives 0.505-0.571 per seed, orientation
  0.535-0.555. Its cost is torsion identification at small N (section 2).
- **The two models disagree on which coherency variants train.** EdgeGATConv with magnitude + orientation
  identifies torsion in no seed, here or at N = 600 / 1000. Its edge encoder is dead: 87-100 % of its first-layer
  ReLU units are inactive, `torsion/runs.csv`. GraphSAGE with magnitude + orientation identifies it in 3/3.

## 2. Torsion identification

**N test** (validation MAC, mean over seeds 123-127, torsion identified k/5):

| model, input | N = 400 | N = 1000 | N = 2000 |
|---|---|---|---|
| GraphSAGE, orientation | 0.914 (3/5) | 0.956 (5/5) | 0.972 (5/5) |
| GraphSAGE, coherency + orient. | 0.717 (2/5) | 0.848 (3/5) | 0.895 (4/5) |
| EdgeGATConv, orientation | 0.938 (5/5) | 0.952 (5/5) | 0.963 (5/5) |
| EdgeGATConv, coherency + orient. (T25 sweep) | 0.817 (2/5) | 0.960 (5/5) | 0.970 (5/5) |

- **The small-N hypothesis holds for EdgeGATConv with coherency + orientation.** Over the sweep's seeds 123-130,
  torsion is identified in 1/8 runs at N = 100 and 200, 4/8 at 400, 10/16 at 600 (sweep + seed vs split), 7/8 at
  800, and in every run from N = 1000.
- **It does not hold for GraphSAGE with coherency + orientation.** That combination misses torsion at every N,
  and not on the same seeds: s123 misses at N = 2000 but not at 1000, s124 the reverse.
- **Orientation alone identifies torsion at every N with both models.** The exception is GraphSAGE at N = 400,
  where two seeds end just under the rule (T1 0.77 and 0.79). Those runs did leave the plateau; they are partial,
  not plateau runs.

**Seed vs split** (EdgeGATConv coherency + orientation, N = 600; `torsion/seed_split.csv`):
- Split fixed (draw 0): 2 of 5 seeds identify torsion.
- Seed fixed (123): draws 1-3 identify it, draw 0 does not, and draw 4 is borderline (0.80 / 0.74).
- Seed 127 identifies it on its own draw 4 and misses on draw 0.

So the outcome belongs to the seed-split pair, not to a seed or a split alone.

**How it happens** (`torsion/escape_epochs.csv`, `asymmetry_assoc.csv`):
- **Two plateaus.** The validation shape loss either leaves the no-torsion plateau (P = 0.095) early in training
  or never does: escape threshold T = 0.0525, midway to the converged level 0.010.
- **Orientation alone escapes fast.** Median escape is at epoch 4-9 (EdgeGATConv) or 4-15 (GraphSAGE), at every N.
- **Coherency + orientation (EdgeGATConv) escapes later, and later at small N.** Median escape epochs: 11
  (N = 2000), 19 (1000), 26 (600), 41.5 (400).
- **At N >= 400, runs that have not escaped by then almost never do.** The only exception is one N = 600 run
  (epoch 54).
- **At N <= 200, five runs leave the plateau late (epochs 61-857) but still end below the rule.** That is a
  partial, data-limited regime, not a missed escape.
- **The transverse left/right edge cue is what the identified runs learned.** EdgeGATConv's left/right
  attention index correlates with min(T1, T2) MAC at Spearman ρ = 0.85 (131 runs). Its mean is 1.99 in identified
  runs and 0.26 in the others. In GraphSAGE, the share of edge-weight variance explained by edge direction gives
  ρ = 0.67.
- Reading: the 800 coherency inputs dilute the two orientation inputs in the first edge layer, so learning the
  left/right cue takes longer. More data makes it faster. When it is too slow, the run settles into the
  no-torsion plateau.

## Figures and tables

| file | content |
|---|---|
| `figures/fig_grid_<set>.*` | 2 x 8 panels, per-mode MAC per seed (val, T24_unseen_in, paper_varexc) |
| `figures/fig_grid_summary_<set>.*`, `grid_summary_<set>.csv` | heat maps: synthetic MAC, real bridges (a)/(b)/(c), runs not identifying torsion |
| `figures/fig_torsion_share.*` | torsion identified vs N; every model x input at N = 2000 |
| `figures/fig_torsion_curves.*`, `fig_torsion_asymmetry.*` | validation shape-loss curves with the escape threshold; left/right indices vs min(T1, T2) MAC |
| `torsion/` | per-run table (179 runs), identified shares, escape epochs, mechanism associations, seed vs split (`torsion/README.md`) |
| `score/<set>_t26grid`, `_t26n`, `_t26arch` | d_score tables: new grid runs; N test + seed vs split; the T25 arch runs on paper_varexc |
| `decomp_t26grid/` | real bridges for all 48 grid networks |
| `train/train_times.csv` | train times of the 71 T26 runs (desktop and laptop times are not comparable; see PROVENANCE) |

**Reproduce** (from the repository root):

```
python tools/run_stage.py pipeline/d_score.py --results T26 --split val --tag _t26grid --nets <30 grid runs>
python tools/run_stage.py pipeline/d_score.py --results T26 --test-set T24_unseen_in --tag _t26grid --nets <same>
python tools/run_stage.py pipeline/d_score.py --results T26 --test-set paper_varexc --tag _t26grid --nets <same>
python tools/run_stage.py pipeline/d_decomp.py --results T26 --tag _t26grid --nets <48 grid cells>
python tools/run_stage.py pipeline/t26_torsion.py
python tools/run_stage.py pipeline/t26_figures.py --torsion --decomp-dirs results/T26_ablation/decomp_t26grid
```

The `_t26n` and `_t26arch` scorings are the same commands, with the 41 `runs/T26` N-test and seed-vs-split runs and
the 15 `t25_arch_*` runs. Per-structure tables (`*/per_sample.csv.gz`) are local only; checksums are in
`LOCAL_TABLES.tsv`.

## Decisions and open points

The user decided on 2026-12-02:
- the paper's model x edge-input figure shows 2 models x 3 inputs (none, coherency, orientation);
- the paper leads with GraphSAGE + orientation, and uses EdgeGATConv for the real bridges;
- coherency stays, as a hypothesis tested (phase information) that orientation's left/right cue answers;
- N ≤ 200 is not a separate regime;
- the sealed T26 set stays unscored until the framing is settled.

The paper's open points (framing, which coherency column, the main network, the sealed scoring) are kept in
[`docs/PAPER_DECISIONS.md`](../../docs/PAPER_DECISIONS.md).
