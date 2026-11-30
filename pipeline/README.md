# pipeline/

Every stage runs from the repository root: `python tools/run_stage.py pipeline/<script> [args]`.
Scripts keep the archive's names: the prefix is the task (T5, T10–T25) that introduced them, and each task's
tables are in `results/<task folder>/` with its own README. `tools/reproduce.py --list` gives the exact order
and arguments in which they produced those tables.

## Shared modules

| module | role |
|---|---|
| `fr_common.py` | paths and constants (population design, LOOCV bridges, field sensor order, seeds) |
| `ec_common.py` | paths of the task folders (`data/`, `runs/ec/`, `results/`, `logs/`) |
| `fr_train.py` | the resumable trainer: `train(Job, pools=...)`; `Job.shape_loss`, `Job.node_feature_mode` |
| `records.py` | several excitation records per training structure, one drawn per epoch |
| `fr_edge_modes.py` | compatibility layer: the edge modes are library code now |
| `s0_generate_population.py` | the archived paper's generator wrapper (generator patches; T5 uses it) |
| `s4_indomain.py`, `s5_zeroshot.py`, `s6_decomposition.py` | scoring: synthetic test sets, real-bridge zero-shot, real-gap decomposition |
| `s5a_field_inputs.py` | builds `data/field_inputs_v2` (Phase P sensor order) from the raw recordings |
| `t_gates.py` | `same_history`: training histories compared number for number (its other functions belong to the archived T1 and import `t_edge_modes`, which is not here; nothing calls them) |

## Main chain: a record per structure

| task | prefix | what | results |
|---|---|---|---|
| T11 | `h_` | varied-excitation pilot (N = 600): re-simulation per structure, two arms | `T11_varied_excitation_pilot/` |
| T13 | `k_` | feasibility levers: 4 records per structure (per-epoch draw), 120 s, N = 2000 | `T13_feasibility/` |
| T16 | `p_` | sign-invariant loss; coherency + orientation (802-d); amplitude node input | `T16_sign_test/` |
| T17 | `q_` | the earlier main-network candidate (**superseded by T25's main network**): N = 2000, 1000 epochs, seeds 123–125 | `T17_scale_up/` |
| T18 | `r_` | excitation realism: nine FE twins under six excitations vs the field | `T18_excitation_realism/` |
| T19 | `u_` | the T17 networks' real-bridge gap: sparse sensing vs recordings | `T19_decomposition/` |
| T20 | `v_` | deck forcing + a fitted noise floor, retrained (**data removed 2026-11-25**: see below) | `T20_deck_forcing/` |
| T21 | `w_` | GraphSAGE screen: T16's design with the layer changed (N = 600, 400 epochs, one seed) | `T21_graphsage_screen/` |
| T22 | `y_` | excitation study (N = 600): colour, narrowband peak, spatial correlation, support measurement noise, record length. **Phase 1: data** (`y_common`, `y_fit_noise`, `y_prepare`: 2 training + 10 test sets in `data/T22`, ALPHA_s = 0.2); **Batch 1** (`y_train --gates / --launch`, `y_eval --gate`: 1 vs 4 records, `K1_vs_K4/`; its full batch-1 tables were written by the first version of `y_eval`). **Phase 2a** (`y_train --gates2 / --launch2`: T120, noise and mixed arms, 18 networks; `y_eval`: all 30 networks on 13 test sets and the real bridges, cross, training-side and robustness tables; `README.md` of the folder). **Phase 2b** (`y_fdd`: FDD on the T22 test records, T5's settings, gate = T5's rows reproduced; `y_deck`: the networks' deck-node MAC and per-mode frequency errors; `y_modal`: share of mode-peak height, FDD against the networks, MAC against share, coherency and frequency diagnostics of the noise arm, mixed-arm history) | `T22_excitation_study/` |
| T5 | `c_` | baselines: class template, FDD, frequency baselines; the fresh test set | `T5_fresh_test_baselines/` |

T20 data removed 2026-11-25 (21.8 GB; training on deck/walker excitation brought no benefit). Regenerate with
`python tools/run_stage.py pipeline/v_fit_noise.py`, then `pipeline/v_prepare.py --check`, then
`pipeline/v_prepare.py --run --workers 16` (≈86 min, 21.8 GB); seeds in DATA.md. Check with
`tools/verify_records.py --sets T20` (1e-5; not bit-identical, the FE re-solve reproduces to ~1e-7). Re-scoring
the synthetic T20 tables (`v_eval`) needs only `deck_test` / `walk_test`; retraining (`v_train`) needs pools p0–p3.

## Current pipeline: relabel, sealed sets, downstream (T23–T25)

All of these use `label_set="v2"` (T25 default), one own record per training structure, 2 torch threads.
Protocol and results: `results/T25_downstream/README.md`; mask-arm design: `results/T25_downstream/mask_arm/DESIGN.md`.

| task | prefix | what | results |
|---|---|---|---|
| T23 | `z_` | Ng = 2 balcony B2/T2 relabel against `ref_modes_Ng2_Balcony_v2.npz`, opt-in `label_set="v2"` (`label_sets.py`, data in `data/labels_v2`). `z_relabel.py --template / --run / --gates`, `z_gates_t23.py`, `z_trainer_check.py` (the trainer additions move no archived number), `z_common.py` | `T23_relabel_ng2/` |
| T24 | `z_` | two **sealed** unseen test sets, 500 structures each (in range / one parameter up to 25 % outside): `z_gen_unseen.py --run in\|out`, `--check` (`z_check_t24.py`). Never use them for a choice; scored once (2026-11-28) | `T24_unseen_test/` |
| T25 | `d_` | the paper's downstream analyses on this pipeline (stages below) | `T25_downstream/` |

T25 stages (each takes `--mock` for a tiny end-to-end run; seeds and data in DATA.md; networks in `runs/T25/<name>`):

| stage | what |
|---|---|
| `d_splits.py` | nested train/validation splits with fixed roles, `data/splits_v2` draw 0, per-seed draws 1–7 with `--draws` (EC-27) |
| `d_pool5000.py` | `--part gate / data / final`: own-record pool for N = 5000 (`data/T25_pool5000`) |
| `d_mask_prepare.py`, `d_mask_common.py`, `d_mask_train.py` | `--part data / load`: sparse sensor layouts with propagation (`data/T25_mask`); the two mask arms' job definitions (EC-30 / EC-41) |
| `d_train.py` | job registry and scheduler: `--list [--kind main sweep ec04 mask diag]`, `--launch <kinds> [--slots n]`, `--job <name>`, `--collect` |
| `d_score.py` | synthetic scoring: `--nets ...` or `--group sweep`, `--test-set paper_varexc \| T24_unseen_in \| T24_unseen_out`, `--split val`, `--ckpts` |
| `d_sparse.py` | accuracy against the number of measured sensors (EC-30), `--test-set` |
| `d_decomp.py` | the nine real bridges: simulated, sensors + propagation, measured (`--gate` checks T19's rows) |
| `d_finetune.py` | leave-one-bridge-out fine-tuning on the real bridges |
| `d_robust.py` | inference on the T22 excitation test sets |
| `d_figures.py` | the figures (`--which`), from the result tables |
| `d_ec18_admission.py`, `d_ec18_labelmac.py` | the population admission rule replayed; network error against label matching quality (EC-18) |
| `d_common.py`, `d_figstyle.py` | shared registry, paths, statistics; figure style |

Order: `d_splits`, `d_pool5000` (and `d_mask_prepare` for the mask arms), then `d_train --launch`, `d_train --collect`,
then the scorers. `d_score` and `d_decomp` rewrite their output folder, so pass every network at once (`ls runs/T25`).
Do not edit `d_common.py`, `d_train.py` or a library module while `d_train --launch` runs: each new training
subprocess imports the files on disk.

## History: findings about the archived paper's shared record

These re-run against the archive's paper networks (`runs/paper/`) and its shared-record features; they explain
why the new pipeline exists.

| task | prefix | finding | results |
|---|---|---|---|
| T5 | `c_` | the shared record (main network 0.934 → 0.377 on a new record) | `T5_fresh_test_baselines/` |
| T10 | `g_t10_` | GNN field inputs had loggers x40131 / x40133 interchanged (SSI correct) | `T10_channel_order/` |
| T12 | `x_` | plots of the shared support excitation | `T12_excitation_plots/` |
| T14 | `m_` | the record as a left/right label; the physical cue is the same under every record | `T14_input_anatomy/` |
| T15 | `n_` | mirroring the record assignment flips 100 % of the coherency networks' torsion | `T15_mirror_test/` |
