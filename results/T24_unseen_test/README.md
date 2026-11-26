# T24 — sealed unseen synthetic test sets (EC-15)

Written 2026-11-26 by `pipeline/z_gen_unseen.py` (`--pilot`, `--run in|out`, `--check`; checks in
`pipeline/z_check_t24.py`). Data: `data/T24_unseen_in/`, `data/T24_unseen_out/` (gitignored; `MANIFEST.tsv`
in each, DATA.md).

> **SEALED.** Both sets are scored **once**, after the training and evaluation protocol is frozen (epochs,
> seeds, checkpoint rule, label set). No network has been loaded or scored on them; `--check` verifies loading
> and records only. Do not use them for model selection, tuning or intermediate checks.

## What they are

| | `unseen_in` | `unseen_out` (inference only) |
|---|---|---|
| structures | 500 new, 125 per Ng 2–5 | 500 new, 125 per Ng 2–5 |
| parameters | training ranges (generator + s0 patches) | one key parameter per structure in a band up to 25 % of the range width beyond the low or high training bound; every other parameter in range |
| parameter seed | 20261300: `SeedSequence(20261300).spawn(4)`, one stream per Ng, gen.main's draw order | 20261302: `default_rng(SeedSequence([20261302, Ng, slot]))` per slot |
| records | `SeedSequence([20261301, idx])` | `SeedSequence([20261303, idx])` |
| files | `samples/t24in_<idx>_Ng<ng>_phase1_gnn.npz` | `samples/t24out_<idx>_Ng<ng>_phase1_gnn.npz` |

Both: production generator functions with the population's s0 patches (Ng ≥ 3 spacing up to 3000 mm, every
selected MAC ≥ 0.85); Ng = 2 balcony decks matched against `ref_modes_Ng2_Balcony_v2.npz` (T23), the others
against the production templates. Records follow `data/T13` / `data/T11/paper_varexc`: white uncorrelated
support acceleration, 60 s, all 15 FE modes, 1.5–20 Hz zero-phase bandpass, Welch PSD, 800-d coherency
(`assemble_phase1_sample_payload(bandpass=True)` with the seed passed explicitly to
`simulate_white_noise_from_modal_model`). Sample index: Ng 2 → 0–124, 3 → 125–249, 4 → 250–374, 5 → 375–499.
Extra keys per sample: `t24_set`, `excitation_seed_base`, `excitation_seed_index`, `t24_extrapolation_json`.
Labels are v2-native: `label_set` `"orig"` and `"v2"` read the same values.

In-range acceptance (candidates up to the last kept one, as gen.main would have drawn): Ng 2 0.68, Ng 3 0.86,
Ng 4 0.86, Ng 5 0.89; 53 of the 125 Ng = 2 decks have a balcony. Caveat: the population's Ng = 2 balcony decks
passed the MAC gate against the original template, these against v2, so the two Ng = 2 balcony
sub-populations were filtered by slightly different gates (s0 with v2 would accept 70 of the population's 444
rejected balcony decks; T23).

## Outside-range design

Key parameters (`OUT_PARAMS`): span L, girder spacing dy, Young's modulus E, vertical support stiffness kz,
non-structural mass, bottom-support position x_frac, balcony length. Slot s of an Ng extrapolates
`OUT_PARAMS[s % 7]` on side `(low, high)[(s // 7) % 2]`; the first accepted candidate of its stream is kept.
Bands (training → low band / high band):

| parameter | training | low band | high band |
|---|---|---|---|
| L (mm) | 14000–22000 | 12000–14000 | 22000–24000 |
| dy (mm), Ng 2 / 3 / 4–5 | 4000–4500 / 2250–3000 / 2000–3000 | 3875–4000 / 2062.5–2250 / 1750–2000 | 4500–4625 / 3000–3187.5 / 3000–3250 |
| E (N/mm²) | 160000–230000 | 142500–160000 | 230000–247500 |
| kz (kN/m) | 17500–22500 | 16250–17500 | 22500–23750 |
| non-structural mass (t) | 25–35 | 22.5–25 | 35–37.5 |
| bottom support x_frac | 0.55–0.70 | 0.5125–0.55 | 0.70–0.7375 |
| balcony length (mm; balcony forced on) | 2000–3000 | 1750–2000 | 3000–3250 |

For an extrapolated spacing the population's total-width rule 4500 ≤ (Ng−1)·dy ≤ 12000 is not applied (the
spacing is the extrapolated quantity); all other structural rules and gates are the population's. Shares
(`extrapolation_shares.csv`): 36 structures (7.2 %) per parameter and side, except balcony length high (32);
mean distance beyond the bound 0.10–0.14 of the range width (max 0.20–0.25), except bottom x_frac high (0.065):
acceptance there is 12 % (38 of 310 candidates), so the accepted ones sit near the bound. Acceptance by
parameter/side 0.12–1.0 (`checks.json` → `candidates`); L high 0.52, all others ≥ 0.74.

## Checks (`checks.json`, both sets pass)

| check | in | out |
|---|---|---|
| 500 files, 125 per Ng, MANIFEST matches | yes | yes |
| loading (EdgeGAT dataset): node 400-d, edge 800-d / 802-d with orientation; labels orig = v2 | yes | yes |
| labels: y_freq = matched freq (float32), abs = \|signed\|, MAC ≥ 0.85 (min 0.8504 / 0.8502), templates as designed, cell test 500 / 500 | yes | yes |
| T2 above B2 | 500 / 500 | 500 / 500 |
| 12 records re-simulated through `h_common.resimulate_payload` (the T13 path), max abs diff | 1.5e-7 or less (x_psd 7e-9, coherency 6e-8) | 1.5e-7 (coherency), x_psd 3e-9 |
| no structure shared with the population, T5 fresh_test or the other set | yes | yes |
| parameters: in-set inside every range; out-set only the designated parameter outside, inside its band | yes | yes |

Run times (6 workers): in 658 s (pass 1 32 s), out 735 s (pass 1 95 s); check 158 s.

## Ng = 6 feasibility (not generated)

`pilot_ng6.json`: 40 candidates from the population's sampler at Ng = 6 (spacing 2000–2400 mm by the width
rule), `ref_modes_Ng6.npz`, same gates: 35 accepted (0.875), minimum selected MAC median 0.960 (lowest 0.866),
cell test passes in all 35. Feasible; no Ng = 6 data were written.
