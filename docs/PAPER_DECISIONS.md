# Decisions for the new paper (own-record pipeline)

The user's decisions for the paper written on this repository's pipeline, and every point still open. Add a
dated line when something is decided, and move it from "Open" to "Decided".

Numbers: `results/T26_ablation/README.md` (model x edge input, torsion identification) and
`results/T25_downstream/README.md` (main network and downstream analyses).

## Decided

| date | decision | evidence |
|---|---|---|
| 2026-11-24 to 27 | Protocol: one own excitation record per training structure; v2 labels; sign-invariant shape loss + 0.25 x frequency MSE; checkpoint = best total validation loss | T22, T23, T25 (`CLAUDE.md`) |
| 2026-12-01 | A run that does not identify the torsion modes (validation T1 or T2 MAC < 0.8) is a result. Report the mean over all seeds, show every seed, count them; never exclude or replace a seed | T26 |
| 2026-12-01 | T24 is an ordinary test set. Choices are made on validation + `paper_varexc`. The new sealed set `data/T26_sealed_in` is scored once, after the recommended configuration is fixed | `results/T26_sealed/` |
| 2026-12-02 | Model x edge-input figure: 2 models (EdgeGATConv, GraphSAGE) x 3 edge inputs (none, coherency, orientation) | T26 grid |
| 2026-12-02 | Lead with **GraphSAGE + orientation**; use **EdgeGATConv** for the real bridges | Synthetic: GraphSAGE orientation 0.972 vs EdgeGATConv coherency + orientation 0.969. Real bridges (b): EdgeGATConv with orientation 0.68-0.72 vs GraphSAGE <= 0.50 |
| 2026-12-02 | Coherency stays, as a hypothesis tested. It carries phase information, which was first thought to identify torsion; the results show that orientation, the left/right cue, is the key | Coherency alone: torsion identified 0/3 (T1/T2 about 0.45); every input with orientation identifies it in at least 2 of 3 seeds, except EdgeGATConv magnitude + orientation (0/3); attention left/right index vs min(T1, T2) MAC, Spearman 0.85 |
| 2026-12-02 | N <= 200 is not reported as a separate regime | T26 N test, T25 sweep |
| 2026-12-02 | The sealed T26 set stays unscored until the framing is settled | - |

## Open

1. **The framing of the paper.** The user is working it out in a separate chat. On record:
   - the story so far: Jian et al. (GraphSAGE, node features only, absolute mode shapes) → edge features for
     signed mode shapes; GraphSAGE + orientation leads, EdgeGATConv is the real-bridge model;
   - torsion identification as a finding of its own. On 2026-12-01 the user began "Another direction to write in
     the paper is the tor…" and did not finish the sentence.
2. **What the "coherency" column is.** Validation MAC at N = 2000, seeds 123-125:

   | option | EdgeGATConv | GraphSAGE | torsion identified |
   |---|---|---|---|
   | 800-d coherency alone (tests the phase hypothesis directly) | 0.698 | 0.686 | 0/3 in both |
   | 802-d coherency + orientation (the T25 main network's input) | 0.969 | 0.845 | 3/3 and 2/3 |

   The paper may show either or both.
3. **Which EdgeGATConv input for the real-bridge results.**
   - Orientation: (a) 0.871 / (b) 0.683 / (c) 0.547.
   - Coherency + orientation: 0.896 / 0.719 / 0.533.
   - (a) simulated, every FE node vs FE target; (b) sensors + propagation vs FE target; (c) measured, zero-shot
     vs SSI. The (c) difference is within the seed spread.
4. **Which network is "the main network", and whether the T25 downstream analyses are kept or redone.**
   - The sweep, sparse measurement, sensor-mask arms, real-bridge decomposition and fine-tuning, robustness and
     EC-18 were all run on EdgeGATConv with coherency + orientation (802-d).
   - If GraphSAGE + orientation leads, the paper needs either a reason why those analyses stay on EdgeGATConv, or
     the analyses redone for GraphSAGE where the story needs them.
5. **The recommended configuration or configurations for the sealed T26 set**, and when to score it (once).
6. **Which sets and measures the paper shows:**
   - synthetic: validation / T24 in-range / `paper_varexc` (within 0.005 of each other in T26);
   - real bridges (a) / (b) / (c);
   - fine-tuned results.
7. **Where torsion identification goes.** The rule is decided (mean over all seeds plus the count). Still open:
   whether the N test (400 / 1000 / 2000), the seed-vs-split result and the escape-epoch mechanism go in the paper
   or the supplementary material.
8. **Carried over (`CLAUDE.md`).**
   - The population was admitted with the original Ng = 2 balcony template. The relabel is label-only; the v2
     template would admit 70 of the 444 rejected decks (EC-18).
   - The sealed sets' Ng = 2 balcony decks were filtered by v2 (T24 README).
9. **Checkpoint rule.** Best total validation loss is decided. A shape-only rule stays a possible alternative,
   because the frequency head overfits (one orientation run picked epoch 92). Revisit only if the user asks.
