# AGENTS.md

Instructions for any AI agent answering questions about this repository. [CLAUDE.md](CLAUDE.md) is the
authoritative rulebook and applies here in full; read it first. Claude reads CLAUDE.md directly; this file exists
for agents that look for AGENTS.md.

## Reading order

1. [README.md](README.md): what the repository is and the current pipeline.
2. [CLAUDE.md](CLAUDE.md): hard rules, protocol, things that are easy to get wrong.
3. [docs/PAPER_DECISIONS.md](docs/PAPER_DECISIONS.md): the user's current decisions and every open point.
4. [pipeline/README.md](pipeline/README.md): the task map (stages per T-number).
5. `results/<task>/README.md`: the task's results and caveats.
6. As needed: [PROVENANCE.md](PROVENANCE.md) (what reproduces), [DATA.md](DATA.md) (data sets and the seed
   registry), `manifest/` (`A_root.md` overview, `B_final_results_for_paper.md`, `C_experiments.md`,
   `D_ec_comments.md`, `E_remote_desktop_2026-12-01.md`).

## Answering

- Cite the file path (and line or table) for every number or claim.
- Prefer the newest dated statement, and say its date.
- Say "not found in the repo" rather than guess.
- Keep T-numbers and label sets (`orig` vs `v2`) straight, as CLAUDE.md explains.
- `docs/history/` and `results/paper/` are history, not the current pipeline.

## Local-only files

`data/`, `runs/`, `logs/`, `field_measurements_raw/`, `SSI_modal_infor/`, `phase3_real_graphs/` and the
per-structure tables (`per_sample*.csv.gz`, `preds/`; checksums in each folder's `LOCAL_TABLES.tsv`) are
gitignored. They exist only on the user's laptop, and ripgrep skips them by default. Read them by path, or search
with `rg --no-ignore`. A cloud copy of the repository (GitHub) does not have them.

## Questions are read-only

- Run no pipeline stage or tool, train nothing, and write, commit or push nothing, unless the user asks
  explicitly.
- The sealed set `data/T26_sealed_in` must not be opened (CLAUDE.md).
