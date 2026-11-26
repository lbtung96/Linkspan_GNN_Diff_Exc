"""T25 - the downstream figures, drawn from the result tables (and the stored per-node predictions) of the d_* stages.

    python tools/run_stage.py pipeline/d_figures.py [--which loss perf sweep ec04 sparse layouts decomp finetune robust]
    python tools/run_stage.py pipeline/d_figures.py --mock                 # on results/T25_downstream/_mock, into _mock/figures

PNG (300 dpi; the loss curves 600) and PDF into results/T25_downstream/figures/.  Style, panels and palette are the previous paper's
(pipeline/d_figstyle.py, ported from experiments/E2_training_distribution/figures).  A figure whose tables are missing is skipped.

  loss      the main network's total loss, training loss by term, validation loss by term (the old fig1c, one row)
  perf      MAC per mode (box + every structure) and predicted vs true frequency with the +-10 % band, one network / checkpoint
  sweep     MAC per mode and frequency MAE (95 % structure bootstrap band; seed SD as error bars) against N, main network marked
  ec04      MAC per mode and frequency MAE for the four edge inputs of EC-04 at N = 600
  sparse    mean MAC and frequency error against the number of measured nodes, outer girders vs every girder, full / zeros references
  layouts   the measured nodes of each layout on one test deck (E14 stage-3 station rule)
  decomp    simulated -> measured: (a) ceiling vs FE, (b) sensors + propagation vs FE, (c) measured vs SSI; boxes and frequency scatters
  finetune  zero-shot vs fine-tuned MAC vs SSI and frequency; per-bridge paired changes per variant
  robust    change of MAC / frequency MAE against the white 60 s reference, per excitation condition

Where the inputs are: results/T25_downstream/{score/<set>, sparse/<set>, decomp, finetune, robust}; networks' histories in runs/T25.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_figstyle as F  # noqa: E402

plt = F.plt
M = F.MODE_NAMES


def _fig_dir() -> Path:
    return D.out_dir("figures")


def _per_sample(score_dir: Path, run: str | None, ckpt: str, group: str | None = None) -> list[dict]:
    rows = D.read_csv(score_dir / "per_sample.csv.gz")
    return [r for r in rows if r["ckpt"] == ckpt and ((run and r["run"] == run) or (group and r["group"] == group))]


# ---------------------------------------------------------------------------------------------- loss
def fig_loss(run_dir: Path, stem: str = "fig_loss_curves") -> None:
    if not (run_dir / "training_history.csv").exists():
        return print(f"skip {stem}: no history in {run_dir}")
    h = F.load_history(run_dir)
    mark = {}
    sj = run_dir / "run_summary.json"
    if sj.exists():
        import json
        mark = {"best": json.loads(sj.read_text(encoding="utf-8"))["best_epoch"]}
    with F.default_style():
        F.loss_curves(h, _fig_dir(), stem, mark)


# ---------------------------------------------------------------------------------------------- perf
def fig_perf(score_dir: Path, run: str, ckpt: str = "best_model", stem: str = "fig_performance") -> None:
    rr = _per_sample(score_dir, run, ckpt)
    if not rr:
        return print(f"skip {stem}: no rows for {run} {ckpt} in {score_dir}")
    mac = {m: D.num(rr, f"mac_{m}") for m in M}
    freqs = {m: (D.num(rr, f"freq_true_{m}_hz"), D.num(rr, f"freq_pred_{m}_hz")) for m in M}
    limit = float(np.ceil(max(float(np.max(v)) for p in freqs.values() for v in p) * 1.08))
    mu = float(np.mean([mac[m].mean() for m in M]))
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.9))
        F.mac_panel(a, mac, f"mean MAC {mu:.3f}   n = {len(rr)}")
        F.freq_panel(b, freqs, limit, legend=True)
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- sweep / ec04
def _n_of(group: str) -> int:
    return int(re.search(r"_N(\d+)", group).group(1))


def fig_sweep(score_dir: Path, groups: list[str], main_group: str | None, ckpt: str = "best_model",
              stem: str = "fig_sweep") -> None:
    gs = {r["group"]: r for r in D.read_csv(score_dir / "group_summary.csv") if r["ckpt"] == ckpt}
    st = {r["group"]: r for r in D.read_csv(score_dir / "seed_table.csv") if r["ckpt"] == ckpt}
    groups = sorted([g for g in groups if g in gs], key=_n_of)
    if len(groups) < 1:
        return print(f"skip {stem}: no sweep groups in {score_dir}")
    n = np.array([_n_of(g) for g in groups])
    summ = [r for r in D.read_csv(score_dir / "summary.csv") if r["ckpt"] == ckpt]
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        for m in M:
            y = np.array([float(gs[g][f"mac_{m}"]) for g in groups])
            e = np.array([float(st[g][f"mac_{m}_sd"]) if st[g][f"mac_{m}_sd"] not in ("", "nan") else 0.0 for g in groups])
            a.errorbar(n, y, yerr=np.nan_to_num(e), color=F.MODE_COLORS[m], marker=F.MODE_MARKERS[m], ms=5, lw=1.4, capsize=2, label=m)
        a.axhline(0.9, color=F.AXIS_COLOR, lw=0.8)
        a.set_xscale("log"); a.set_xticks(n); a.set_xticklabels([str(v) for v in n], rotation=45)
        a.set_xlabel("population size N (structures)"); a.set_ylabel("MAC vs FE target")
        a.set_title("Mode shapes (bars: SD over seeds)", loc="left", fontsize=10); a.set_ylim(top=1.0)
        y = np.array([float(gs[g]["freq_mae_hz"]) for g in groups])
        lo = np.array([float(gs[g]["freq_mae_hz_lo"]) for g in groups]); hi = np.array([float(gs[g]["freq_mae_hz_hi"]) for g in groups])
        b.fill_between(n, lo, hi, color=F.S1, alpha=0.15, lw=0)
        b.plot(n, y, color=F.S1, marker="o", lw=1.4)
        for g in groups:                                                       # each seed's own value
            v = [float(r["freq_mae_hz"]) for r in summ if r["group"] == g]
            b.scatter([_n_of(g)] * len(v), v, s=8, color=F.AXIS_COLOR, alpha=0.6, zorder=4)
        b.set_xscale("log"); b.set_xticks(n); b.set_xticklabels([str(v) for v in n], rotation=45)
        b.set_ylim(bottom=0); b.set_xlabel("population size N (structures)"); b.set_ylabel("frequency MAE (Hz)")
        b.set_title("Frequencies (band: 95 % bootstrap over structures; dots: seeds)", loc="left", fontsize=10)
        if main_group and main_group in gs:
            nm = _n_of(main_group)
            for m in M:
                a.scatter([nm], [float(gs[main_group][f"mac_{m}"])], marker="*", s=150, color=F.MODE_COLORS[m], edgecolor="black",
                          linewidths=0.8, zorder=6)
            b.scatter([nm], [float(gs[main_group]["freq_mae_hz"])], marker="*", s=150, color=F.S1, edgecolor="black", linewidths=0.8, zorder=6)
            a.annotate("main network", (nm, 0.6), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8)
        a.legend(loc="lower right", ncol=4, fontsize=8, frameon=True)
        F.save(fig, _fig_dir(), stem)


def fig_ec04(score_dir: Path, arms: dict[str, str], ckpt: str = "best_model", stem: str = "fig_ec04_edge_inputs") -> None:
    """arms: label -> group name (full / real / magnitude / orientation)."""
    gs = {r["group"]: r for r in D.read_csv(score_dir / "group_summary.csv") if r["ckpt"] == ckpt}
    st = {r["group"]: r for r in D.read_csv(score_dir / "seed_table.csv") if r["ckpt"] == ckpt}
    arms = {k: v for k, v in arms.items() if v in gs}
    if not arms:
        return print(f"skip {stem}: no groups")
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        w = 0.8 / len(arms)
        for i, (lab, g) in enumerate(arms.items()):
            x = np.arange(len(M)) + (i - (len(arms) - 1) / 2) * w
            y = [float(gs[g][f"mac_{m}"]) for m in M]
            lo = [float(gs[g][f"mac_{m}_lo"]) for m in M]; hi = [float(gs[g][f"mac_{m}_hi"]) for m in M]
            a.bar(x, y, w * 0.92, color=cols[i % 4], label=lab, yerr=[np.array(y) - lo, np.array(hi) - y], capsize=1.5, ecolor="black")
            b.bar([i], [float(gs[g]["freq_mae_hz"])], 0.7, color=cols[i % 4],
                  yerr=[[float(gs[g]["freq_mae_hz"]) - float(gs[g]["freq_mae_hz_lo"])], [float(gs[g]["freq_mae_hz_hi"]) - float(gs[g]["freq_mae_hz"])]],
                  capsize=2, ecolor="black")
        a.set_xticks(range(len(M))); a.set_xticklabels(M); a.set_ylim(0, 1.0); a.set_ylabel("MAC vs FE target")
        a.set_title("Mode shapes (bars: 95 % bootstrap)", loc="left", fontsize=10); a.legend(fontsize=7, loc="lower left")
        b.set_xticks(range(len(arms))); b.set_xticklabels(list(arms), rotation=20, fontsize=8); b.set_ylabel("frequency MAE (Hz)")
        b.set_title("Frequencies", loc="left", fontsize=10)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- sparse
def fig_sparse(sparse_dir: Path, group: str, stem: str = "fig_sparse") -> None:
    rows = [r for r in D.read_csv(sparse_dir / "group_summary.csv") if r["group"] == group]
    if not rows:
        return print(f"skip {stem}: group {group} not in {sparse_dir}")
    full = next(r for r in rows if r["variant"] == "full"); zero = next(r for r in rows if r["variant"] == "zeros")
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
        for fam, c, mk, lab in (("outer", F.S1, "o", "outer girders only"), ("all", F.S2, "s", "every girder")):
            rr = sorted([r for r in rows if r["family"] == fam], key=lambda r: int(r["level"][1:]))
            if not rr:
                continue
            x = [float(r["n_sensors_mean"]) for r in rr]
            for ax, col in ((a, "mac_mean"), (b, "freq_mae_hz")):
                y = np.array([float(r[col]) for r in rr])
                lo = np.array([float(r[f"{col}_lo"]) for r in rr]); hi = np.array([float(r[f"{col}_hi"]) for r in rr])
                ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
                ax.plot(x, y, color=c, marker=mk, ms=5, lw=1.5, label=lab)
        for ax, col, txt in ((a, "mac_mean", "every node measured"), (a, "mac_mean", "nothing measured"), (b, "freq_mae_hz", "every node measured")):
            yv = float((full if txt.startswith("every") else zero)[col])
            ax.axhline(yv, color=F.AXIS_COLOR, lw=0.9)
            ax.annotate(txt, (ax.get_xlim()[1], yv), xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=7.5, color=F.AXIS_COLOR)
        a.set_ylim(0, 1); a.set_xlabel("measured nodes (mean over test structures)"); a.set_ylabel("mean MAC")
        a.set_title("Mode shapes", loc="left", fontsize=10); a.legend(loc="lower right", fontsize=8)
        b.set_ylim(bottom=0); b.set_xlabel("measured nodes (mean over test structures)"); b.set_ylabel("mean |frequency error| (Hz)")
        b.set_title("Natural frequencies", loc="left", fontsize=10)
        F.save(fig, _fig_dir(), stem)


def fig_layouts(sparse_dir: Path, test_set: str, levels: list[int], stem: str = "fig_sparse_layouts", shown: int = 3) -> None:
    """The nodes each layout measures on one test deck: a four-girder deck without balcony, Nx 20, span nearest the median."""
    import json
    from matplotlib.collections import LineCollection
    sys.path[:0] = [str(D.REPO), str(D.REPO / "experiments" / "E14_corner_sensors")]
    import stage3_sensor_sweep as S3
    from generate_population_dataset_modes4 import _parse_params_json
    files = D.test_files(test_set)
    info = {}
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            p = json.loads(str(z["params_json"]))
            info[f] = (int(z["Ng"]), int(z["Nx"]), bool(p["balcony"]["enable"]), float(p["L_mm"]))
    pick = [k for k, v in info.items() if v[0] == 4 and v[1] == 20 and not v[2]] or [k for k, v in info.items() if v[0] == 4]
    lmed = float(np.median([v[3] for v in info.values()]))
    f = min(pick, key=lambda k: (abs(info[k][3] - lmed), k.name))
    with np.load(f, allow_pickle=True) as z:
        sampled = _parse_params_json(z)
        xy = np.asarray(z["coords_xy_mm"], float) / 1000.0
        ei = np.asarray(z["edge_index"])
    coords = xy * 1000.0
    levels = sorted(levels)[:shown]
    segs = [[xy[a], xy[b]] for a, b in sorted({tuple(sorted(e)) for e in ei.T.tolist()})]
    pad = 0.5
    u0, u1, v0, v1 = xy[:, 0].min() - pad, xy[:, 0].max() + pad, xy[:, 1].min() - pad, xy[:, 1].max() + pad
    ph = 1.8 * (v1 - v0) / (u1 - u0)
    with F.default_style(), plt.style.context("default"):
        fig, axes = plt.subplots(len(levels), 2, figsize=(4.6, 0.35 + len(levels) * (ph + 0.15)), squeeze=False)
        for r, lv in enumerate(levels):
            for c, (fam, head, col, mk) in enumerate((("outer", "Outer girders only", F.S1, "o"), ("all", "Every girder", F.S2, "s"))):
                ax = axes[r, c]
                ax.add_collection(LineCollection(segs, colors="#e1e0d9", linewidths=0.5, zorder=1))
                ax.scatter(xy[:, 0], xy[:, 1], s=4, facecolors="white", edgecolors="#898781", linewidths=0.4, zorder=2)
                on = S3.station_nodes(coords, sampled, lv, fam)
                ax.scatter(xy[on, 0], xy[on, 1], s=20 if fam == "outer" else 17, marker=mk, color=col, edgecolors="white", linewidths=0.4, zorder=3)
                ax.set_xlim(u0, u1); ax.set_ylim(v0, v1); ax.set_aspect("equal"); ax.axis("off")
                ax.text(1.0, 0.5, f" {on.size} of\n {xy.shape[0]}", transform=ax.transAxes, fontsize=7, va="center")
                if r == 0:
                    ax.set_title(head, fontsize=9, loc="left")
                if c == 0:
                    ax.text(-0.02, 0.5, f"n = {lv}", transform=ax.transAxes, ha="right", va="center", fontsize=8.5)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- decomp
def fig_decomp(decomp_dir: Path, stem: str = "fig_decomposition") -> None:
    rows = D.read_csv(decomp_dir / "panels.csv")
    if not rows:
        return print(f"skip {stem}: no panels.csv in {decomp_dir}")
    titles = {"a": "(a) Simulated, every FE node\nvs FE target", "b": "(b) Simulated, sensors + propagation\nvs FE target",
              "c": "(c) Measured, sensors + propagation\nvs SSI"}
    data = {}
    for p in "abc":
        rr = [r for r in rows if r["panel"] == p]
        key = {}
        for r in rr:                                          # mean over the networks (seeds) per bridge and mode
            key.setdefault((r["structure"], r["mode"]), []).append(r)
        data[p] = {k: (np.mean([float(x["mac"]) for x in v]), np.mean([float(x["pred_freq_hz"]) for x in v]), float(v[0]["ref_freq_hz"]))
                   for k, v in key.items()}
    limit = float(np.ceil(1.08 * max(max(v[1], v[2]) for d in data.values() for v in d.values())))
    with F.default_style(), plt.style.context("default"):
        fig, grid = plt.subplots(2, 3, figsize=(11.0, 7.6))
        for k, p in enumerate("abc"):
            mac = {m: np.array([v[0] for (s, mm), v in data[p].items() if mm == m]) for m in M}
            fr = {m: (np.array([v[2] for (s, mm), v in data[p].items() if mm == m]), np.array([v[1] for (s, mm), v in data[p].items() if mm == m])) for m in M}
            mu = float(np.mean([mac[m].mean() for m in M]))
            F.mac_panel(grid[0, k], mac, f"{titles[p]}\nmean MAC {mu:.3f}   n = {len(mac['B1'])}", ylabel="MAC" if k == 0 else "",
                        point_size=24, alpha=0.8)
            F.freq_panel(grid[1, k], fr, limit, legend=(k == 0), xlabel="Reference frequency (Hz)" + (" - FE target" if p != "c" else " - SSI"),
                         point_size=30, alpha=0.85)
            if k:
                grid[1, k].set_ylabel("")
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- finetune
def fig_finetune(ft_dir: Path, variant: str = "full", offset: int = 1, stem: str = "fig_finetune") -> None:
    rows = [r for r in D.read_csv(ft_dir / "finetune.csv") if r["variant"] == variant and int(r["val_offset"]) == offset]
    if not rows:
        return print(f"skip {stem}: no rows for {variant} offset {offset}")
    key = {}
    for r in rows:
        key.setdefault((r["held_out"], r["mode"]), []).append(r)
    agg = {k: {c: float(np.mean([float(x[c]) for x in v])) for c in ("mac_vs_ssi", "mac_vs_ssi_zeroshot", "pred_freq_hz", "pred_freq_zeroshot_hz", "ssi_freq_hz")}
           for k, v in key.items()}
    limit = float(np.ceil(1.08 * max(max(v["ssi_freq_hz"], v["pred_freq_hz"], v["pred_freq_zeroshot_hz"]) for v in agg.values())))
    with F.default_style(), plt.style.context("default"):
        fig, grid = plt.subplots(2, 2, figsize=(7.6, 7.2))
        for k, (tag, mcol, fcol, title) in enumerate((("zs", "mac_vs_ssi_zeroshot", "pred_freq_zeroshot_hz", "(a) Zero-shot"),
                                                       ("ft", "mac_vs_ssi", "pred_freq_hz", f"(b) Fine-tuned ({variant})"))):
            mac = {m: np.array([v[mcol] for (s, mm), v in agg.items() if mm == m]) for m in M}
            fr = {m: (np.array([v["ssi_freq_hz"] for (s, mm), v in agg.items() if mm == m]), np.array([v[fcol] for (s, mm), v in agg.items() if mm == m])) for m in M}
            mu = float(np.mean([mac[m].mean() for m in M]))
            F.mac_panel(grid[0, k], mac, f"{title}\nmean MAC {mu:.3f}   n = {len(mac['B1'])}", ylabel="MAC vs SSI" if k == 0 else "",
                        point_size=24, alpha=0.8)
            F.freq_panel(grid[1, k], fr, limit, legend=(k == 0), xlabel="SSI frequency (Hz)", point_size=30, alpha=0.85)
            if k:
                grid[1, k].set_ylabel("")
        fig.tight_layout()
        F.save(fig, _fig_dir(), stem)


def fig_finetune_paired(ft_dir: Path, offset: int = 1, stem: str = "fig_finetune_paired") -> None:
    rows = [r for r in D.read_csv(ft_dir / "paired_changes.csv") if int(r["val_offset"]) == offset]
    if not rows:
        return print(f"skip {stem}: no paired_changes.csv rows")
    variants = sorted({r["variant"] for r in rows})
    cols = [F.S1, F.S2, "#1baf7a", "#4a3aa7"]
    with F.default_style(), plt.style.context("default"):
        fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
        br = list(D.C.LOOCV)
        for i, v in enumerate(variants):
            for j, b in enumerate(br):
                r = [x for x in rows if x["variant"] == v and x["held_out"] == b]
                if r:
                    ax.scatter(j + (i - (len(variants) - 1) / 2) * 0.18, float(r[0]["d_mac_ssi"]), color=cols[i % 4], s=26, zorder=3,
                               label=v if j == 0 else None)
        ax.axhline(0, color=F.AXIS_COLOR, lw=0.9)
        ax.set_xticks(range(len(br))); ax.set_xticklabels(br, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("MAC vs SSI: fine-tuned - zero-shot"); ax.set_title("Per-bridge paired change (mean over modes and seeds)", loc="left", fontsize=10)
        ax.grid(True, color=F.GRID_COLOR, lw=0.6); ax.legend(fontsize=8)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- robust
def fig_robust(robust_dir: Path, group: str, ckpt: str = "best_model", stem: str = "fig_robustness") -> None:
    rows = [r for r in D.read_csv(robust_dir / "robust_summary.csv") if r["group"] == group and r["ckpt"] == ckpt and r["factor"] != "reference"]
    if not rows:
        return print(f"skip {stem}: no robust rows for {group}")
    with F.default_style(), plt.style.context("default"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 0.9 + 0.32 * len(rows)), constrained_layout=True, sharey=True)
        y = np.arange(len(rows))[::-1]
        for ax, col, lab in ((a, "d_mac_mean", "change of mean MAC vs white 60 s"), (b, "d_freq_mae_hz", "change of frequency MAE (Hz)")):
            v = np.array([float(r[col]) for r in rows]); lo = np.array([float(r[f"{col}_lo"]) for r in rows]); hi = np.array([float(r[f"{col}_hi"]) for r in rows])
            ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", color=F.S1, ecolor=F.AXIS_COLOR, capsize=2, ms=5)
            ax.axvline(0, color=F.AXIS_COLOR, lw=0.9); ax.set_xlabel(lab); ax.grid(True, color=F.GRID_COLOR, lw=0.6)
        a.set_yticks(y); a.set_yticklabels([f"{r['test_set']} ({r['factor']})" for r in rows], fontsize=8)
        F.save(fig, _fig_dir(), stem)


# ---------------------------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["loss", "perf", "sweep", "ec04", "sparse", "layouts", "decomp", "finetune", "robust"])
    ap.add_argument("--test-set", default="paper_varexc")
    ap.add_argument("--main-run", default="t25_main_N2000_s123")
    ap.add_argument("--main-group", default="t25_main_N2000")
    ap.add_argument("--ckpt", default="best_model")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    D.set_mock(a.mock)
    R = D.results_root()
    score = R / "score" / a.test_set
    sweep_groups = [f"t25_sweep_N{n}" for n in D.SWEEP_N]
    ec04_arms = {"full (802-d)": f"t25_sweep_N{D.EC04_N}", "real + orient. (402-d)": "t25_ec04_real_orient_N600",
                 "magnitude + orient. (402-d)": "t25_ec04_mag_orient_N600", "orientation (2-d)": "t25_ec04_orient_N600"}
    sparse_group, robust_group, loss_run, perf_run = a.main_group, a.main_group, D.T25_RUNS / a.main_run, a.main_run
    ft_dir, levels = R / "finetune", list(range(1, 13))
    if a.mock:
        sweep_groups = ["ec_t22_K1_cohorient_signinv_N600", "t25m_ec04_real_orient_N100"]
        a.main_group = sparse_group = robust_group = "ec_t22_K1_cohorient_signinv_N600"
        ec04_arms = {"full (802-d)": "ec_t22_K1_cohorient_signinv_N600", "real + orient. (402-d)": "t25m_ec04_real_orient_N100",
                     "orientation (2-d)": "ec_t22_K1_orient_signinv_N600"}
        loss_run, perf_run, levels = D.EC_RUNS / "ec_t22_K1_cohorient_signinv_N600_s123", "ec_t22_K1_cohorient_signinv_N600_s123", [2, 4]
    sel = set(a.which)
    if "loss" in sel:
        fig_loss(loss_run)
    if "perf" in sel:
        fig_perf(score, perf_run, a.ckpt)
    if "sweep" in sel:
        fig_sweep(score, sweep_groups, a.main_group, a.ckpt)
    if "ec04" in sel:
        fig_ec04(score, ec04_arms, a.ckpt)
    if "sparse" in sel:
        fig_sparse(R / "sparse" / a.test_set, sparse_group)
    if "layouts" in sel:
        fig_layouts(R / "sparse" / a.test_set, a.test_set, levels)
    if "decomp" in sel:
        fig_decomp(R / "decomp")
    if "finetune" in sel:
        fig_finetune(ft_dir, a.variant)
        fig_finetune_paired(ft_dir)
    if "robust" in sel:
        fig_robust(R / "robust", robust_group, a.ckpt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
