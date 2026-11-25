"""T22 phase 2b - modal excitation, FDD against the networks, and two diagnostics of phase 2a.

    python tools/run_stage.py pipeline/y_modal.py          # after y_fdd.py and y_deck.py

No simulation except the gate (a few records re-simulated for the un-normalisation check).  Inputs: the stored test samples
(data/T22/<set>, T11, T13), results/T22_excitation_study/{fdd_rows.csv.gz, deck_per_sample.csv.gz, real_zeroshot.csv},
the training histories of runs/ec.

1. Modal excitation (EC-05).  Per test structure, mode and set: the share of the mode's peak height among the four modes
   (T18's definition, r_excitation_realism.py: the peak is the largest value of the summed PSD within +-0.2 Hz of the
   mode's label frequency; share = peak / sum of the four peaks).  The PSD is the stored x_psd times x_psd_row_scale (the
   un-normalised Welch PSD of every graph node), summed over the deck nodes (the Ng + 2 supports carry the injected
   excitation and are left out, as in the FDD scoring).  modal_share_per_sample.csv.gz, modal_share_summary.csv
   (mean, 10th percentile, share of modes with < 5 % of the peak height).
   Gate: for two structures per set the un-normalised stored PSD equals the re-simulated Welch PSD (relative 1e-6).
2. FDD against the networks (fdd_vs_network.csv, fdd_vs_network_delta.csv).  Per set: FDD (population labeller, deck nodes: MAC,
   identified rate = the FE mode nearest the picked peak is the target, frequency error including wrong picks, over the labelled
   modes) and the K1 / K4 networks (seed means per structure, deck-node MAC; frequency MAE).  The delta table is each condition
   minus paper_varexc (white, 60 s) for the same structures, bootstrap 95 % over structures (h_common.bootstrap_ci).
3. MAC against share (mac_vs_share.csv): pooled over the 12 sets, and per mode, in bins of share (< 5 %, 5-15 %, 15-30 %, > 30 %)
   for the K1 networks (seed means) and FDD.
4. Diagnostics.  (a) diag_coherency.csv, diag_noise_freq.csv: median |coherency| at the four mode bins and at background bins
   for noise_trainval, paper_varexc, the three noise test sets and the nine real bridges (data/field_inputs_v2, as y_eval loads
   them), and the per-mode frequency errors of the noise coherency + orientation networks.  (b) diag_mixed_history.csv,
   diag_mixed_summary.csv: validation loss of the three mixed coherency + orientation seeds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import y_common as Y  # noqa: E402
import y_fdd as F  # noqa: E402
import y_eval as YE  # noqa: E402

V, K, EC, C = Y.V, Y.K, Y.EC, Y.C
SIM = F.SIM
RES = Y.T22_RESULTS
MODES = list(C.MODE_NAMES)
SETS = F.SETS
DECKS = np.load(EC.EC_DATA / "T5" / "fdd" / "paper_decks.npz")
HALF_WIN_HZ = 0.2
BINS = (("< 5 %", 0.0, 0.05), ("5-15 %", 0.05, 0.15), ("15-30 %", 0.15, 0.30), ("> 30 %", 0.30, 1.01))
REFSET = "paper_varexc"
NOISE_SETS = ("noise_trainval", "paper_varexc", "test_noise_a020", "test_noise_a050", "test_noise_a100")
WRITE = lambda df, name: df.to_csv(RES / name, index=False, float_format="%.7g")


def sample_dir(ts: str) -> Path:
    return F.set_dir(ts) if ts in SETS else Y.sdir(ts)


# ------------------------------------------------------------------------------------------ 1. modal excitation
def share_rows(ts: str, names: list[str]) -> list[dict]:
    rows = []
    for n in names:
        with np.load(sample_dir(ts) / n, allow_pickle=True) as d:
            raw = d["x_psd"] * d["x_psd_row_scale"][:, None]
            fb, ft, ng = d["freq_bins_hz"], d["y_freq_hz"].astype(float), int(d["Ng"])
        deck = ~DECKS[f"support__{n}"].astype(bool)
        tot = raw[deck].sum(axis=0)
        pk = np.array([tot[np.abs(fb - f) <= HALF_WIN_HZ].max() for f in ft])
        sh = pk / pk.sum()
        for j, m in enumerate(MODES):
            rows.append({"test_set": ts, "sample": n, "Ng": ng, "mode": m, "f_label_hz": float(ft[j]), "peak": float(pk[j]),
                         "share": float(sh[j])})
    return rows


def unnormalisation_gate(names: list[str]) -> dict:
    """The stored PSD times its row scale is the Welch PSD of the re-simulated record (two structures per set)."""
    from scipy.signal import get_window
    out = {}
    fs = float(SIM.FS)
    window = get_window("hamming", SIM.WELCH_NPERSEG, fftbins=True)
    for ts in SETS:
        worst = 0.0
        for n in (names[0], names[len(names) // 2]):
            S = V.solve(C.POP_BROADBAND / n)
            a3, _ = Y.simulate_record(S, F.spec_for(ts, K.sample_index(n)))
            _, Paa = SIM.welch_all_nodes(np.asarray(a3, float), fs, window, nperseg=SIM.WELCH_NPERSEG,
                                         noverlap=SIM.WELCH_NOVERLAP, nfft=SIM.WELCH_NFFT)
            with np.load(sample_dir(ts) / n, allow_pickle=True) as d:
                raw = d["x_psd"] * d["x_psd_row_scale"][:, None]
            ref = np.asarray(Paa)[:, : raw.shape[1]]
            worst = max(worst, float(np.abs(raw - ref).max() / np.abs(ref).max()))
        out[ts] = worst
    return {"max_rel_diff_by_set": out, "max": float(max(out.values())), "pass": bool(max(out.values()) < 1e-6)}


# ------------------------------------------------------------------------------------------ 2. FDD vs networks
def net_tables(deck: pd.DataFrame) -> pd.DataFrame:
    """Per (set, sample, train arm, edge input): deck-node MAC per mode and frequency error per mode, mean over the arm's seeds."""
    d = deck[deck.test_set.isin(SETS)].copy()
    d["train_arm"] = d.run.map(lambda r: YE.ALL[r]["train_arm"])
    d["edge"] = d.run.map(lambda r: YE.ALL[r]["arm"])
    cols = [f"mac_deck_{m}" for m in MODES] + [f"mac_all_{m}" for m in MODES] + [f"freq_abs_err_{m}_hz" for m in MODES]
    g = d.groupby(["test_set", "sample", "train_arm", "edge"], as_index=False)[cols].mean()
    g["mac_deck_mean"] = g[[f"mac_deck_{m}" for m in MODES]].mean(axis=1)
    g["freq_mae_hz"] = g[[f"freq_abs_err_{m}_hz" for m in MODES]].mean(axis=1)
    return g


def method_frame(rows: pd.DataFrame, nets: pd.DataFrame) -> dict:
    """name -> DataFrame indexed (set, sample) with columns mac_B1.., mac_mean, ferr, identified."""
    out = {}
    for meth in ("population", "rank"):
        r = rows[rows.method == meth]
        p = r.pivot_table(index=["split", "sample"], columns="mode", values="mac")[MODES]
        p.columns = [f"mac_{m}" for m in MODES]
        p["mac_mean"] = p.mean(axis=1)
        p["identified"] = r.pivot_table(index=["split", "sample"], columns="mode", values="correct").mean(axis=1)
        p["ferr"] = r.groupby(["split", "sample"]).ferr.mean()       # mean over the labelled modes (T5's convention)
        p.index.names = ["test_set", "sample"]
        out[f"FDD {meth}"] = p
    for ta in ("K1", "K4"):
        for edge, lab in (("cohorient_signinv", "coh+orient"), ("orient_signinv", "orient")):
            r = nets[(nets.train_arm == ta) & (nets.edge == edge)].set_index(["test_set", "sample"])
            p = r[[f"mac_deck_{m}" for m in MODES]].copy()
            p.columns = [f"mac_{m}" for m in MODES]
            p["mac_mean"] = r["mac_deck_mean"]
            p["identified"] = np.nan
            p["ferr"] = r["freq_mae_hz"]
            out[f"{ta} {lab}"] = p
    return out


def fdd_vs_network(rows: pd.DataFrame, nets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fr = method_frame(rows, nets)
    sets = [s for s in SETS if s in set(rows.split)]
    tab, dl = [], []
    for name, p in fr.items():
        for ts in sets:
            q = p.xs(ts, level="test_set")
            tab.append({"method": name, "test_set": ts, "n": len(q), **{c: float(q[c].mean()) for c in
                        [f"mac_{m}" for m in MODES] + ["mac_mean", "identified", "ferr"]}})
        if REFSET not in sets:
            continue
        ref = p.xs(REFSET, level="test_set")
        for ts in sets:
            if ts == REFSET:
                continue
            q = p.xs(ts, level="test_set")
            common = ref.index.intersection(q.index)
            r = {"method": name, "test_set": ts, "reference": REFSET, "n": len(common)}
            for c in ["mac_mean"] + [f"mac_{m}" for m in MODES] + ["identified", "ferr"]:
                dd = (q.loc[common, c] - ref.loc[common, c]).to_numpy(float)
                if np.isnan(dd).all():
                    r[f"d_{c}"] = np.nan
                    continue
                r[f"d_{c}"] = float(np.nanmean(dd))
                if c in ("mac_mean", "ferr"):
                    lo, hi = K.bootstrap_ci(dd[np.isfinite(dd)])
                    r[f"d_{c}_lo"], r[f"d_{c}_hi"] = lo, hi
            dl.append(r)
    return pd.DataFrame(tab), pd.DataFrame(dl)


# ------------------------------------------------------------------------------------------ 3. MAC vs share
def mac_vs_share(share: pd.DataFrame, rows: pd.DataFrame, nets: pd.DataFrame) -> pd.DataFrame:
    s = share.rename(columns={"test_set": "set"}).set_index(["set", "sample", "mode"])
    out = []
    obs = {}
    pop = rows[rows.method == "population"].rename(columns={"split": "set"}).set_index(["set", "sample", "mode"])
    obs["FDD population"] = pop[["mac", "correct"]].rename(columns={"correct": "identified"})
    for ta in ("K1", "K4"):
        for edge, lab in (("cohorient_signinv", "coh+orient"), ("orient_signinv", "orient")):
            r = nets[(nets.train_arm == ta) & (nets.edge == edge)].set_index(["test_set", "sample"])
            long = pd.concat([r[f"mac_deck_{m}"].rename("mac").to_frame().assign(mode=m) for m in MODES])
            long = long.reset_index().rename(columns={"test_set": "set"}).set_index(["set", "sample", "mode"])
            obs[f"{ta} {lab}"] = long
    for name, o in obs.items():
        j = o.join(s[["share"]], how="inner")
        white = j[j.index.get_level_values("set") == REFSET]
        for scope, sub in (("all modes", j), *[(m, j[j.index.get_level_values("mode") == m]) for m in MODES],
                           ("white 60 s only (all modes)", white),
                           *[(f"{m} (white 60 s only)", white[white.index.get_level_values("mode") == m]) for m in MODES],
                           *[(f"{ts} (all modes)", j[j.index.get_level_values("set") == ts])
                             for ts in ("test_noise_a020", "test_noise_a050", "test_noise_a100", "test_rho10")]):
            for lab, lo, hi in BINS:
                b = sub[(sub.share >= lo) & (sub.share < hi)]
                if len(b) == 0:
                    continue
                rec = {"method": name, "scope": scope, "share_bin": lab, "n": len(b), "mac_mean": float(b.mac.mean()),
                       "mac_median": float(b.mac.median()), "frac_mac_below_0.5": float((b.mac < 0.5).mean())}
                if "identified" in b:
                    rec["identified"] = float(b.identified.mean())
                out.append(rec)
            if len(sub) > 10:
                out.append({"method": name, "scope": scope, "share_bin": "spearman(share, MAC)", "n": len(sub),
                            "mac_mean": float(sub[["share", "mac"]].corr(method="spearman").iloc[0, 1])})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------ 4a. coherency
def coh_stats(ea: np.ndarray, fb: np.ndarray, f_modes: np.ndarray, edge_mask: np.ndarray) -> tuple[float, float]:
    g = np.hypot(ea[edge_mask][:, 0::2], ea[edge_mask][:, 1::2])                  # (edges, 400) |coherency|
    mb = np.array([int(np.argmin(np.abs(fb - f))) for f in f_modes])
    inband = (fb >= 1.5) & (fb <= 20.0)
    near = np.zeros(fb.size, bool)
    for b in mb:
        near[max(b - 3, 0): b + 4] = True
    bg = inband & ~near
    return float(np.median(g[:, mb])), float(np.median(g[:, bg]))


def coherency_diag(names: list[str]) -> pd.DataFrame:
    out = []
    for ts in NOISE_SETS:
        nm = K.read_list(K.TRAIN600) + K.read_list(K.VAL600) if ts == "noise_trainval" else names
        a_m, a_b, d_m, d_b = [], [], [], []
        for n in nm:
            with np.load(sample_dir(ts) / n, allow_pickle=True) as d:
                ea, ei, fb, ft = d["edge_attr_cpsd_full"], d["edge_index"], d["freq_bins_hz"], d["y_freq_hz"].astype(float)
            if ts == "noise_trainval":
                sup = np.asarray(V.solve(C.POP_BROADBAND / n)["is_sup"], bool)
            else:
                sup = DECKS[f"support__{n}"].astype(bool)
            m_all = np.ones(ei.shape[1], bool)
            m_deck = ~(sup[ei[0]] | sup[ei[1]])
            m, b = coh_stats(ea, fb, ft, m_all)
            a_m.append(m), a_b.append(b)
            m, b = coh_stats(ea, fb, ft, m_deck)
            d_m.append(m), d_b.append(b)
        out.append({"source": ts, "n": len(nm), "edges": "all graph edges", "coh_modes_median": float(np.median(a_m)),
                    "coh_background_median": float(np.median(a_b))})
        out.append({"source": ts, "n": len(nm), "edges": "deck-deck edges", "coh_modes_median": float(np.median(d_m)),
                    "coh_background_median": float(np.median(d_b))})
    import s5_zeroshot as S5
    data = S5.load_structures()
    # The real inputs carry the sensor records harmonically propagated to every graph node (E5's builder); no two measured
    # sensors are adjacent, so every edge touches an unmeasured node, whose record is a smooth interpolation of the sensors'.
    rm, rb, n_ss = [], [], 0
    for s, d in data.items():
        fb = np.arange(d["ea"].shape[1] // 2) * 0.09765625
        sens = np.zeros(d["n"], bool)
        sens[d["sensor_idx"]] = True
        n_ss += int((sens[d["ei"][0]] & sens[d["ei"][1]] & (d["ei"][0] != d["ei"][1])).sum())
        m, b = coh_stats(d["ea"], fb, d["ssi_freq"], np.ones(d["ei"].shape[1], bool))
        out.append({"source": f"real:{s}", "n": 1, "edges": f"all {d['ei'].shape[1]} graph edges", "coh_modes_median": m,
                    "coh_background_median": b})
        rm.append(m), rb.append(b)
    out.append({"source": "real: nine bridges (median of the bridge medians)", "n": 9,
                "edges": f"all graph edges (edges between two measured sensors: {n_ss})", "coh_modes_median": float(np.median(rm)),
                "coh_background_median": float(np.median(rb))})
    # T18's measure (y_fit_noise's scan): mean |coherency| over all sensor pairs of the FE twins / the field recordings, no propagation
    scan = pd.read_csv(RES / "noise_fit_scan.csv")
    for _, r in scan[scan.alpha.isin(["field", "0.0", "0.2", "0.5", "1.0"])].iterrows():
        out.append({"source": "T18 measure: field recordings" if r.alpha == "field" else f"T18 measure: FE twins, supports, ALPHA {r.alpha}",
                    "n": 9, "edges": "all sensor pairs (mean over the nine bridges)", "coh_modes_median": float(r.mean_coh_mode),
                    "coh_background_median": float(r.mean_coh_bg)})
    return pd.DataFrame(out)


def noise_freq_diag(deck: pd.DataFrame) -> pd.DataFrame:
    d = deck.copy()
    d["train_arm"] = d.run.map(lambda r: YE.ALL[r]["train_arm"])
    d["edge"] = d.run.map(lambda r: YE.ALL[r]["arm"])
    out = []
    for ta in ("noise", "K1", "mixed"):
        for ts in NOISE_SETS:
            q = d[(d.test_set == ts) & (d.train_arm == ta) & (d.edge == "cohorient_signinv")]
            if q.empty:
                continue
            per_run = q.groupby("run")[[f"freq_abs_err_{m}_hz" for m in MODES] + [f"mac_all_{m}" for m in MODES]].mean()
            r = {"train_arm": ta, "set": ts, "n_runs": len(per_run), "n_structures": int(q.groupby("run").size().iloc[0])}
            for m in MODES:
                r[f"freq_err_{m}_hz"] = float(per_run[f"freq_abs_err_{m}_hz"].mean())
            r["freq_err_mean_hz"] = float(np.mean([r[f"freq_err_{m}_hz"] for m in MODES]))
            for m in MODES:
                r[f"mac_all_{m}"] = float(per_run[f"mac_all_{m}"].mean())
            r["mac_all_mean"] = float(np.mean([r[f"mac_all_{m}"] for m in MODES]))
            out.append(r)
    rz = pd.read_csv(RES / "real_zeroshot.csv")
    rz["train_arm"], rz["edge"] = rz.arm.map(lambda r: YE.ALL[r]["train_arm"]), rz.arm.map(lambda r: YE.ALL[r]["arm"])
    rz["ferr"] = (rz.pred_freq_hz - rz.ssi_freq_hz).abs()
    for ta in ("noise", "K1", "mixed"):
        q = rz[(rz.train_arm == ta) & (rz.edge == "cohorient_signinv")]
        r = {"train_arm": ta, "set": "real: nine bridges (vs SSI)", "n_runs": int(q.arm.nunique()), "n_structures": 9}
        for m in MODES:
            r[f"freq_err_{m}_hz"] = float(q[q["mode"] == m].ferr.mean())
            r[f"mac_all_{m}"] = float(q[q["mode"] == m].mac_ssi.mean())
        r["freq_err_mean_hz"] = float(np.mean([r[f"freq_err_{m}_hz"] for m in MODES]))
        r["mac_all_mean"] = float(np.mean([r[f"mac_all_{m}"] for m in MODES]))
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------ 4b. mixed history
def mixed_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    hs, summ = [], []
    for s in (123, 124, 125):
        name = f"ec_t22_mixed_cohorient_signinv_N600_s{s}"
        h = pd.read_csv(K.EC_RUNS / name / "training_history.csv")
        info = json.loads((K.EC_RUNS / name / "run_summary.json").read_text(encoding="utf-8"))
        h = h[["epoch", "train_loss_total", "val_loss_total", "val_loss_shape", "val_loss_freq", "val_freq_mae_hz"]].assign(seed=s)
        hs.append(h)
        be = int(info["best_epoch"])
        row = lambda e: h[h.epoch == e].iloc[0]
        summ.append({"seed": s, "best_epoch": be, "best_val_total": float(row(be).val_loss_total),
                     "val_shape_at_best": float(row(be).val_loss_shape), "val_freq_at_best": float(row(be).val_loss_freq),
                     "val_total_epoch10": float(row(10).val_loss_total), "val_total_epoch25": float(row(25).val_loss_total),
                     "val_total_epoch50": float(row(50).val_loss_total), "val_total_epoch100": float(row(100).val_loss_total),
                     "val_total_epoch200": float(row(200).val_loss_total), "val_total_last": float(h.val_loss_total.iloc[-1]),
                     "min_val_after_epoch100": float(h[h.epoch >= 100].val_loss_total.min()),
                     "train_total_last": float(h.train_loss_total.iloc[-1]), "val_freq_mae_hz_at_best": float(row(be).val_freq_mae_hz),
                     "val_loss_total_std_epochs_100_399": float(h[h.epoch >= 100].val_loss_total.std())})
    return pd.concat(hs, ignore_index=True), pd.DataFrame(summ)


def main() -> int:
    t0 = time.time()
    names = K.read_list(K.TEST_LIST)
    gates = {"unnormalisation": unnormalisation_gate(names)}
    print("[gate] un-normalisation", gates["unnormalisation"]["max"], flush=True)
    share = pd.DataFrame([r for ts in SETS for r in share_rows(ts, names)])
    with __import__("gzip").open(RES / "modal_share_per_sample.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=9) as fh:
        share.to_csv(fh, index=False, float_format="%.7g", lineterminator="\n")
    g = share.groupby(["test_set", "mode"]).share
    summ = pd.DataFrame({"mean_share": g.mean(), "p10_share": g.quantile(0.10), "median_share": g.median(),
                         "frac_below_5pct": g.apply(lambda x: float((x < 0.05).mean())),
                         "frac_below_15pct": g.apply(lambda x: float((x < 0.15).mean()))}).reset_index()
    summ["test_set"] = pd.Categorical(summ.test_set, SETS)
    summ = summ.sort_values(["test_set", "mode"]).reset_index(drop=True)
    WRITE(summ, "modal_share_summary.csv")

    rows = pd.read_csv(RES / "fdd_rows.csv.gz")
    deck = pd.read_csv(RES / "deck_per_sample.csv.gz")
    nets = net_tables(deck)
    tab, dl = fdd_vs_network(rows, nets)
    WRITE(tab, "fdd_vs_network.csv")
    WRITE(dl, "fdd_vs_network_delta.csv")
    # paired network - FDD, per set (population labeller)
    fr = method_frame(rows, nets)
    pair = []
    for name in ("K1 coh+orient", "K1 orient", "K4 coh+orient", "K4 orient"):
        for ts in SETS:
            a, b = fr[name].xs(ts, level="test_set"), fr["FDD population"].xs(ts, level="test_set")
            common = a.index.intersection(b.index)
            dd = (a.loc[common, "mac_mean"] - b.loc[common, "mac_mean"]).to_numpy()
            lo, hi = K.bootstrap_ci(dd)
            pair.append({"network": name, "test_set": ts, "n": len(common), "d_mac_net_minus_fdd": float(dd.mean()), "lo": lo,
                         "hi": hi, "frac_net_better": float((dd > 0).mean())})
    WRITE(pd.DataFrame(pair), "fdd_vs_network_paired.csv")
    mv = mac_vs_share(share, rows, nets)
    WRITE(mv, "mac_vs_share.csv")

    coh = coherency_diag(names)
    WRITE(coh, "diag_coherency.csv")
    nf = noise_freq_diag(deck)
    WRITE(nf, "diag_noise_freq.csv")
    h, hs = mixed_history()
    WRITE(h, "diag_mixed_history.csv")
    WRITE(hs, "diag_mixed_summary.csv")
    gates["seconds"] = time.time() - t0
    gates["pass"] = bool(gates["unnormalisation"]["pass"])
    (RES / "modal_gates.json").write_text(json.dumps(gates, indent=1), encoding="utf-8")
    print(json.dumps(gates, indent=1))
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string())
    print(tab[tab.method.isin(["FDD population", "K1 coh+orient", "K1 orient"])].round(3).to_string())
    print(coh.round(3).to_string())
    print(nf.round(3).to_string())
    print(hs.round(3).T.to_string())
    return 0 if gates["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
