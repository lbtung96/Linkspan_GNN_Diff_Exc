"""T22 phase 2b - FDD on the T22 test records (the classical counterpart of the excitation study).

    python tools/run_stage.py pipeline/y_fdd.py --gate-b                       # gate (b): reproduce T5's FDD rows, 40 structures
    python tools/run_stage.py pipeline/y_fdd.py --time                        # time per structure on a few structures
    python tools/run_stage.py pipeline/y_fdd.py [--n 200] [--workers 16]      # the 12 sets

T5's c_fdd.py takes one integer simulator seed per set (E19's `resimulate`); it cannot express the T22 options
(colour, narrowband, correlation, noise floor, record length, a record per structure).  This stage takes the record from
y_common: `V.solve(path)` + `Y.simulate_record(S, Y.record_spec(set, idx))` - the same code that wrote the networks'
inputs - and then runs T5's "FDD every deck node" layout unchanged (E19's `evaluate`, `ident.py`, `popbasis.py`,
imported; the deck nodes are every graph node except the Ng + 2 supports).

Settings: the ones T5 chose on its 300 validation decks (results/T5_fresh_test_baselines/fdd_checks.json, "all/*"),
never tuned here: rank theta 0.8; pop-shape theta 0.3, lam 0; population theta 0.3, lam 3.  Methods reported:
`given` (frequency and class given), `template` (no record), `rank`, `pop-shape`, `population` (the main FDD row).

Sets (12): paper_varexc (T11 test records: white, 60 s, one record per structure, base 20261126), paper_varexc_T120
(same seeds, 120 s) and the ten data/T22 test sets; the same 500 paper test structures in each.  --n N: a fixed random subset of
N of the 500 (numpy default_rng(SUBSET_SEED), the same structures in every set).

Gates (fdd_checks.json):
  (a) for every processed structure the re-simulated node PSDs equal the stored network inputs (x_psd), max |diff| <= 1e-5
      (T5's gate), the re-solved graph equals the stored one, the matched frequencies equal the stored ones; on the first
      structure of each block of 50 the 800-d edge coherency also equals the stored one (float32, <= 1e-4);
  (b) T5's stored FDD rows (fdd_rows.csv, split `paper`, layout `all`) are reproduced on 40 structures (10 per girder count) by the
      paper's record expressed as y_common's call (seed 12345, 60 s, no options): MAC to 1e-6, the same picked frequencies and
      the same correct / labelled flags (--gate-b).
Outputs: results/T22_excitation_study/fdd_rows.csv.gz (every processed structure x method x mode), fdd_summary.csv,
fdd_checks.json, fdd_timing.csv; per-set resume files data/T22/fdd/<set>_rows.csv.gz (not tracked).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import y_common as Y  # noqa: E402

V, K, EC, C = Y.V, Y.K, Y.EC, Y.C
E19_DIR = C.REPO / "experiments" / "E19_mode_identification"
for _p in (C.REPO / "experiments" / "E14_corner_sensors", C.REPO / "experiments" / "E18_population_basis", E19_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import simulate_uniform_inertial_u3_white_noise as SIM  # noqa: E402
import stage2_identify as E19  # noqa: E402
import stage1_spectra as E19S1  # noqa: E402
import stage1_corner_propagation as E14  # noqa: E402
import ident as ID  # noqa: E402
import popbasis as PB  # noqa: E402
from generate_population_dataset_modes4 import _parse_params_json  # noqa: E402
from stage2_synthetic import segment_spectra  # noqa: E402

RES = Y.T22_RESULTS
FDD_DATA = Y.T22_DATA / "fdd"
T5_RES = EC.EC_RESULTS / "T5_fresh_test_baselines"
M = list(C.MODE_NAMES)
SETS = ("paper_varexc", "paper_varexc_T120") + tuple(Y.TEST_SETS)
SET_DIRS = {"paper_varexc": K.T11_TEST, "paper_varexc_T120": K.sdir("paper_varexc_T120")}
WHITE_T = {"paper_varexc": 60.0, "paper_varexc_T120": 120.0}
SUBSET_SEED = 20261225
METHODS = ("given", "template", "rank", "pop-shape", "population")
EDGE_EVERY = 50
PSD_TOL, EDGE_TOL = 1e-5, 1e-4


def settings() -> dict:
    """T5's choice on validation, layout `all` (read from its checks file, not retyped)."""
    ch = json.loads((T5_RES / "fdd_checks.json").read_text(encoding="utf-8"))["chosen"]
    return {k.split("/")[1]: v for k, v in ch.items() if k.startswith("all/")}


def set_dir(ts: str) -> Path:
    return SET_DIRS[ts] if ts in SET_DIRS else Y.sdir(ts)


def spec_for(ts: str, idx: int) -> dict:
    """y_common's record spec; the two white sets are test_T30's white record at their own length."""
    if ts in WHITE_T:
        s = Y.record_spec("test_T30", idx)
        s["t_total"] = WHITE_T[ts]
        s["set"] = ts
        return s
    return Y.record_spec(ts, idx)


def names(n: int | None) -> list[str]:
    allf = K.read_list(K.TEST_LIST)
    if n is None or n >= len(allf):
        return allf
    pick = np.sort(np.random.default_rng(SUBSET_SEED).choice(len(allf), size=int(n), replace=False))
    return [allf[i] for i in pick]


def init_worker(fprior) -> None:
    E19.THETAS = (0.3, 0.8)         # the chosen thetas only (T5's `all` choice); evaluate() reads these at call time
    E19.LAMS = (3.0,)               # the chosen lam
    E19.init_worker(fprior)


def run_one(args: tuple) -> dict:
    """One structure under one record.  args: (set, name, position, spec or None, stored folder, edge check?)."""
    ts, name, pos, spec, stored_dir, edge_check = args
    t_all = time.time()
    pop = C.POP_BROADBAND / name
    with np.load(pop, allow_pickle=True) as d:
        p = _parse_params_json(d)
        st = {k: d[k] for k in ("graph_node_ids", "edge_index", "coords_xy_mm", "y_mode_shape_signed", "y_freq_hz",
                                "matched_mode_indices", "matched_freq_hz", "freq_bins_hz")}
    with np.load(Path(stored_dir) / name, allow_pickle=True) as d:
        x_stored = d["x_psd"]
        e_stored = d["edge_attr_cpsd_full"] if edge_check else None
    idx = K.sample_index(name)
    t0 = time.time()
    S = V.solve(pop)
    t_solve = time.time() - t0
    t0 = time.time()
    a3, _ = Y.simulate_record(S, spec if spec is not None else spec_for(ts, idx))
    t_sim = time.time() - t0
    a3 = np.asarray(a3, dtype=np.float64)
    fs = float(SIM.FS)
    ng, L, dy = int(p["Ng"]), float(p["L_mm"]), float(p["dy_mm"])
    coords = st["coords_xy_mm"].astype(np.float64)
    y = st["y_mode_shape_signed"].astype(np.float64)
    true_f = st["y_freq_hz"].astype(np.float64).reshape(-1)
    matched = st["matched_mode_indices"].astype(int)
    freq_all = np.asarray(S["freqs"], dtype=np.float64)
    sup = np.asarray(S["is_sup"], dtype=bool)
    chk = {"graph_equal": bool(S["graph_equal"]),
           "x_psd_maxdiff": float(np.abs(E14.node_psd_features(a3, fs) - x_stored).max()),
           "freq_maxdiff_hz": float(np.abs(freq_all[matched] - st["matched_freq_hz"]).max()),
           "n_support": int(sup.sum()), "n_support_ok": bool(sup.sum() == ng + 2 and sup.size == coords.shape[0])}
    if edge_check:
        chk["edge_maxdiff"] = float(np.abs(E14.edge_features(st["edge_index"].astype(np.int64), a3, fs, st["freq_bins_hz"])
                                           - e_stored).max())
    cls = PB.classes(y, true_f, coords, 0.0, (ng - 1) * dy, E19S1.X_TOL_FRAC * L)
    freq_axis = np.fft.rfftfreq(E14.WELCH_NFFT, 1.0 / fs)
    nb = int(np.searchsorted(freq_axis, E19S1.F_MAX_HZ, side="right"))
    f = freq_axis[:nb]
    deck = ~sup
    B = PB.design(*PB.norm_coords(coords, L, ng, dy))
    model = E19._S["fprior"].fit(ng, E19S1.features(p))
    s = np.where(deck)[0]
    t0 = time.time()
    X = segment_spectra(a3[s], fs)[:, :, :nb]
    G = np.einsum("igf,jgf->ijf", np.conj(X), X) / X.shape[1]
    W = {c: PB.operator(B, s, *E19.prior(ng, c)) for c in PB.CLASSES}

    def score(m, c, b):
        Gb = G[:, :, b]
        ref = int(np.argmax(np.real(np.diag(Gb))))
        dk = Gb[ref, :] / np.sqrt(Gb[ref, ref].real)
        return E19.E17.mac_c((W[c] @ dk)[deck], y[deck, m])

    given_bins = [int(np.argmin(np.abs(f - fm))) for fm in true_f]
    res = E19.evaluate(G, f, coords[s], s, ng, 0.0, (ng - 1) * dy, E19S1.X_TOL_FRAC * L, B, model, true_f, cls, score,
                       given_bins, lambda m, c: E19.E17.mac_c((B @ E19.leading(ng, c))[deck], y[deck, m]))
    pk_sets = {th: ID.peaks(G, f, th) for th in E19.THETAS}
    t_fdd = time.time() - t0
    rows = []
    for meth, th, lam, m, fh, mac, labelled in res:
        nearest = int(np.argmin(np.abs(freq_all - fh))) if labelled and np.isfinite(fh) else -1
        present = (any(int(np.argmin(np.abs(freq_all - q["f"]))) == matched[m] for q in pk_sets[th])
                   if th in pk_sets else meth == "given")
        rows.append({"split": ts, "sample": name, "Ng": ng, "method": meth, "theta": th, "lam": lam, "mode": M[m],
                     "class": cls[m], "f_true": float(true_f[m]), "f_hat": fh, "labelled": labelled,
                     "correct": bool(nearest == matched[m]), "present": bool(present),
                     "ferr": abs(fh - true_f[m]) if labelled else np.nan, "mac": mac})
    return {"rows": rows, "check": {"split": ts, "sample": name, **chk}, "support": sup, "t_sim": t_sim,
            "timing": {"split": ts, "sample": name, "n_deck": int(deck.sum()), "solve_s": t_solve, "sim_s": t_sim,
                       "fdd_s": t_fdd, "total_s": time.time() - t_all}}


def pick(df: pd.DataFrame, chosen: dict) -> pd.DataFrame:
    """The chosen settings' rows (E19's selection, c_fdd.pick), layout `all`."""
    keep = df.method.isin(["given", "template"])
    for meth, v in chosen.items():
        lam_ok = (df.lam.fillna(-1) == v["lam"]) if meth != "rank" else True
        keep |= (df.method == meth) & (df.theta == v["theta"]) & lam_ok
    return df[keep]


def run_set(ts: str, items: list, workers: int, fprior) -> tuple[pd.DataFrame, list, list]:
    rows, checks, timing = [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(fprior,)) as ex:      # a fresh pool per set
        for i, r in enumerate(ex.map(run_one, items, chunksize=2), 1):
            rows += r["rows"]
            checks.append(r["check"])
            timing.append(r["timing"])
            if i % 50 == 0 or i == len(items):
                print(f"  [{ts} {i}/{len(items)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    return pick(pd.DataFrame(rows), settings()), checks, timing


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["fail"] = (~rows.correct.astype(bool)) | (rows.mac < 0.5)
    g = rows.groupby(["split", "method", "mode"]).agg(n=("mac", "size"), mac=("mac", "mean"), identified=("correct", "mean"),
                                                      fail_rate=("fail", "mean"), ferr_mean_hz=("ferr", "mean")).reset_index()
    a = rows.groupby(["split", "method"]).agg(n=("mac", "size"), mac=("mac", "mean"), identified=("correct", "mean"),
                                              fail_rate=("fail", "mean"), ferr_mean_hz=("ferr", "mean")).reset_index()
    a["mode"] = "all"
    return pd.concat([g, a], ignore_index=True)


def gate_b(workers: int, fprior) -> dict:
    """Reproduce T5's stored FDD rows on 40 paper structures (10 per girder count) with the paper's record."""
    t5 = pd.read_csv(T5_RES / "fdd_rows.csv")
    t5 = t5[(t5.split == "paper") & (t5.layout == "all")].copy()
    lst = K.read_list(K.TEST_LIST)
    sel = [x for g in C.NG_VALUES for x in [q for q in lst if f"_Ng{g}_" in q][:10]]
    spec_paper = {"set": "paper", "idx": -1, "seed": 12345, "t_total": 60.0, "alpha": 0.0, "noise_seed": None, "col": 0.0,
                  "nb_p": 0.0, "rho": 0.0, "nb_seed": None, "c_seed": None, "draws": {"white_base": 12345}}
    items = [("paper", n, i, spec_paper, str(C.POP_BROADBAND), False) for i, n in enumerate(sel)]
    t0 = time.time()
    rows, checks, _ = run_set("paper", items, workers, fprior)
    j = t5.merge(rows, on=["sample", "method", "mode"], suffixes=("_t5", "_y"))
    t5k = t5[t5["sample"].isin(sel)]
    out = {"structures": len(sel), "rows_t5": int(len(t5k)), "rows_mine": int(len(rows)), "rows_matched": int(len(j)),
           "max_abs_mac_diff": float(np.nanmax(np.abs(j.mac_t5 - j.mac_y))),
           "max_abs_fhat_diff": float(np.nanmax(np.abs(j.f_hat_t5.fillna(-1) - j.f_hat_y.fillna(-1)))),
           "flag_disagreements": int(((j.correct_t5 != j.correct_y) | (j.labelled_t5 != j.labelled_y)).sum()),
           "x_psd_maxdiff": float(max(c["x_psd_maxdiff"] for c in checks)),
           "freq_maxdiff_hz": float(max(c["freq_maxdiff_hz"] for c in checks)),
           "mean_mac_population_t5": float(t5k[t5k.method == "population"].mac.mean()),
           "mean_mac_population_mine": float(rows[rows.method == "population"].mac.mean()),
           "seconds": time.time() - t0}
    out["pass"] = bool(out["rows_matched"] == out["rows_t5"] == out["rows_mine"] and out["max_abs_mac_diff"] <= 1e-6
                       and out["max_abs_fhat_diff"] <= 1e-6 and out["flag_disagreements"] == 0
                       and out["x_psd_maxdiff"] <= PSD_TOL)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="fixed random subset of N of the 500 test structures")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--gate-b", action="store_true")
    ap.add_argument("--time", action="store_true", help="time 8 structures of paper_varexc and test_nb, write nothing")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FDD_DATA.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    fprior = E19.freq_prior()
    print(f"frequency prior from {len(fprior.samples)} training decks, {time.time() - t_start:.0f} s", flush=True)
    if a.gate_b:
        g = gate_b(a.workers, fprior)
        path = RES / "fdd_checks.json"
        cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        cur["gate_b_reproduces_T5"] = g
        path.write_text(json.dumps(cur, indent=1), encoding="utf-8")
        print(json.dumps(g, indent=1))
        print("GATE B PASS" if g["pass"] else "GATE B FAIL")
        return 0 if g["pass"] else 1
    if a.time:
        for ts in ("paper_varexc", "test_nb"):
            nm = names(None)[:8]
            _, ck, tm = run_set(ts, [(ts, n, i, None, str(set_dir(ts)), i == 0) for i, n in enumerate(nm)], 8, fprior)
            print(ts, pd.DataFrame(tm)[["n_deck", "solve_s", "sim_s", "fdd_s", "total_s"]].describe().loc[["mean", "max"]].round(2).to_string())
            print(pd.DataFrame(ck)[["x_psd_maxdiff", "freq_maxdiff_hz", "n_support_ok"]].describe().loc[["max"]].to_string())
            print([c.get("edge_maxdiff") for c in ck])
        return 0
    nm = names(a.n)
    print(f"{len(nm)} structures per set, {len(a.sets)} sets, {a.workers} workers", flush=True)
    all_checks, all_timing = [], []
    for ts in a.sets:
        resume = FDD_DATA / f"{ts}_rows_n{len(nm)}.csv.gz"
        if resume.exists():
            print(f"[{ts}] resume file found, skipped", flush=True)
            continue
        t0 = time.time()
        items = [(ts, n, i, None, str(set_dir(ts)), i % EDGE_EVERY == 0) for i, n in enumerate(nm)]
        rows, ck, tm = run_set(ts, items, a.workers, fprior)
        rows.to_csv(resume, index=False)
        pd.DataFrame(ck).to_csv(FDD_DATA / f"{ts}_checks_n{len(nm)}.csv", index=False)
        pd.DataFrame(tm).to_csv(FDD_DATA / f"{ts}_timing_n{len(nm)}.csv", index=False)
        print(f"[{ts}] done in {(time.time() - t0) / 60:.1f} min", flush=True)

    rows = pd.concat([pd.read_csv(FDD_DATA / f"{ts}_rows_n{len(nm)}.csv.gz") for ts in SETS
                      if (FDD_DATA / f"{ts}_rows_n{len(nm)}.csv.gz").exists()], ignore_index=True)
    ck = pd.concat([pd.read_csv(FDD_DATA / f"{ts}_checks_n{len(nm)}.csv") for ts in SETS
                    if (FDD_DATA / f"{ts}_checks_n{len(nm)}.csv").exists()], ignore_index=True)
    tm = pd.concat([pd.read_csv(FDD_DATA / f"{ts}_timing_n{len(nm)}.csv") for ts in SETS
                    if (FDD_DATA / f"{ts}_timing_n{len(nm)}.csv").exists()], ignore_index=True)
    rows.to_csv(RES / "fdd_rows.csv.gz", index=False)
    summ = summarise(rows)
    summ.to_csv(RES / "fdd_summary.csv", index=False)
    tm.groupby("split").agg(n=("total_s", "size"), solve_s_mean=("solve_s", "mean"), sim_s_mean=("sim_s", "mean"),
                            fdd_s_mean=("fdd_s", "mean"), total_s_mean=("total_s", "mean"),
                            total_s_median=("total_s", "median")).reset_index().to_csv(RES / "fdd_timing.csv", index=False)
    path = RES / "fdd_checks.json"
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    per_set = {ts: {"n": int(len(q)), "x_psd_maxdiff": float(q.x_psd_maxdiff.max()), "freq_maxdiff_hz": float(q.freq_maxdiff_hz.max()),
                    "graph_equal_all": bool(q.graph_equal.all()), "support_count_ok_all": bool(q.n_support_ok.all()),
                    "edge_maxdiff": float(q.edge_maxdiff.max()), "n_edge_checked": int(q.edge_maxdiff.notna().sum())}
               for ts, q in ck.groupby("split")}
    cur.update({"settings": settings(), "n_structures_per_set": len(nm), "subset_seed": SUBSET_SEED if len(nm) < 500 else None,
                "subset_names_first5": nm[:5], "gate_a_per_set": per_set,
                "gate_a_pass": bool(all(v["x_psd_maxdiff"] <= PSD_TOL and v["freq_maxdiff_hz"] <= PSD_TOL and v["graph_equal_all"]
                                        and v["support_count_ok_all"] and v["edge_maxdiff"] <= EDGE_TOL for v in per_set.values()))})
    path.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    print(json.dumps(cur["gate_a_per_set"], indent=1))
    print(summ[(summ["mode"] == "all") & (summ.method == "population")].round(3).to_string())
    print(f"done in {(time.time() - t_start) / 60:.1f} min")
    return 0 if cur["gate_a_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
