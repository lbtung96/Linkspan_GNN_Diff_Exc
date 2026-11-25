"""T22 - excitation study, scoring.  Batch 1 (K = 1 vs K = 4 records, results/T22_excitation_study/K1_vs_K4/, 12
networks, 3 test sets) and phase 2a (30 networks, 13 test sets, results/T22_excitation_study/).

    python tools/run_stage.py pipeline/y_eval.py --gate            # batch-1 gate (c): T16's two networks re-scored (writes K1_vs_K4/)
    python tools/run_stage.py pipeline/y_eval.py [--workers 10]    # phase 2a: all 30 networks x 13 sets + real bridges

T16 / T17 scoring code (p_eval.score / summarise / real_zeroshot), unchanged: best-validation checkpoint, CPU,
2 torch threads per synthetic scoring process; MAC over every graph node, per mode; frequency MAE; real bridges
zero-shot through s5_zeroshot with torch's default threads (the T16 / T17 convention).

Networks (12): K x edge input x seed, with K = 4 seed 123 being T16's ec_t16_cohorient_signinv /
ec_t16_orient_signinv (not retrained).
Synthetic sets: paper_varexc (primary; the 500 paper test structures, each under its own record, T11),
fresh_test (T5: 500 new structures, one new shared record), paper_varexc_T120 (the same 500 structures and
seeds as paper_varexc, 120 s records, T13).
Real bridges: the nine, Phase P inputs, MAC vs SSI and vs the FE target, frequency MAE vs SSI.

Gate (c): T16's two seed-123 networks re-scored here reproduce T16's eval_summary.csv rows, eval_per_sample.csv
rows and real_zeroshot.csv rows exactly (--gate: on T16's own three sets; the full run re-checks the two sets
it shares with T16, and the real rows).

Batch-1 tables (results/T22_excitation_study/K1_vs_K4/, written by the 2026-11-25 run, never rewritten by phase 2a):
eval_per_sample.csv, eval_summary.csv (per run),
eval_seeds.csv (mean, SD, min, max over seeds per arm x set), eval_contrasts.csv (paired, structure-wise seed
means, bootstrap 95 %), real_zeroshot.csv, real_summary.csv (per run), real_seeds.csv, real_per_bridge.csv,
real_contrasts.csv, training_summary.csv, eval_gates.json.

Phase 2a (the default run, results/T22_excitation_study/).  Networks (30): training arm K1, K4 (batch 1), T120, noise,
mixed (y_train.RUNS2) x edge input (cpsd_full_orient, geom_orient) x seeds 123-125.  Test sets (13): the three above
plus the ten data/T22 sets (test_T30, test_noise_a020 / a050 / a100, test_col1, test_col2, test_nb, test_rho05, test_rho09,
test_rho10), all the 500 paper test structures under their own records.  Real bridges for all 30 (same code and thread
convention as batch 1).
Gate (c): the 12 batch-1 networks re-scored here reproduce K1_vs_K4's eval_per_sample / eval_summary / real_zeroshot rows
exactly (max abs difference 0.0), checked in memory at full precision, and T16's two seed-123 networks reproduce T16's.
Tables: eval_summary.csv (run x set), eval_per_sample.csv.gz (mac / frequency columns at 7 significant digits),
eval_cross.csv (training arm x edge input x set, seed mean / SD / min / max), contrasts_train.csv (arm - K1, same edge input,
per set; `kind` marks the primary and the matched conditions), contrasts_robust.csv (each condition - paper_varexc, per arm and
edge input), real_zeroshot.csv, real_summary.csv, real_seeds.csv, real_per_bridge.csv, real_contrasts.csv,
training_summary.csv, eval_gates.json.  Contrasts: each structure's metric is averaged over the three seeds of an arm
first, then the difference is bootstrapped over the 500 structures (95 %, 2000 resamples; T17's procedure).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p_common as P  # noqa: E402
import p_eval as PE  # noqa: E402
import y_train as Y  # noqa: E402

K, C = P.K, P.C
MODES = C.MODE_NAMES
SETS_B1 = ("paper_varexc", "fresh_test", "paper_varexc_T120")
T22_TEST = ("test_T30", "test_noise_a020", "test_noise_a050", "test_noise_a100", "test_col1", "test_col2", "test_nb",
            "test_rho05", "test_rho09", "test_rho10")
SETS = SETS_B1 + T22_TEST
T16_SETS = ("paper_varexc", "fresh_test", "paper")
T16_REFS = tuple(Y.T16_NAME.values())
SET_DIRS = {"paper_varexc": K.T11_TEST, "paper_varexc_T120": K.sdir("paper_varexc_T120"),
            **{k: Y.T22_DATA / k / "samples" for k in T22_TEST}}
RES = Y.K1K4_RESULTS                  # batch 1 (only --gate writes here)
RES2 = Y.T22_RESULTS                  # phase 2a
ALL = {**Y.ALL_RUNS, **Y.RUNS2}       # the 30 networks
TRAIN_ARMS = ("K1", "K4", "T120", "noise", "mixed")
EDGE_ARMS = tuple(Y.BASE_ARMS)
# condition -> factor (test-side robustness; the reference is paper_varexc: white, 60 s, independent supports)
FACTOR = {"test_T30": "length", "paper_varexc_T120": "length", "test_noise_a020": "noise", "test_noise_a050": "noise",
          "test_noise_a100": "noise", "test_col1": "colour", "test_col2": "colour", "test_nb": "colour",
          "test_rho05": "correlation", "test_rho09": "correlation", "test_rho10": "correlation"}
ROBUST_ORDER = ("test_T30", "paper_varexc_T120", "test_noise_a020", "test_noise_a050", "test_noise_a100", "test_col1",
                "test_col2", "test_nb", "test_rho05", "test_rho09", "test_rho10")
# the condition each arm was trained for (training-side contrasts, "matched")
MATCHED = {"K4": (), "T120": ("paper_varexc_T120",), "noise": ("test_noise_a020",),
           "mixed": ("test_col1", "test_col2", "test_nb", "test_rho05", "test_rho09")}
SYN_COLS = ["mac_mean"] + [f"mac_{m}" for m in MODES] + ["freq_mae_hz"]

# the T22 runs join p_common's arm table in memory (so p_eval.score finds them), in every process
P.ALL.update({n: {kk: v[kk] for kk in ("edge", "loss", "amp", "label")} for n, v in {**Y.ALL_RUNS, **Y.RUNS2}.items()})


def _set_files(ts: str) -> list[Path]:
    if ts in SET_DIRS:
        files = [SET_DIRS[ts] / n for n in K.read_list(K.TEST_LIST)]
        miss = [f for f in files if not f.exists()]
        if miss:
            raise RuntimeError(f"{len(miss)} {ts} samples missing, e.g. {miss[0]}")
        return files
    if ts == "paper":
        return [C.POP_BROADBAND / n for n in K.read_list(K.TEST_LIST)]
    import c_rescore as CR
    return CR.set_files(ts)


PE.SETS = SETS + ("paper",)     # p_eval.summarise orders rows by this tuple
PE.set_files = _set_files      # p_eval.score resolves its files through this name (paper_varexc_T120 is new to it)


def score(task: tuple) -> list[dict]:
    return PE.score(task)


def score_all(nets: list[str], sets: tuple, workers: int) -> list[dict]:
    rows, t0 = [], time.time()
    for ts in sets:                     # a fresh pool per batch (never max_tasks_per_child, CLAUDE.md rule)
        with ProcessPoolExecutor(max_workers=min(workers, len(nets))) as ex:
            for rr in ex.map(score, [(n, ts) for n in nets]):
                rows += rr
                print(f"[eval] {rr[0]['test_set']:<18} {rr[0]['run']:<42} MAC {np.mean([r['mac_mean'] for r in rr]):.4f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
    return rows


# ------------------------------------------------------------------ gate (c)
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _max_diff(a: list[dict], b: list[dict], key: tuple) -> dict:
    """Largest absolute difference over the numeric columns of two row lists matched on `key` columns."""
    da = {tuple(r[k] for k in key): r for r in a}
    db = {tuple(r[k] for k in key): r for r in b}
    common = sorted(set(da) & set(db))
    md, worst = 0.0, None
    for kk in common:
        for col, va in da[kk].items():
            x, y = _num(va), _num(db[kk].get(col))
            if x is None or y is None:
                if col in db[kk] and str(va) != str(db[kk][col]) and col not in ("label", "arm", "run", "seed"):
                    return {"rows": len(common), "max_abs_diff": None, "pass": False, "why": f"{kk} {col}: {va!r} vs {db[kk][col]!r}"}
                continue
            d = abs(x - y)
            if d > md:
                md, worst = d, (kk, col)
    return {"rows": len(common), "rows_a": len(da), "rows_b": len(db), "max_abs_diff": md, "worst": worst,
            "pass": bool(common) and len(da) == len(db) == len(common) and md == 0.0}


def check_t16(rows: list[dict], real_rows: list[dict] | None, sets: tuple) -> dict:
    ref_ps = [r for r in K.read_csv(P.T16_RESULTS / "eval_per_sample.csv") if r["run"] in T16_REFS and r["test_set"] in sets]
    mine_ps = [r for r in rows if r["run"] in T16_REFS and r["test_set"] in sets]
    ref_sm = [r for r in K.read_csv(P.T16_RESULTS / "eval_summary.csv") if r["run"] in T16_REFS and r["test_set"] in sets]
    mine_sm = [r for r in PE.summarise(mine_ps) if r["test_set"] in sets]
    out = {"sets": list(sets),
           "per_sample": _max_diff(mine_ps, ref_ps, ("test_set", "run", "sample")),
           "summary": _max_diff(mine_sm, ref_sm, ("test_set", "run"))}
    if real_rows is not None:
        ref = [r for r in K.read_csv(P.T16_RESULTS / "real_zeroshot.csv") if r["arm"] in T16_REFS]
        mine = [r for r in real_rows if r["arm"] in T16_REFS]
        out["real_zeroshot"] = _max_diff(mine, ref, ("arm", "structure", "mode"))
        out["real_zeroshot"]["pass"] = out["real_zeroshot"]["pass"] and len(mine) == len(ref) == 72
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def gate(workers: int) -> int:
    nets = list(T16_REFS)
    rows = score_all(nets, T16_SETS, workers)
    rr, _ = PE.real_zeroshot(nets)               # torch's default threads, as T16 / T17
    g = check_t16(rows, rr, T16_SETS)
    RES.mkdir(parents=True, exist_ok=True)
    K.write_json(RES / "eval_gate_c.json", g)
    print(json.dumps(g, indent=1, default=str))
    print("GATE C PASS" if g["pass"] else "GATE C FAIL")
    return 0 if g["pass"] else 1


# ------------------------------------------------------------------ tables
def meta(run: str) -> dict:
    a = ALL[run]
    return {"train_arm": a["train_arm"], "K": a["K"], "base_arm": a["arm"], "train_seed": a["seed"]}


def sd(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if v.size > 1 else float("nan")


def seed_table(summ: list[dict]) -> list[dict]:
    """Per (set, training arm, edge input): mean, SD (ddof 1), min and max over the seeds' per-run means."""
    out = []
    for ts in SETS:
        for ta in TRAIN_ARMS:
            for arm in EDGE_ARMS:
                ss = [s for s in summ if s["test_set"] == ts and s["train_arm"] == ta and s["base_arm"] == arm]
                if not ss:
                    continue
                r = {"test_set": ts, "train_arm": ta, "arm": arm, "n_seeds": len(ss)}
                for col in SYN_COLS:
                    v = np.array([s[col] for s in ss])
                    r[col], r[f"{col}_sd"], r[f"{col}_min"], r[f"{col}_max"] = float(v.mean()), sd(v), float(v.min()), float(v.max())
                out.append(r)
    return out


def struct_table(rows: list[dict]) -> dict:
    """(set, training arm, edge input) -> (sorted sample names, {column: per-structure mean over the arm's seeds})."""
    by: dict = {}
    for r in rows:
        a = ALL[r["run"]]
        by.setdefault((r["test_set"], a["train_arm"], a["arm"]), {}).setdefault(r["sample"], []).append(r)
    out = {}
    for key, d in by.items():
        names = sorted(d)
        out[key] = (names, {c: np.array([np.mean([r[c] for r in d[n]]) for n in names]) for c in SYN_COLS})
    return out


def _delta(ma: dict, mb: dict) -> dict:
    r = {}
    for c in SYN_COLS:
        d = ma[c] - mb[c]
        lo, hi = K.bootstrap_ci(d)
        r[f"d_{c}"], r[f"d_{c}_lo"], r[f"d_{c}_hi"] = float(d.mean()), lo, hi
    r["frac_structures_a_better_mac"] = float(np.mean(ma["mac_mean"] > mb["mac_mean"]))
    return r


def contrast_train(st: dict) -> list[dict]:
    """Each arm minus K1 (same edge input) on every set; kind = primary (paper_varexc) / matched / other."""
    out = []
    for arm in EDGE_ARMS:
        for ta in TRAIN_ARMS[1:]:
            for ts in SETS:
                if (ts, ta, arm) not in st or (ts, "K1", arm) not in st:
                    continue
                na, ma = st[(ts, ta, arm)]
                nb, mb = st[(ts, "K1", arm)]
                if na != nb:
                    continue
                kind = "primary" if ts == "paper_varexc" else ("matched" if ts in MATCHED[ta] else "other")
                out.append({"arm": arm, "train_arm": ta, "reference": "K1", "test_set": ts, "kind": kind,
                            "n_structures": len(na), **_delta(ma, mb)})
    return out


def contrast_robust(st: dict) -> list[dict]:
    """Each test condition minus paper_varexc, per training arm and edge input (positive = better than the reference)."""
    out = []
    for arm in EDGE_ARMS:
        for ta in TRAIN_ARMS:
            nb, mb = st[("paper_varexc", ta, arm)]
            for ts in ROBUST_ORDER:
                na, ma = st[(ts, ta, arm)]
                if na != nb:
                    continue
                out.append({"arm": arm, "train_arm": ta, "test_set": ts, "factor": FACTOR[ts], "reference": "paper_varexc",
                            "n_structures": len(na), **_delta(ma, mb)})
    return out


def write_per_sample_gz(path: Path, rows: list[dict]) -> None:
    """The per-structure scores of every (run, set), mac and frequency columns at 7 significant digits (the contrasts
    are computed from the full-precision rows in memory)."""
    import csv
    import gzip

    cols = ["test_set", "run", "sample", "Ng"] + [f"mac_{m}" for m in MODES] + ["mac_mean", "freq_mae_hz"]
    with gzip.open(path, "wt", newline="", encoding="utf-8", compresslevel=9) as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] if isinstance(r[c], (str, int)) else f"{r[c]:.7g}" for c in cols])


def real_tables(rr: list[dict], nets: list[str]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    rs = []
    for n in nets:
        g = [r for r in rr if r["arm"] == n]
        ae = lambda rows: [abs(float(r["pred_freq_hz"]) - float(r["ssi_freq_hz"])) for r in rows]
        rs.append({"run": n, **meta(n), "mac_ssi_mean": float(np.mean([r["mac_ssi"] for r in g])),
                   "mac_fe_mean": float(np.mean([r["mac_fe_det"] for r in g])),
                   **{f"mac_ssi_{m}": float(np.mean([r["mac_ssi"] for r in g if r["mode"] == m])) for m in MODES},
                   **{f"mac_fe_{m}": float(np.mean([r["mac_fe_det"] for r in g if r["mode"] == m])) for m in MODES},
                   "freq_mae_vs_ssi_hz": float(np.mean(ae(g))),
                   **{f"freq_mae_vs_ssi_{m}_hz": float(np.mean(ae([r for r in g if r["mode"] == m]))) for m in MODES}})
    cols = (["mac_ssi_mean", "mac_fe_mean"] + [f"mac_ssi_{m}" for m in MODES] + [f"mac_fe_{m}" for m in MODES]
            + ["freq_mae_vs_ssi_hz"])
    seeds = []
    for ta in TRAIN_ARMS:
        for arm in EDGE_ARMS:
            ss = [s for s in rs if s["train_arm"] == ta and s["base_arm"] == arm]
            r = {"train_arm": ta, "arm": arm, "n_seeds": len(ss)}
            for c in cols:
                v = np.array([s[c] for s in ss])
                r[c], r[f"{c}_sd"], r[f"{c}_min"], r[f"{c}_max"] = float(v.mean()), sd(v), float(v.min()), float(v.max())
            seeds.append(r)
    bridges = sorted({r["structure"] for r in rr})
    pb = []
    for ta in TRAIN_ARMS:
        for arm in EDGE_ARMS:
            nn = [n for n in nets if ALL[n]["train_arm"] == ta and ALL[n]["arm"] == arm]
            for b in bridges:
                g = [r for r in rr if r["arm"] in nn and r["structure"] == b]
                row = {"train_arm": ta, "arm": arm, "bridge": b, "mac_ssi_mean": float(np.mean([r["mac_ssi"] for r in g])),
                       "mac_fe_mean": float(np.mean([r["mac_fe_det"] for r in g]))}
                for m in MODES:
                    row[f"mac_ssi_{m}"] = float(np.mean([r["mac_ssi"] for r in g if r["mode"] == m]))
                row["freq_mae_vs_ssi_hz"] = float(np.mean([abs(float(r["pred_freq_hz"]) - float(r["ssi_freq_hz"])) for r in g]))
                pb.append(row)
    con = []
    pcols = ["mac_ssi_mean", "mac_fe_mean"] + [f"mac_ssi_{m}" for m in MODES] + ["freq_mae_vs_ssi_hz"]
    for arm in EDGE_ARMS:
        ref = {r["bridge"]: r for r in pb if r["train_arm"] == "K1" and r["arm"] == arm}
        for ta in TRAIN_ARMS[1:]:
            a = {r["bridge"]: r for r in pb if r["train_arm"] == ta and r["arm"] == arm}
            for col in pcols:
                d = np.array([a[x][col] - ref[x][col] for x in bridges])
                lower_better = col.startswith("freq")
                con.append({"arm": arm, "train_arm": ta, "reference": "K1", "metric": col, "arm_minus_K1_mean": float(d.mean()),
                            "sd_over_bridges": sd(d), "n_bridges_arm_better": int((d < 0).sum() if lower_better else (d > 0).sum()),
                            "n_bridges_arm_worse": int((d > 0).sum() if lower_better else (d < 0).sum()), "n_bridges": len(bridges)})
            for x in bridges:
                con.append({"arm": arm, "train_arm": ta, "reference": "K1", "metric": f"bridge:{x}",
                            "arm_minus_K1_mean": a[x]["mac_ssi_mean"] - ref[x]["mac_ssi_mean"],
                            "arm_mac_ssi": a[x]["mac_ssi_mean"], "K1_mac_ssi": ref[x]["mac_ssi_mean"]})
    return rs, seeds, pb, con


def training_table() -> list[dict]:
    launch = {}
    for p in (RES / "train_launch.json", RES2 / "train_launch.json"):
        if p.exists():
            launch.update(json.loads(p.read_text(encoding="utf-8")))
    out = []
    for n, a in ALL.items():
        s = json.loads((K.EC_RUNS / n / "run_summary.json").read_text(encoding="utf-8"))
        out.append({"run": n, "train_arm": a["train_arm"], "arm": a["arm"], "seed": a["seed"], "reused_T16": a["reused"],
                    "best_epoch": s["best_epoch"], "best_val_loss": s["best_val_loss"],
                    "train_time_s": s["train_time_s"], "launch_wall_s": launch.get(n, {}).get("wall_s", "")})
    return out


def gate_c(rows: list[dict], summ: list[dict], rr: list[dict]) -> dict:
    """The 12 batch-1 networks re-scored here against K1_vs_K4's committed tables (full precision, in memory)."""
    b1 = set(Y.ALL_RUNS)
    mine_ps = [r for r in rows if r["run"] in b1 and r["test_set"] in SETS_B1]
    ref_ps = K.read_csv(RES / "eval_per_sample.csv")
    mine_sm = [r for r in summ if r["run"] in b1 and r["test_set"] in SETS_B1]
    ref_sm = K.read_csv(RES / "eval_summary.csv")
    mine_rr = [r for r in rr if r["arm"] in b1]
    ref_rr = K.read_csv(RES / "real_zeroshot.csv")
    g = {"reference": "results/T22_excitation_study/K1_vs_K4 (committed 2026-11-25)",
         "per_sample": _max_diff(mine_ps, ref_ps, ("test_set", "run", "sample")),
         "summary": _max_diff(mine_sm, ref_sm, ("test_set", "run")),
         "real_zeroshot": _max_diff(mine_rr, ref_rr, ("arm", "structure", "mode"))}
    g["real_zeroshot"]["pass"] = bool(g["real_zeroshot"]["pass"] and len(mine_rr) == len(ref_rr) == 432)
    g["per_sample"]["pass"] = bool(g["per_sample"]["pass"] and len(mine_ps) == len(ref_ps) == 18000)
    g["summary"]["pass"] = bool(g["summary"]["pass"] and len(mine_sm) == len(ref_sm) == 36)
    g["pass"] = all(v["pass"] for v in g.values() if isinstance(v, dict))
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    if a.gate:
        return gate(a.workers)
    nets = list(ALL)
    miss = [n for n in nets if not (K.EC_RUNS / n / "checkpoints" / "best_model.pt").exists()]
    if miss:
        raise SystemExit(f"missing checkpoints: {miss}")
    RES2.mkdir(parents=True, exist_ok=True)
    rows = score_all(nets, SETS, a.workers)
    summ = [{**s, **meta(s["run"])} for s in PE.summarise(rows)]
    K.write_csv(RES2 / "eval_summary.csv", summ)
    write_per_sample_gz(RES2 / "eval_per_sample.csv.gz", rows)
    cross = seed_table(summ)
    K.write_csv(RES2 / "eval_cross.csv", cross)
    st = struct_table(rows)
    ct, cr = contrast_train(st), contrast_robust(st)
    K.write_csv(RES2 / "contrasts_train.csv", ct)
    K.write_csv(RES2 / "contrasts_robust.csv", cr)

    rr, _ = PE.real_zeroshot(nets)               # torch's default threads (T16 / T17 convention)
    for r in rr:
        r.update(meta(r["arm"]))
    K.write_csv(RES2 / "real_zeroshot.csv", rr)
    rs, seeds, pb, con = real_tables(rr, nets)
    K.write_csv(RES2 / "real_summary.csv", rs)
    K.write_csv(RES2 / "real_seeds.csv", seeds)
    K.write_csv(RES2 / "real_per_bridge.csv", pb)
    K.write_csv(RES2 / "real_contrasts.csv", con)
    K.write_csv(RES2 / "training_summary.csv", training_table())

    gates = {"c_batch1_rescored": gate_c(rows, summ, rr),
             "t16_refs_rescored": check_t16(rows, rr, ("paper_varexc", "fresh_test"))}
    gates["pass"] = bool(gates["c_batch1_rescored"]["pass"] and gates["t16_refs_rescored"]["pass"])
    K.write_json(RES2 / "eval_gates.json", gates)
    print(json.dumps(gates, indent=1, default=str))
    for s in cross:
        if s["test_set"] in ("paper_varexc", "paper_varexc_T120", "test_noise_a020", "test_col1"):
            print(f"[cross] {s['test_set']:<18} {s['train_arm']:<6} {s['arm']:<18} MAC {s['mac_mean']:.3f} +- {s['mac_mean_sd']:.3f} "
                  f"({s['mac_mean_min']:.3f}-{s['mac_mean_max']:.3f})  f {s['freq_mae_hz']:.3f}")
    for s in seeds:
        print(f"[real]  {s['train_arm']:<6} {s['arm']:<18} vs SSI {s['mac_ssi_mean']:.3f} +- {s['mac_ssi_mean_sd']:.3f}  vs FE {s['mac_fe_mean']:.3f}")
    return 0 if gates["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
