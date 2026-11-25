"""T22 - excitation study, scoring (batch 1: K = 1 vs K = 4 records per training structure).

    python tools/run_stage.py pipeline/y_eval.py --gate            # gate (c): T16's two networks re-scored
    python tools/run_stage.py pipeline/y_eval.py [--workers 10]    # the full evaluation (12 networks)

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

Tables (results/T22_excitation_study/K1_vs_K4/): eval_per_sample.csv, eval_summary.csv (per run),
eval_seeds.csv (mean, SD, min, max over seeds per arm x set), eval_contrasts.csv (paired, structure-wise seed
means, bootstrap 95 %), real_zeroshot.csv, real_summary.csv (per run), real_seeds.csv, real_per_bridge.csv,
real_contrasts.csv, training_summary.csv, eval_gates.json.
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
SETS = ("paper_varexc", "fresh_test", "paper_varexc_T120")
T16_SETS = ("paper_varexc", "fresh_test", "paper")
T16_REFS = tuple(Y.T16_NAME.values())
SET_DIRS = {"paper_varexc": K.T11_TEST, "paper_varexc_T120": K.sdir("paper_varexc_T120")}
RES = Y.K1K4_RESULTS
SYN_COLS = ["mac_mean"] + [f"mac_{m}" for m in MODES] + ["freq_mae_hz"]

# the T22 runs join p_common's arm table in memory (so p_eval.score finds them), in every process
P.ALL.update({n: {kk: v[kk] for kk in ("edge", "loss", "amp", "label")} for n, v in Y.ALL_RUNS.items()})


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
    a = Y.ALL_RUNS[run]
    return {"K": a["K"], "base_arm": a["arm"], "train_seed": a["seed"]}


def sd(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if v.size > 1 else float("nan")


def seed_table(summ: list[dict]) -> list[dict]:
    out = []
    for ts in SETS:
        for k in (1, 4):
            for arm in Y.BASE_ARMS:
                ss = [s for s in summ if s["test_set"] == ts and s["K"] == k and s["base_arm"] == arm]
                r = {"test_set": ts, "K": k, "arm": arm, "n_seeds": len(ss)}
                for col in SYN_COLS:
                    v = np.array([s[col] for s in ss])
                    r[col], r[f"{col}_sd"], r[f"{col}_min"], r[f"{col}_max"] = float(v.mean()), sd(v), float(v.min()), float(v.max())
                out.append(r)
    return out


def struct_means(rows: list[dict], ts: str, k: int, arm: str) -> tuple[list[str], dict]:
    """Per structure, each metric averaged over the seeds of one (K, arm) arm."""
    sel = [r for r in rows if r["test_set"] == ts and Y.ALL_RUNS[r["run"]]["K"] == k and Y.ALL_RUNS[r["run"]]["arm"] == arm]
    names = sorted({r["sample"] for r in sel})
    by = {n: [r for r in sel if r["sample"] == n] for n in names}
    return names, {c: np.array([np.mean([r[c] for r in by[n]]) for n in names]) for c in SYN_COLS}


def contrast_table(rows: list[dict]) -> list[dict]:
    out = []
    for ts in ("paper_varexc", "fresh_test", "paper_varexc_T120"):
        cases = []
        for arm in Y.BASE_ARMS:
            cases.append(((1, arm), (4, arm), f"K1 - K4, {Y.ARM_SHORT[arm]}", "K1_minus_K4"))
        for k in (1, 4):
            cases.append(((k, "cohorient_signinv"), (k, "orient_signinv"), f"coherency + orientation - orientation, K = {k}",
                          f"cohorient_minus_orient_K{k}"))
        for (ka, aa), (kb, ab), lab, key in cases:
            na, ma = struct_means(rows, ts, ka, aa)
            nb, mb = struct_means(rows, ts, kb, ab)
            if na != nb or not na:
                continue
            r = {"test_set": ts, "contrast": lab, "key": key, "a": f"K{ka}/{aa}", "b": f"K{kb}/{ab}", "n_structures": len(na)}
            for c in SYN_COLS:
                d = ma[c] - mb[c]
                lo, hi = K.bootstrap_ci(d)
                r[f"d_{c}"], r[f"d_{c}_lo"], r[f"d_{c}_hi"] = float(d.mean()), lo, hi
            r["frac_structures_a_better_mac"] = float(np.mean(ma["mac_mean"] > mb["mac_mean"]))
            out.append(r)
    return out


def real_tables(rr: list[dict], nets: list[str]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    rs = []
    for n in nets:
        g = [r for r in rr if r["arm"] == n]
        fe = [abs(float(r["pred_freq_hz"]) - float(r["ssi_freq_hz"])) for r in g]
        rs.append({"run": n, **meta(n), "mac_ssi_mean": float(np.mean([r["mac_ssi"] for r in g])),
                   "mac_fe_mean": float(np.mean([r["mac_fe_det"] for r in g])),
                   **{f"mac_ssi_{m}": float(np.mean([r["mac_ssi"] for r in g if r["mode"] == m])) for m in MODES},
                   "freq_mae_vs_ssi_hz": float(np.mean(fe)),
                   **{f"freq_mae_vs_ssi_{m}_hz": float(np.mean([abs(float(r["pred_freq_hz"]) - float(r["ssi_freq_hz"]))
                                                                  for r in g if r["mode"] == m])) for m in MODES}})
    cols = ["mac_ssi_mean", "mac_fe_mean"] + [f"mac_ssi_{m}" for m in MODES] + ["freq_mae_vs_ssi_hz"]
    seeds = []
    for k in (1, 4):
        for arm in Y.BASE_ARMS:
            ss = [s for s in rs if s["K"] == k and s["base_arm"] == arm]
            r = {"K": k, "arm": arm, "n_seeds": len(ss)}
            for c in cols:
                v = np.array([s[c] for s in ss])
                r[c], r[f"{c}_sd"], r[f"{c}_min"], r[f"{c}_max"] = float(v.mean()), sd(v), float(v.min()), float(v.max())
            seeds.append(r)
    # per bridge: mean over modes, then over seeds; per mode too
    bridges = sorted({r["structure"] for r in rr})
    pb = []
    for k in (1, 4):
        for arm in Y.BASE_ARMS:
            nn = [n for n in nets if Y.ALL_RUNS[n]["K"] == k and Y.ALL_RUNS[n]["arm"] == arm]
            for b in bridges:
                g = [r for r in rr if r["arm"] in nn and r["structure"] == b]
                row = {"K": k, "arm": arm, "bridge": b, "mac_ssi_mean": float(np.mean([r["mac_ssi"] for r in g])),
                       "mac_fe_mean": float(np.mean([r["mac_fe_det"] for r in g]))}
                for m in MODES:
                    row[f"mac_ssi_{m}"] = float(np.mean([r["mac_ssi"] for r in g if r["mode"] == m]))
                row["freq_mae_vs_ssi_hz"] = float(np.mean([abs(float(r["pred_freq_hz"]) - float(r["ssi_freq_hz"])) for r in g]))
                pb.append(row)
    con = []
    for arm in Y.BASE_ARMS:
        a = {r["bridge"]: r for r in pb if r["K"] == 1 and r["arm"] == arm}
        b = {r["bridge"]: r for r in pb if r["K"] == 4 and r["arm"] == arm}
        for col in ["mac_ssi_mean", "mac_fe_mean"] + [f"mac_ssi_{m}" for m in MODES] + ["freq_mae_vs_ssi_hz"]:
            d = np.array([a[x][col] - b[x][col] for x in bridges])
            better = int((d < 0).sum()) if col.startswith("freq") else int((d > 0).sum())
            con.append({"arm": arm, "metric": col, "K1_minus_K4_mean": float(d.mean()), "sd_over_bridges": sd(d),
                        "n_bridges_K1_better": better, "n_bridges": len(bridges), "n_bridges_K1_worse":
                        int((d > 0).sum()) if col.startswith("freq") else int((d < 0).sum())})
        for x in bridges:
            con.append({"arm": arm, "metric": f"bridge:{x}", "K1_minus_K4_mean": a[x]["mac_ssi_mean"] - b[x]["mac_ssi_mean"],
                        "K1_mac_ssi": a[x]["mac_ssi_mean"], "K4_mac_ssi": b[x]["mac_ssi_mean"]})
    return rs, seeds, pb, con


def training_table() -> list[dict]:
    launch = {}
    p = RES / "train_launch.json"
    if p.exists():
        launch = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for n, a in Y.ALL_RUNS.items():
        s = json.loads((K.EC_RUNS / n / "run_summary.json").read_text(encoding="utf-8"))
        out.append({"run": n, "K": a["K"], "arm": a["arm"], "seed": a["seed"], "reused_T16": a["reused"],
                    "best_epoch": s["best_epoch"], "best_val_loss": s["best_val_loss"],
                    "train_time_s": s["train_time_s"], "launch_wall_s": launch.get(n, {}).get("wall_s", "")})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    if a.gate:
        return gate(a.workers)
    nets = list(Y.ALL_RUNS)
    miss = [n for n in nets if not (K.EC_RUNS / n / "checkpoints" / "best_model.pt").exists()]
    if miss:
        raise SystemExit(f"missing checkpoints: {miss}")
    RES.mkdir(parents=True, exist_ok=True)
    rows = score_all(nets, SETS, a.workers)
    K.write_csv(RES / "eval_per_sample.csv", rows)
    summ = [{**s, **meta(s["run"])} for s in PE.summarise(rows)]
    K.write_csv(RES / "eval_summary.csv", summ)
    K.write_csv(RES / "eval_seeds.csv", seed_table(summ))
    K.write_csv(RES / "eval_contrasts.csv", contrast_table(rows))

    rr, _ = PE.real_zeroshot(nets)               # torch's default threads (T16 / T17 convention)
    for r in rr:
        r.update(meta(r["arm"]))
    K.write_csv(RES / "real_zeroshot.csv", rr)
    rs, seeds, pb, con = real_tables(rr, nets)
    K.write_csv(RES / "real_summary.csv", rs)
    K.write_csv(RES / "real_seeds.csv", seeds)
    K.write_csv(RES / "real_per_bridge.csv", pb)
    K.write_csv(RES / "real_contrasts.csv", con)
    K.write_csv(RES / "training_summary.csv", training_table())

    gates = {"t16_refs_rescored": check_t16(rows, rr, ("paper_varexc", "fresh_test"))}
    gates["pass"] = gates["t16_refs_rescored"]["pass"]
    K.write_json(RES / "eval_gates.json", gates)
    print(json.dumps(gates, indent=1, default=str))
    for s in seed_table(summ):
        print(f"[seeds] {s['test_set']:<18} K{s['K']} {s['arm']:<18} MAC {s['mac_mean']:.3f} +- {s['mac_mean_sd']:.3f} "
              f"({s['mac_mean_min']:.3f}-{s['mac_mean_max']:.3f})  f {s['freq_mae_hz']:.3f}")
    for s in seeds:
        print(f"[real]  K{s['K']} {s['arm']:<18} vs SSI {s['mac_ssi_mean']:.3f} +- {s['mac_ssi_mean_sd']:.3f}  vs FE {s['mac_fe_mean']:.3f}")
    return 0 if gates["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
