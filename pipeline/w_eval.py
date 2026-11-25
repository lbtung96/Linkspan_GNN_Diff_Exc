"""T21 - score the four GraphSAGE arms like T16 scored its EdgeGAT arms, and contrast them.

    python tools/run_stage.py pipeline/w_eval.py [--workers 8] [--gate-only] [--skip-real]

Synthetic (best-validation checkpoint, CPU, 2 torch threads, a fresh process pool per batch; the scoring is
p_eval.score's, with the layer chosen by the arm): paper_varexc (primary), fresh_test, paper.  Per structure
and mode: MAC, signed cosine, frequency error, the prediction's RMS.

Real bridges (zero-shot; p_eval.real_zeroshot's inputs: Phase P field inputs, hybrid graphs, SSI labels and
FE targets, torch's default threads as s5): every arm; edge inputs per mode exactly as T16 built them.

Gate e (eval_gates.json), required before the tables are written:
  T16's ec_t16_orient_signinv and ec_t16_cohorient_signinv, re-scored by THIS code (EdgeGAT branch), reproduce
  T16's eval_summary.csv (every mean, <= 1e-8) and T16's real_zeroshot.csv rows (mac_ssi, mac_fe_det exactly).
The T16 arms in the tables and contrasts are T16's own stored per-structure rows (they are not retrained).

Writes results/T21_graphsage_screen/: eval_per_sample.csv, eval_summary.csv, eval_contrasts.csv,
train_summary.csv, real_zeroshot.csv, real_summary.csv, eval_gates.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import w_common as W

P, K, C = W.P, W.K, W.C
MODES = C.MODE_NAMES
SETS = ("paper_varexc", "fresh_test", "paper")
GATE_TOL = 1e-8


def set_files(ts: str) -> list[Path]:
    names = K.read_list(K.TEST_LIST)
    if ts == "paper_varexc":
        return [K.T11_TEST / n for n in names]
    if ts == "paper":
        return [C.POP_BROADBAND / n for n in names]
    import c_rescore as CR
    return CR.set_files(ts)


def score(task: tuple) -> list[dict]:
    """p_eval.score, with the layer chosen by the arm (EdgeGAT branch: p_eval's code unchanged)."""
    net, ts = task
    import torch
    import EdgeGATConv_Modal_GNN as eg
    import GraphSAGE_Modal_GNN as gs

    torch.set_num_threads(2)
    arm = W.ALL[net]
    rd = K.EC_RUNS / net
    info = json.loads((rd / "run_summary.json").read_text(encoding="utf-8"))
    if info["edge_feature_mode"] != arm["edge"]:
        raise RuntimeError(f"{net}: run edge mode {info['edge_feature_mode']} != {arm['edge']}")
    ck = rd / "checkpoints" / "best_model.pt"
    files = set_files(ts)
    if arm["arch"] == "edgegat":
        P.install_for(arm)
        model, ckpt = eg.load_trained_model_checkpoint(ck, device=torch.device("cpu"))
        ds = eg.Phase2AEdgeDataset(files, edge_feature_mode=arm["edge"], shape_target_mode="signed",
                                   expected_n_modes=4)
    else:
        model, ckpt = gs.load_trained_model_checkpoint(ck, device=torch.device("cpu"))
        ds = gs.Phase1NPZDataset(files, 400, 4, edge_feature_mode=arm["edge"], shape_target_mode="signed")
    model.eval()
    stats = gs.FrequencyNormalizationStats(freq_mean_hz=np.asarray(ckpt["freq_mean_hz"], np.float32),
                                           freq_std_hz=np.asarray(ckpt["freq_std_hz"], np.float32))
    rows = []
    with torch.no_grad():
        for i, f in enumerate(files):
            g, ft = ds[i]
            o = model(g, g.ndata["x"], g.edata["edge_x"])
            p, y = o.pred_mode_shape_abs.numpy().astype(np.float64), g.ndata["y"].numpy().astype(np.float64)
            fp = gs.denormalize_frequency_predictions(o.pred_freq, stats).numpy().reshape(-1)
            r = {"test_set": ts, "run": net, "sample": f.name, "Ng": int(f.name.split("_Ng")[1][0])}
            for j, m in enumerate(MODES):
                c = float(p[:, j] @ y[:, j] / (np.linalg.norm(p[:, j]) * np.linalg.norm(y[:, j]) + 1e-12))
                r[f"mac_{m}"], r[f"cos_{m}"] = c * c, c
                r[f"rms_{m}"] = float(np.sqrt(np.mean(p[:, j] ** 2)))
                r[f"freq_abs_err_{m}_hz"] = float(abs(fp[j] - float(ft[j])))
            r["mac_mean"] = float(np.mean([r[f"mac_{m}"] for m in MODES]))
            r["freq_mae_hz"] = float(np.mean([r[f"freq_abs_err_{m}_hz"] for m in MODES]))
            rows.append(r)
    return rows


def score_all(tasks: list[tuple], workers: int, t0: float) -> list[dict]:
    """A fresh process pool per batch (CLAUDE.md: never max_tasks_per_child)."""
    rows = []
    for i in range(0, len(tasks), workers):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for rr in ex.map(score, tasks[i:i + workers]):
                rows += rr
                print(f"[eval] {rr[0]['test_set']:<13} {rr[0]['run']:<32} MAC {np.mean([r['mac_mean'] for r in rr]):.4f}  "
                      f"T1 {np.mean([r['mac_T1'] for r in rr]):.3f}  ({time.time() - t0:.0f} s)", flush=True)
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["test_set"], r["run"]) for r in rows}, key=lambda k: (SETS.index(k[0]), list(W.ALL).index(k[1])))
    for ts, run in keys:
        g = [r for r in rows if r["test_set"] == ts and r["run"] == run]
        s = {"test_set": ts, "run": run, "label": W.ALL[run]["label"], "arch": W.ALL[run]["arch"], "n": len(g)}
        for m in MODES:
            s[f"mac_{m}"] = float(np.mean([r[f"mac_{m}"] for r in g]))
        v = np.array([r["mac_mean"] for r in g])
        s["mac_mean"] = float(v.mean())
        s["mac_mean_lo"], s["mac_mean_hi"] = K.bootstrap_ci(v)
        s["freq_mae_hz"] = float(np.mean([r["freq_mae_hz"] for r in g]))
        for m in MODES:
            s[f"rms_ratio_{m}_to_B1"] = float(np.mean([r[f"rms_{m}"] for r in g]) / np.mean([r["rms_B1"] for r in g]))
        out.append(s)
    return out


def contrasts(rows: list[dict]) -> list[dict]:
    out = []
    for ts in ("paper_varexc", "fresh_test"):
        for a, b, lab in W.CONTRASTS:
            ra = {r["sample"]: r for r in rows if r["test_set"] == ts and r["run"] == a}
            rb = {r["sample"]: r for r in rows if r["test_set"] == ts and r["run"] == b}
            common = sorted(set(ra) & set(rb))
            if not common:
                continue
            row = {"test_set": ts, "contrast": lab, "a": a, "b": b, "n": len(common)}
            for col in ("mac_mean", "mac_B1", "mac_T1", "mac_B2", "mac_T2", "freq_mae_hz"):
                d = np.array([ra[s][col] - rb[s][col] for s in common])
                lo, hi = K.bootstrap_ci(d)
                row[f"d_{col}"], row[f"d_{col}_lo"], row[f"d_{col}_hi"] = float(d.mean()), lo, hi
            out.append(row)
    return out


def t16_rows() -> list[dict]:
    """T16's stored per-structure rows of the four EdgeGAT twins, numbers as floats."""
    keep = set(W.EDGEGAT)
    out = []
    for r in K.read_csv(W.T16_RESULTS / "eval_per_sample.csv"):
        if r["run"] in keep:
            out.append({k: (v if k in ("test_set", "run", "sample") else float(v)) for k, v in r.items()})
    return out


def real_scores(nets: list[str]) -> list[dict]:
    import s5_zeroshot as S5
    import fr_edge_modes
    import GraphSAGE_Modal_GNN as gs

    fr_edge_modes.install()
    data = S5.load_structures()
    ori = {}
    for s, d in data.items():
        pkg = np.load(S5.GRAPH_ROOT / s / "graph_package.npz", allow_pickle=False)
        if not np.array_equal(pkg["edge_index"].astype(np.int64), d["ei"]):
            raise RuntimeError(f"{s}: graph_package edge_index differs from the s5 inputs")
        ori[s] = fr_edge_modes.orientation({"edge_attr_geom": pkg["edge_attr_geom"]})
    rows = []
    for net in nets:
        mode = W.ALL[net]["edge"]
        dd = {}
        for s, d in data.items():
            ea = {"cpsd_full": d["ea"], "geom_orient": ori[s], "zero": np.zeros((d["ea"].shape[0], 2), np.float32),
                  W.COH_ORIENT: np.hstack([d["ea"], ori[s]]).astype(np.float32)}[mode]
            dd[s] = {**d, "ea": ea}
        loader = gs.load_trained_model_checkpoint if W.ALL[net]["arch"] == "graphsage" else None
        rr = S5.evaluate(K.EC_RUNS / net, "best_model", dd, net, C.SEED, loader=loader)
        for r in rr:
            r["edge_feature_mode"] = mode
        rows += rr
        print(f"[real] {net:<32} MAC vs SSI {np.mean([r['mac_ssi'] for r in rr]):.3f}  "
              f"vs FE {np.mean([r['mac_fe_det'] for r in rr]):.3f}", flush=True)
    return rows


def real_summary(rows: list[dict], nets: list[str]) -> list[dict]:
    rs = []
    for n in nets:
        g = [r for r in rows if r["arm"] == n]
        rs.append({"run": n, "label": W.ALL[n]["label"], "arch": W.ALL[n]["arch"],
                   "mac_ssi_mean": float(np.mean([r["mac_ssi"] for r in g])),
                   "mac_fe_mean": float(np.mean([r["mac_fe_det"] for r in g])),
                   **{f"mac_ssi_{m}": float(np.mean([r["mac_ssi"] for r in g if r["mode"] == m])) for m in MODES},
                   **{f"mac_fe_{m}": float(np.mean([r["mac_fe_det"] for r in g if r["mode"] == m])) for m in MODES}})
    return rs


def gate_e(workers: int, t0: float, skip_real: bool) -> tuple[dict, list[dict]]:
    """T16's two reference arms re-scored by this code reproduce T16's tables."""
    tasks = [(n, ts) for ts in SETS for n in W.GATE_REFS]
    rows = score_all(tasks, workers, t0)
    summ = summarise(rows)
    ref = {(r["test_set"], r["run"]): r for r in K.read_csv(W.T16_RESULTS / "eval_summary.csv")}
    cols = [f"mac_{m}" for m in MODES] + ["mac_mean", "freq_mae_hz"]
    syn = {}
    for s in summ:
        t = ref[(s["test_set"], s["run"])]
        d = max(abs(s[c] - float(t[c])) for c in cols)
        syn[f"{s['test_set']}/{s['run']}"] = {"max_abs_diff": d, "mean_mac_mine": s["mac_mean"],
                                              "mean_mac_t16": float(t["mac_mean"]), "pass": bool(d <= GATE_TOL)}
    t16 = {(r["test_set"], r["run"], r["sample"]): r for r in K.read_csv(W.T16_RESULTS / "eval_per_sample.csv")
           if r["run"] in W.GATE_REFS}
    per = max(abs(r["mac_mean"] - float(t16[(r["test_set"], r["run"], r["sample"])]["mac_mean"])) for r in rows)
    out = {"synthetic": {"rows": syn, "max_abs_diff_per_structure_mac_mean": per,
                         "pass": bool(len(syn) == 6 and all(v["pass"] for v in syn.values()))}}
    if not skip_real:
        rr = real_scores(list(W.GATE_REFS))
        ref_r = K.read_csv(W.T16_RESULTS / "real_zeroshot.csv")
        real = {}
        for net in W.GATE_REFS:
            a = [r for r in rr if r["arm"] == net]
            b = [r for r in ref_r if r["arm"] == net]
            same = [(r["structure"], r["mode"]) for r in a] == [(r["structure"], r["mode"]) for r in b]
            md = (max(max(abs(float(x["mac_ssi"]) - float(y["mac_ssi"])), abs(float(x["mac_fe_det"]) - float(y["mac_fe_det"])))
                      for x, y in zip(a, b)) if same else None)
            real[net] = {"rows": len(a), "max_abs_diff_mac_ssi_fe": md, "pass": bool(same and len(a) == 36 and md == 0.0)}
        out["real"] = {"rows": real, "pass": all(v["pass"] for v in real.values())}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--gate-only", action="store_true")
    a = ap.parse_args()
    W.T21_RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gate, _ = gate_e(a.workers, t0, a.skip_real)
    K.write_json(W.T21_RESULTS / "eval_gates.json", {"e_scoring_reproduces_t16": gate, "pass": gate["pass"]})
    print(json.dumps(gate, indent=1))
    if not gate["pass"]:
        print("GATE E FAIL: tables not written")
        return 1
    if a.gate_only:
        return 0
    miss = [n for n in W.ARMS if not (K.EC_RUNS / n / "checkpoints" / "best_model.pt").exists()]
    if miss:
        raise SystemExit(f"missing checkpoints: {miss}")
    rows = score_all([(n, ts) for ts in SETS for n in W.ARMS], a.workers, t0)
    K.write_csv(W.T21_RESULTS / "eval_per_sample.csv", rows)
    allrows = rows + t16_rows()
    summ = summarise(allrows)
    K.write_csv(W.T21_RESULTS / "eval_summary.csv", summ)
    K.write_csv(W.T21_RESULTS / "eval_contrasts.csv", contrasts(allrows))
    tr = []
    for n in W.ARMS:
        s = json.loads((K.EC_RUNS / n / "run_summary.json").read_text(encoding="utf-8"))
        tr.append({"run": n, "edge_feature_mode": s["edge_feature_mode"], "shape_loss": s["shape_loss"],
                   "epochs": s["epochs"], "best_epoch": s["best_epoch"], "best_val_loss": s["best_val_loss"],
                   "final_train_loss_total": s["final_train_loss_total"], "final_val_loss_total": s["final_val_loss_total"],
                   "train_time_s": s["train_time_s"], "threads": s["threads"]})
    K.write_csv(W.T21_RESULTS / "train_summary.csv", tr)
    gates = {"e_scoring_reproduces_t16": gate}
    if not a.skip_real:
        nets = list(W.ARMS)
        rr = real_scores(nets)
        K.write_csv(W.T21_RESULTS / "real_zeroshot.csv", rr)
        rs = real_summary(rr, nets)
        t16r = {r["run"]: r for r in K.read_csv(W.T16_RESULTS / "real_summary.csv")}
        for n in W.EDGEGAT:                      # T16's own stored real rows for the EdgeGAT twins
            g = [r for r in K.read_csv(W.T16_RESULTS / "real_zeroshot.csv") if r["arm"] == n]
            rs.append({"run": n, "label": W.ALL[n]["label"], "arch": "edgegat",
                       "mac_ssi_mean": float(t16r[n]["mac_ssi_mean"]), "mac_fe_mean": float(t16r[n]["mac_fe_mean"]),
                       **{f"mac_ssi_{m}": float(t16r[n][f"mac_ssi_{m}"]) for m in MODES},
                       **{f"mac_fe_{m}": float(np.mean([float(r["mac_fe_det"]) for r in g if r["mode"] == m])) for m in MODES}})
        K.write_csv(W.T21_RESULTS / "real_summary.csv", rs)
    gates["pass"] = all(v["pass"] for v in gates.values() if isinstance(v, dict))
    K.write_json(W.T21_RESULTS / "eval_gates.json", gates)
    for s in summ:
        print(f"{s['test_set']:<13} {s['run']:<32} MAC {s['mac_mean']:.3f} B1 {s['mac_B1']:.3f} T1 {s['mac_T1']:.3f} "
              f"B2 {s['mac_B2']:.3f} T2 {s['mac_T2']:.3f} f {s['freq_mae_hz']:.3f}")
    return 0 if gates["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
