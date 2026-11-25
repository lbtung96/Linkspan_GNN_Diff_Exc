"""T22 phase 2b - the networks' deck-node MAC and per-mode frequency errors (the network side of the FDD comparison).

    python tools/run_stage.py pipeline/y_deck.py [--workers 10]

FDD (y_fdd.py, as T5's c_fdd.py) scores each mode on the deck nodes: every graph node except the Ng + 2 supports, whose
records are the injected excitation.  y_eval's MAC is over every graph node.  This re-runs y_eval's inference (same nets, same
best-validation checkpoint, CPU, 2 torch threads) and scores each mode on both node sets, as q_template_compare.py did for T17.
Networks: K1 and K4 (12; the FDD comparison), the three noise coherency + orientation networks (the diagnostic of phase 2b) and
the three mixed coherency + orientation networks.  Sets: the 12 FDD sets (the paper's 500 test structures; support masks
from T5's paper_decks.npz, the same structures in every set) and `noise_trainval` restricted to its 92 validation structures
(all-node MAC and frequency errors only; those structures are not in the test list).
Gates: the all-node MAC and frequency MAE recomputed here equal y_eval's eval_per_sample.csv.gz rows (which store 7 significant
digits: relative 1e-6); every support mask has Ng + 2 nodes and the graph's node count.
Writes results/T22_excitation_study/deck_per_sample.csv.gz (per network x set x structure: mac_all_*, mac_deck_*, freq_abs_err_*_hz)
and deck_gates.json.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p_common as P  # noqa: E402
import p_eval as PE  # noqa: E402
import y_eval as YE  # noqa: E402
import y_train as Y  # noqa: E402

K, C, EC = P.K, P.C, P.EC
MODES = list(C.MODE_NAMES)
RES = Y.T22_RESULTS
DECKS = EC.EC_DATA / "T5" / "fdd" / "paper_decks.npz"
FDD_SETS = ("paper_varexc", "paper_varexc_T120") + YE.T22_TEST
ALLSETS = FDD_SETS + ("noise_trainval",)
NETS = [n for n, a in YE.ALL.items() if a["train_arm"] in ("K1", "K4") or
        (a["train_arm"] in ("noise", "mixed") and a["arm"] == "cohorient_signinv")]


def files_for(ts: str) -> list[Path]:
    if ts == "noise_trainval":
        return [Y.T22_DATA / "noise_trainval" / "samples" / n for n in K.read_list(K.VAL600)]
    return YE._set_files(ts)


def mac(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.dot(u, v) ** 2 / (np.dot(u, u) * np.dot(v, v) + 1e-30))


def score_deck(task: tuple) -> list[dict]:
    net, ts = task
    import torch
    import EdgeGATConv_Modal_GNN as eg
    import GraphSAGE_Modal_GNN as gs

    torch.set_num_threads(2)
    arm = P.ALL[net]
    P.install_for(arm)
    rd = K.EC_RUNS / net
    model, ckpt = eg.load_trained_model_checkpoint(rd / "checkpoints" / "best_model.pt", device=torch.device("cpu"))
    model.eval()
    stats = gs.FrequencyNormalizationStats(freq_mean_hz=np.asarray(ckpt["freq_mean_hz"], np.float32),
                                           freq_std_hz=np.asarray(ckpt["freq_std_hz"], np.float32))
    files = files_for(ts)
    D = np.load(DECKS) if ts != "noise_trainval" else None
    ds = eg.Phase2AEdgeDataset(files, edge_feature_mode=arm["edge"], shape_target_mode="signed", expected_n_modes=4)
    rows = []
    with torch.no_grad():
        for i, f in enumerate(files):
            g, ft = ds[i]
            o = model(g, g.ndata["x"], g.edata["edge_x"])
            p, y = o.pred_mode_shape_abs.numpy().astype(np.float64), g.ndata["y"].numpy().astype(np.float64)
            fp = gs.denormalize_frequency_predictions(o.pred_freq, stats).numpy().reshape(-1)
            ng = int(f.name.split("_Ng")[1][0])
            r = {"test_set": ts, "run": net, "sample": f.name, "Ng": ng}
            sup = D[f"support__{f.name}"].astype(bool) if D is not None else None
            r["n_support"] = int(sup.sum()) if sup is not None else -1
            r["mask_matches_graph"] = bool(sup.size == p.shape[0]) if sup is not None else True
            for j, m in enumerate(MODES):
                c = float(p[:, j] @ y[:, j] / (np.linalg.norm(p[:, j]) * np.linalg.norm(y[:, j]) + 1e-12))
                r[f"mac_all_{m}"] = c * c
                r[f"mac_deck_{m}"] = mac(p[~sup, j], y[~sup, j]) if sup is not None and r["mask_matches_graph"] else float("nan")
                r[f"freq_abs_err_{m}_hz"] = float(abs(fp[j] - float(ft[j])))
            rows.append(r)
    return rows


def write_gz(path: Path, df: pd.DataFrame) -> None:
    with gzip.open(path, "wt", newline="", encoding="utf-8", compresslevel=9) as fh:
        df.to_csv(fh, index=False, float_format="%.7g", lineterminator="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for ts in ALLSETS:                         # a fresh pool per batch (never max_tasks_per_child)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for rr in ex.map(score_deck, [(n, ts) for n in NETS]):
                rows += rr
        print(f"[deck] {ts:<18} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    # gates
    ev = pd.read_csv(RES / "eval_per_sample.csv.gz")
    j = df.merge(ev, on=["test_set", "run", "sample"], suffixes=("", "_ev"))
    d_mac = max(float((j[f"mac_all_{m}"] - j[f"mac_{m}"]).abs().max()) for m in MODES)
    rel_f = float(((j[[f"freq_abs_err_{m}_hz" for m in MODES]].mean(axis=1) - j["freq_mae_hz"]).abs() / (j["freq_mae_hz"] + 1e-9)).max())
    mk = df[df.test_set.isin(FDD_SETS)]
    gates = {"rows": int(len(df)), "rows_matched_to_eval": int(len(j)),
             "all_node_mac_vs_y_eval": {"max_abs_diff": d_mac, "pass": d_mac < 2e-6},
             "freq_mae_vs_y_eval": {"max_rel_diff": rel_f, "pass": rel_f < 2e-6},
             "support_masks": {"n_support_eq_ng_plus_2": bool((mk.n_support == mk.Ng + 2).all()),
                               "mask_matches_graph": bool(mk.mask_matches_graph.all())},
             "deck_mac_finite": bool(np.isfinite(mk[[f"mac_deck_{m}" for m in MODES]].to_numpy()).all()),
             "n_networks": len(NETS), "networks": NETS, "seconds": time.time() - t0}
    gates["pass"] = bool(gates["all_node_mac_vs_y_eval"]["pass"] and gates["freq_mae_vs_y_eval"]["pass"]
                         and gates["support_masks"]["n_support_eq_ng_plus_2"] and gates["support_masks"]["mask_matches_graph"]
                         and gates["deck_mac_finite"] and gates["rows_matched_to_eval"] == int((df.test_set != "noise_trainval").sum()))
    RES.mkdir(parents=True, exist_ok=True)
    write_gz(RES / "deck_per_sample.csv.gz", df)
    (RES / "deck_gates.json").write_text(json.dumps(gates, indent=1), encoding="utf-8")
    print(json.dumps(gates, indent=1))
    return 0 if gates["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
