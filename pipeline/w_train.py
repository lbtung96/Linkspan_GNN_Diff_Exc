"""T21 - train the four GraphSAGE arms (400 epochs, sign-invariant loss) through fr_train.train.

    python tools/run_stage.py pipeline/w_train.py --check
    python tools/run_stage.py pipeline/w_train.py --launch

--check   (results/T21_graphsage_screen/train_checks.json), must pass before --launch.  fr_train and the
          GraphSAGE library were edited for T21 (record pools, sign-invariant loss, the 802-d edge mode), so:
  a  old path unchanged: the archive's four GraphSAGE jobs (paper pool, MSE, one record) through fr_train, 3
     epochs: training_history.csv equals the archived runs/paper run's first 3 epochs number for number.
  b  pool wrapper: GraphSAGE on T11's N600 pool, 2 epochs, plain trainer vs record pools with K = 1 and with
     K = 4 copies of the same pool: history, best_model.pt and last_model.pt bit-identical.  Two set-ups:
     geom_orient with MSE, and the new cpsd_full_orient with the sign-invariant loss.
  c  802-d edges: GraphSAGE's cpsd_full_orient equals EdgeGAT's for the same sample, and equals the 800-d
     coherency followed by the 2-d orientation; the dataset graphs carry them; the dimension is 802; the
     other modes' dimensions are unchanged.
  d  the sign-invariant loss through GraphSAGE's loss call equals a brute-force minimum over sign choices
     (the loss is the library's, shared with EdgeGAT; this checks the GraphSAGE call passes batch_num_nodes).
--launch  the four arms in parallel, 2 threads each, logs in logs/T21_train_<arm>.log.
--job     one arm in this process (what --launch runs).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import w_common as W

P, K, H, C = W.P, W.K, W.H, W.C
THREADS = 2
PAPER_GS_JOBS = ("graphsage_noedge_signed_N600", "graphsage_cpsd8_signed_N600",
                 "graphsage_cpsdfull_signed_N600", "graphsage_geomorient_signed_N600")
# (edge mode, loss) set-ups of gate b
B_SETUPS = {"geomorient_mse": ("geom_orient", "mse"), "cohorient_signinv": (W.COH_ORIENT, "signinv")}


def make_job(name: str, epochs: int | None = None):
    import fr_train
    a = W.ARMS[name]
    return fr_train.Job(name, "graphsage", 600, a["edge"], epochs=W.EPOCHS if epochs is None else epochs,
                        seed=W.SEED, note=W.note(name), shape_loss=P.shape_loss(a))


def run_arm(name: str, threads: int, epochs: int | None) -> int:
    import fr_train
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    pools = [Path(p) for p in W.POOLS]
    for k, p in enumerate(pools):
        need = K.read_list(K.TRAIN600) + (K.read_list(K.VAL600) if k == 0 else [])
        miss = [s for s in need if not (p / s).exists()]
        if miss:
            raise SystemExit(f"{p}: {len(miss)} samples missing, e.g. {miss[0]}")
    return fr_train.train(make_job(name), threads=threads, resume_every=25, epochs=epochs, run_root=K.EC_RUNS,
                          train_list=K.TRAIN600, val_list=K.VAL600, pool=pools[0], pools=pools,
                          epoch_seed=K.EPOCH_SEED)


# ------------------------------------------------------------------ gate jobs (subprocesses)
def gate_run(spec: str) -> int:
    """spec: 'a:<paper job>' or 'b:<setup>:<plain|K1|K4>'."""
    import fr_train
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))
    parts = spec.split(":")
    if parts[0] == "a":
        return fr_train.train(fr_train.jobs()[parts[1]], threads=THREADS, resume_every=25, epochs=3,
                              run_root=W.T21_GATES / "a")
    _, setup, variant = parts
    edge, loss = B_SETUPS[setup]
    pool = K.T11_TRAINVAL
    pools = {"plain": None, "K1": [pool], "K4": [pool] * 4}[variant]
    job = fr_train.Job(f"g_{setup}_{variant}", "graphsage", 600, edge, epochs=400, seed=W.SEED, shape_loss=loss,
                       note="T21 trainer gate")
    return fr_train.train(job, threads=THREADS, resume_every=25, epochs=2, run_root=W.T21_GATES / "b",
                          train_list=K.TRAIN600, val_list=K.VAL600, pool=pool, pools=pools,
                          epoch_seed=K.EPOCH_SEED)


def run_parallel(cmds: dict[str, list[str]], logdir: Path, limit: int) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
           "OPENBLAS_NUM_THREADS": str(THREADS), "PYTHONIOENCODING": "utf-8"}
    logdir.mkdir(parents=True, exist_ok=True)
    res, running, queue = {}, {}, list(cmds)
    while queue or running:
        while queue and len(running) < limit:
            n = queue.pop(0)
            log = logdir / f"T21_gate_{n.replace(':', '_')}.log"
            fh = log.open("w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), *cmds[n]], cwd=str(C.REPO),
                                 env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[n] = (p, fh, time.time())
        time.sleep(2)
        for n in [n for n, (p, _f, _t) in running.items() if p.poll() is not None]:
            p, fh, t0 = running.pop(n)
            fh.close()
            res[n] = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1)}
            print(f"[gate job] {n}: rc {p.returncode}, {res[n]['wall_s']:.0f} s", flush=True)
    return res


# ------------------------------------------------------------------ checks
def check_ab() -> tuple[dict, dict]:
    import t_gates
    import k_train
    shutil.rmtree(W.T21_GATES, ignore_errors=True)
    cmds = {f"a:{j}": ["--gate-job", f"a:{j}"] for j in PAPER_GS_JOBS}
    for s in B_SETUPS:
        for v in ("plain", "K1", "K4"):
            cmds[f"b:{s}:{v}"] = ["--gate-job", f"b:{s}:{v}"]
    res = run_parallel(cmds, W.T21_LOGS, limit=5)
    a_out = {"rule": "first 3 epochs of training_history.csv equal number for number (t_gates.HIST_KEYS)",
             "runs": {}}
    for j in PAPER_GS_JOBS:
        r = res[f"a:{j}"]
        cmp = (t_gates.same_history(W.T21_GATES / "a" / j / "training_history.csv",
                                    C.RUNS / j / "training_history.csv", 3) if r["rc"] == 0 else {"pass": False})
        a_out["runs"][j] = {**r, "reference": f"runs/paper/{j}", **cmp}
    a_out["pass"] = all(v["pass"] for v in a_out["runs"].values())
    b_out = {"rule": "plain vs K1 vs K4 copies of one pool: history, best_model.pt and last_model.pt identical",
             "setups": {}}
    for s in B_SETUPS:
        base = W.T21_GATES / "b" / f"g_{s}_plain"
        entry = {}
        for v in ("K1", "K4"):
            d = W.T21_GATES / "b" / f"g_{s}_{v}"
            if res[f"b:{s}:{v}"]["rc"] or res[f"b:{s}:plain"]["rc"]:
                entry[v] = {"pass": False}
                continue
            h = t_gates.same_history(d / "training_history.csv", base / "training_history.csv", 2)
            wb = k_train.same_weights(d / "checkpoints" / "best_model.pt", base / "checkpoints" / "best_model.pt")
            wl = k_train.same_weights(d / "checkpoints" / "last_model.pt", base / "checkpoints" / "last_model.pt")
            draws = K.read_csv(d / "variant_draws.csv")
            entry[v] = {"history": h, "best_model": wb, "last_model": wl, "draws_logged": len(draws),
                        "pass": bool(h["pass"] and wb["pass"] and wl["pass"] and len(draws) == 2)}
        b_out["setups"][s] = {"edge": B_SETUPS[s][0], "loss": B_SETUPS[s][1], **entry,
                              "pass": all(entry[v]["pass"] for v in ("K1", "K4"))}
    b_out["pass"] = all(v["pass"] for v in b_out["setups"].values())
    return a_out, b_out


def check_edges() -> dict:
    import torch
    import EdgeGATConv_Modal_GNN as eg
    import GraphSAGE_Modal_GNN as gs
    import fr_edge_modes
    names = K.read_list(K.TRAIN600)[:6]
    rows = []
    for i, n in enumerate(names):
        pool = P.POOLS_K4[i % 4]                       # across the four record pools
        with np.load(pool / n, allow_pickle=True) as d:
            data = {k: d[k] for k in d.files}
        g_ = gs._resolve_edge_attr_array(data, W.COH_ORIENT)
        e_ = eg._resolve_edge_attr_array(data, W.COH_ORIENT)
        rows.append({
            "sample": n, "shape": list(g_.shape), "dtype": str(g_.dtype),
            "equals_edgegat": bool(g_.shape == e_.shape and g_.dtype == e_.dtype and np.array_equal(g_, e_)),
            "is_coherency_then_orientation": bool(
                g_.shape[1] == 802 and np.array_equal(g_[:, :800], gs._resolve_edge_attr_array(data, "cpsd_full"))
                and np.array_equal(g_[:, :800], np.asarray(data["edge_attr_cpsd_full"], np.float32))
                and np.array_equal(g_[:, 800:], fr_edge_modes.orientation(data)))})
    # the dataset carries them, as EdgeGAT's does
    files = [P.POOLS_K4[1] / n for n in names[:2]]
    ds_g = gs.Phase1NPZDataset(files, 400, 4, edge_feature_mode=W.COH_ORIENT, shape_target_mode="signed")
    ds_e = eg.Phase2AEdgeDataset(files, edge_feature_mode=W.COH_ORIENT, shape_target_mode="signed",
                                 expected_n_modes=4)
    ds_ok = all(torch.equal(ds_g.graphs[i].edata["edge_x"], ds_e.graphs[i].edata["edge_x"])
                and torch.equal(ds_g.graphs[i].ndata["x"], ds_e.graphs[i].ndata["x"])
                and torch.equal(ds_g.graphs[i].ndata["y"], ds_e.graphs[i].ndata["y"]) for i in range(2))
    dims = {m: gs._edge_feature_dim_for_mode(m) for m in ("zero", "geom", "cpsd", "cpsd_full", "geom_orient",
                                                          W.COH_ORIENT)}
    dims_ok = dims == {"zero": 2, "geom": 2, "cpsd": 8, "cpsd_full": 800, "geom_orient": 2, W.COH_ORIENT: 802}
    ok = all(r["equals_edgegat"] and r["is_coherency_then_orientation"] for r in rows) and ds_ok and dims_ok
    return {"samples": rows, "dataset_edge_x_node_x_y_equal_edgegat_dataset": bool(ds_ok), "dims": dims,
            "dims_as_before_plus_802": bool(dims_ok), "pass": bool(ok)}


def check_loss() -> dict:
    """GraphSAGE's loss call with shape_loss='signinv' (gs._compute_multitask_loss, as fr_train calls it)."""
    import torch
    import torch.nn as nn
    import GraphSAGE_Modal_GNN as gs
    g = torch.Generator().manual_seed(0)
    bnn = torch.tensor([3, 5, 4])
    p = torch.randn(12, 4, generator=g)
    y = torch.randn(12, 4, generator=g)
    seg = np.repeat(np.arange(3), bnn.numpy())
    best = np.inf
    for signs in itertools.product((1.0, -1.0), repeat=12):
        s = np.array(signs).reshape(3, 4)[seg]
        best = min(best, float(((p.numpy() - s * y.numpy()) ** 2).sum()))
    best /= p.numel()
    out = gs.ModalGNNOutput(pred_mode_shape_abs=p, pred_freq=torch.zeros(3, 4))
    stats = gs.FrequencyNormalizationStats(freq_mean_hz=np.zeros(4, np.float32), freq_std_hz=np.ones(4, np.float32))
    tot, shp, frq, _ = gs._compute_multitask_loss(out, y, torch.zeros(3, 4), loss_fn=nn.MSELoss(),
                                                 enable_freq_multitask=True, freq_loss_weight=0.25,
                                                 freq_stats=stats, shape_loss="signinv", batch_num_nodes=bnn)
    mse = gs._compute_multitask_loss(out, y, torch.zeros(3, 4), loss_fn=nn.MSELoss(), enable_freq_multitask=True,
                                     freq_loss_weight=0.25, freq_stats=stats, shape_loss="mse")[1]
    ok = abs(float(shp) - best) < 1e-6 and float(shp) <= float(mse) + 1e-9
    return {"signinv_through_gs_loss_call": float(shp), "brute_force": best, "mse": float(mse), "pass": bool(ok)}


def checks() -> int:
    W.T21_RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"c_edges": check_edges(), "d_loss": check_loss()}
    out["a_old_path"], out["b_pool_wrapper"] = check_ab()
    out["pass"] = all(v["pass"] for v in out.values())
    K.write_json(W.T21_RESULTS / "train_checks.json", out)
    print(json.dumps(out, indent=1, default=str)[:6000])
    print("CHECKS PASS" if out["pass"] else "CHECKS FAIL")
    return 0 if out["pass"] else 1


def launch(names: list[str]) -> int:
    chk = json.loads((W.T21_RESULTS / "train_checks.json").read_text(encoding="utf-8"))
    if not chk.get("pass"):
        raise SystemExit("train_checks.json does not pass")
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
           "OPENBLAS_NUM_THREADS": str(THREADS), "PYTHONIOENCODING": "utf-8"}
    procs = {}
    for n in names:
        log = W.T21_LOGS / f"T21_train_{n}.log"
        fh = log.open("a", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--job", n], cwd=str(C.REPO),
                             env=env, stdout=fh, stderr=subprocess.STDOUT)
        procs[n] = (p, fh, time.time(), log)
        print(f"[launch] {n} pid {p.pid} -> {log}", flush=True)
    res = {}
    for n, (p, fh, t0, log) in procs.items():
        rc = p.wait()
        fh.close()
        res[n] = {"rc": rc, "wall_s": round(time.time() - t0, 1), "log": str(log.relative_to(C.REPO))}
        print(f"[exit] {n}: rc {rc}, {res[n]['wall_s'] / 60:.1f} min", flush=True)
    K.write_json(W.T21_RESULTS / "train_launch.json", res)
    return 0 if all(v["rc"] == 0 for v in res.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--launch", action="store_true")
    g.add_argument("--job")
    g.add_argument("--gate-job")
    ap.add_argument("--arms", nargs="+", default=list(W.ARMS), choices=list(W.ARMS))
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    if a.check:
        return checks()
    if a.launch:
        return launch(a.arms)
    if a.gate_job:
        return gate_run(a.gate_job)
    return run_arm(a.job, THREADS, a.epochs)


if __name__ == "__main__":
    sys.exit(main())
