"""T22 - excitation study, training: how many excitation records per training structure (K = 1 vs K = 4).

    python tools/run_stage.py pipeline/y_train.py --gates      # gates (a) and (b), before anything is launched
    python tools/run_stage.py pipeline/y_train.py --launch     # the ten new K1 / K4 runs, in parallel
    python tools/run_stage.py pipeline/y_train.py --gates2     # phase 2a: gates for the three new training pools
    python tools/run_stage.py pipeline/y_train.py --launch2    # phase 2a: the 18 T120 / noise / mixed runs, two waves of 9

Batch 1 (K1_vs_K4).  The design is T16's `cohorient_signinv` and `orient_signinv` arms exactly (EdgeGAT,
sign-invariant loss, N = 600: 508 training and 92 validation structures, 400 epochs, best-validation
checkpoint on the total loss, paper hyperparameters, 2 torch threads), changing only the number of own
excitation records per training structure and the training seed:

  K = 1   the single record r0 (T11 trainval_varexc, base 20261125, 60 s); validation on r0
  K = 4   T16's POOLS_K4 = r0 + T13 rec1, rec2, rec3, one drawn per structure per epoch
          (records.EPOCH_SEED, the same draw for every seed, as in T17); validation on r0
  seeds   123, 124, 125 (torch / numpy; split and data fixed)

K = 4 with seed 123 IS T16's ec_t16_cohorient_signinv / ec_t16_orient_signinv and is not retrained.
New runs (10): K1 x {cohorient, orient} x seeds 123-125, K4 x {cohorient, orient} x seeds 124, 125;
names ec_t22_K{k}_{arm}_N600_s{seed}, in runs/ec/.

This module is self-contained on the committed machinery (p_common, k_train, fr_train, records); later T22
phases extend it.  Gates (results/T22_excitation_study/K1_vs_K4/train_gates.json):
  (a) K = 4, seed 123, 2 epochs, through this module == T16's training_history.csv, first 2 epochs, for both
      edge inputs, 0 differing values;
  (b) K = 1, 2 epochs, through this module == the plain trainer (no record pools) on the same single pool:
      history and best / last weights, 0 differing values, both edge inputs.

Phase 2a (results/T22_excitation_study/): three more training arms, all K = 1 (one record per structure, drawn once),
each with its own validation pool (its own 92 validation structures):

  T120    data/T13/trainval_T120   white, 120 s, the same structures and seed as r0
  noise   data/T22/noise_trainval  r0 + support measurement noise at ALPHA_s = 0.2
  mixed   data/T22/mixed_trainval  r0 with a random colour / correlation / narrowband part per record

18 new runs: {T120, noise, mixed} x {cohorient, orient} x seeds 123-125, names ec_t22_<arm>_<edge arm>_N600_s<seed>.
Gates (--gates2, results/T22_excitation_study/train_gates.json): (a) per pool, 2 epochs through this module == the
plain trainer on that pool (history, best and last weights, both edge inputs); (b) the pool loads 508 / 92 samples,
with node dim 400 and edge dim 802 / 2.  The batch-1 arms and their gates are unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import p_common as P  # noqa: E402

K, H, EC, C = P.K, P.H, P.EC, P.C
THREADS = 2
EPOCHS = 400
SEEDS = (123, 124, 125)
T22_RESULTS = EC.EC_RESULTS / "T22_excitation_study"
K1K4_RESULTS = T22_RESULTS / "K1_vs_K4"
T22_DATA = EC.EC_DATA / "T22"
T22_LOGS = EC.EC / "logs"
T22_GATES = EC.EC_RUNS / "ec_t22_gates"

NEW_POOLS = {"T120": K.sdir("trainval_T120"), "noise": T22_DATA / "noise_trainval" / "samples",
             "mixed": T22_DATA / "mixed_trainval" / "samples"}
POOLS = {4: tuple(P.POOLS_K4), 1: (P.POOLS_K4[0],), **{k: (v,) for k, v in NEW_POOLS.items()}}
BASE_ARMS = {"cohorient_signinv": P.ARMS["ec_t16_cohorient_signinv"], "orient_signinv": P.ARMS["ec_t16_orient_signinv"]}
T16_NAME = {"cohorient_signinv": "ec_t16_cohorient_signinv", "orient_signinv": "ec_t16_orient_signinv"}
ARM_SHORT = {"cohorient_signinv": "coherency + orientation", "orient_signinv": "orientation"}


def run_name(k: int, arm: str, seed: int) -> str:
    return f"ec_t22_K{k}_{arm}_N600_s{seed}"


def _build() -> tuple[dict, dict]:
    """ALL: every network of batch 1 (12); NEW: the ten that are trained here."""
    allr, new = {}, {}
    for k in (1, 4):
        for arm, base in BASE_ARMS.items():
            for s in SEEDS:
                reused = (k == 4 and s == 123)
                name = T16_NAME[arm] if reused else run_name(k, arm, s)
                rec = {**base, "K": k, "arm": arm, "seed": s, "reused": reused, "name": name, "train_arm": f"K{k}",
                       "label": f"{ARM_SHORT[arm]}, K = {k}, seed {s}"}
                allr[name] = rec
                if not reused:
                    new[name] = rec
    return allr, new


ALL_RUNS, RUNS = _build()


def run_name2(pool: str, arm: str, seed: int) -> str:
    return f"ec_t22_{pool}_{arm}_N600_s{seed}"


def _build2() -> dict:
    """Phase 2a: the 18 new runs (K = 1, one record per structure), ordered coherency + orientation first."""
    new = {}
    for arm, base in BASE_ARMS.items():
        for pool in NEW_POOLS:
            for s in SEEDS:
                name = run_name2(pool, arm, s)
                new[name] = {**base, "K": 1, "arm": arm, "seed": s, "reused": False, "name": name, "train_arm": pool,
                             "label": f"{ARM_SHORT[arm]}, {pool}, seed {s}"}
    return new


RUNS2 = _build2()
PHASE2_NOTE = {"T120": "white records of 120 s (T13 trainval_T120; the same structures and seed as r0)",
               "noise": "r0 plus support measurement noise at ALPHA_s 0.2 (T22 noise_trainval)",
               "mixed": "r0 with a random colour / correlation / narrowband part per record (T22 mixed_trainval)"}


def note2(name: str) -> str:
    a = RUNS2[name]
    return (f"T22 phase 2a: {ARM_SHORT[a['arm']]}; edges {a['edge']}, sign-invariant loss; N 600, 400 epochs, seed {a['seed']}; "
            f"K = 1, {PHASE2_NOTE[a['train_arm']]}; validation on the same pool's own validation structures")


def note(name: str) -> str:
    a = RUNS[name]
    return (f"T22 K1 vs K4: {ARM_SHORT[a['arm']]}; edges {a['edge']}, sign-invariant loss; N 600, 400 epochs, seed {a['seed']}; "
            f"{a['K']} own record(s) per training structure ({'T11 trainval r0 only' if a['K'] == 1 else 'T16 pools r0 + T13 rec1-3'}), "
            f"validation on r0")


def train_run(name: str, arm: dict, seed: int, k: int, epochs: int | None, run_root: Path, note_: str,
              plain: bool = False) -> int:
    """One EdgeGAT run.  plain=True: no record pools at all (the reference of gate b); otherwise K pools."""
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))
    import k_train

    if Path(run_root).resolve() == C.RUNS.resolve():
        raise SystemExit("refusing to train into the paper's runs/")
    pools = list(POOLS[k])
    return k_train.run_one(name, THREADS, epochs, Path(run_root), pools[0], None if plain else pools, K.TRAIN600,
                           K.VAL600, arm["edge"], 600, note_, seed=seed, shape_loss=P.shape_loss(arm),
                           node_feature_mode=P.node_feature_mode(arm), job_epochs=EPOCHS)


def run_job(name: str) -> int:
    a = RUNS[name] if name in RUNS else RUNS2[name]
    pool_key = a["train_arm"] if name in RUNS2 else a["K"]
    tr, va = K.read_list(K.TRAIN600), K.read_list(K.VAL600)
    for i, p in enumerate(POOLS[pool_key]):
        need = tr + (va if i == 0 else [])
        miss = [s for s in need if not (Path(p) / s).exists()]
        if miss:
            raise SystemExit(f"{p}: {len(miss)} samples missing, e.g. {miss[0]}")
    return train_run(name, a, a["seed"], pool_key, None, K.EC_RUNS, note(name) if name in RUNS else note2(name))


def gate_job(spec: str) -> int:
    """spec = '<tag>:<K>:<arm>:<plain 0/1>'; 2 epochs into runs/ec/ec_t22_gates, seed 123."""
    tag, k, arm, plain = spec.split(":")
    return train_run(tag, BASE_ARMS[arm], 123, int(k) if k.isdigit() else k, 2, T22_GATES, "T22 trainer gate",
                     plain=bool(int(plain)))


def _env() -> dict:
    return {**os.environ, "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
            "OPENBLAS_NUM_THREADS": str(THREADS), "PYTHONIOENCODING": "utf-8"}


def _spawn(cmds: dict[str, list[str]], logs: dict[str, Path]) -> dict:
    procs = {}
    for n, cmd in cmds.items():
        fh = logs[n].open("a", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), *cmd], cwd=str(C.REPO), env=_env(),
                             stdout=fh, stderr=subprocess.STDOUT)
        procs[n] = (p, fh, time.time(), logs[n])
        print(f"[launch] {n} pid {p.pid} -> {logs[n]}", flush=True)
    res = {}
    for n, (p, fh, t0, log) in procs.items():
        rc = p.wait()
        fh.close()
        res[n] = {"rc": rc, "wall_s": round(time.time() - t0, 1), "log": str(log.relative_to(C.REPO))}
        print(f"[exit] {n}: rc {rc}, {res[n]['wall_s'] / 60:.1f} min", flush=True)
    return res


def gates() -> int:
    import k_train
    import t_gates
    T22_LOGS.mkdir(parents=True, exist_ok=True)
    K1K4_RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for arm in BASE_ARMS:
        jobs[f"g_a_K4_{arm}"] = f"g_a_K4_{arm}:4:{arm}:0"
        jobs[f"g_b_K1_{arm}"] = f"g_b_K1_{arm}:1:{arm}:0"
        jobs[f"g_b_plain_{arm}"] = f"g_b_plain_{arm}:1:{arm}:1"
    for n in jobs:
        shutil.rmtree(T22_GATES / n, ignore_errors=True)
    res = _spawn({n: ["--gate-job", s] for n, s in jobs.items()}, {n: T22_LOGS / f"T22_gate_{n}.log" for n in jobs})
    out = {"threads": THREADS, "a_k4_vs_t16": {}, "b_k1_vs_plain": {}}
    for arm in BASE_ARMS:
        n = f"g_a_K4_{arm}"
        if res[n]["rc"]:
            out["a_k4_vs_t16"][arm] = {**res[n], "pass": False}
        else:
            cmp = t_gates.same_history(T22_GATES / n / "training_history.csv",
                                       K.EC_RUNS / T16_NAME[arm] / "training_history.csv", 2)
            out["a_k4_vs_t16"][arm] = {"reference": f"runs/ec/{T16_NAME[arm]}", **cmp}
        a, b = f"g_b_K1_{arm}", f"g_b_plain_{arm}"
        if res[a]["rc"] or res[b]["rc"]:
            out["b_k1_vs_plain"][arm] = {"pass": False, "rc": [res[a]["rc"], res[b]["rc"]]}
            continue
        h = t_gates.same_history(T22_GATES / a / "training_history.csv", T22_GATES / b / "training_history.csv", 2)
        wb = k_train.same_weights(T22_GATES / a / "checkpoints" / "best_model.pt", T22_GATES / b / "checkpoints" / "best_model.pt")
        wl = k_train.same_weights(T22_GATES / a / "checkpoints" / "last_model.pt", T22_GATES / b / "checkpoints" / "last_model.pt")
        out["b_k1_vs_plain"][arm] = {"history": h, "best_model": wb, "last_model": wl,
                                     "pass": bool(h["pass"] and wb["pass"] and wl["pass"])}
    out["pass"] = all(v["pass"] for g in ("a_k4_vs_t16", "b_k1_vs_plain") for v in out[g].values())
    K.write_json(K1K4_RESULTS / "train_gates.json", out)
    print(json.dumps(out, indent=1, default=str))
    print("TRAIN GATES PASS" if out["pass"] else "TRAIN GATES FAIL")
    return 0 if out["pass"] else 1


def gates2() -> int:
    """Phase 2a gates: per new pool, (a) 2 epochs through this module == the plain trainer on that pool (history,
    best and last weights), (b) the pool loads 508 / 92 samples with node dim 400 and edge dim 802 / 2."""
    import k_train
    import t_gates
    T22_LOGS.mkdir(parents=True, exist_ok=True)
    T22_RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for pool in NEW_POOLS:
        for arm in BASE_ARMS:
            jobs[f"g2_{pool}_{arm}"] = f"g2_{pool}_{arm}:{pool}:{arm}:0"
            jobs[f"g2_plain_{pool}_{arm}"] = f"g2_plain_{pool}_{arm}:{pool}:{arm}:1"
    for n in jobs:
        shutil.rmtree(T22_GATES / n, ignore_errors=True)
    res = _spawn({n: ["--gate-job", s] for n, s in jobs.items()}, {n: T22_LOGS / f"T22_gate_{n}.log" for n in jobs})
    out = {"threads": THREADS, "a_pool_vs_plain": {}, "b_data": {}}
    for pool in NEW_POOLS:
        for arm in BASE_ARMS:
            a, b, key = f"g2_{pool}_{arm}", f"g2_plain_{pool}_{arm}", f"{pool}/{arm}"
            if res[a]["rc"] or res[b]["rc"]:
                out["a_pool_vs_plain"][key] = {"pass": False, "rc": [res[a]["rc"], res[b]["rc"]]}
                continue
            h = t_gates.same_history(T22_GATES / a / "training_history.csv", T22_GATES / b / "training_history.csv", 2)
            wb = k_train.same_weights(T22_GATES / a / "checkpoints" / "best_model.pt", T22_GATES / b / "checkpoints" / "best_model.pt")
            wl = k_train.same_weights(T22_GATES / a / "checkpoints" / "last_model.pt", T22_GATES / b / "checkpoints" / "last_model.pt")
            out["a_pool_vs_plain"][key] = {"history": h, "best_model": wb, "last_model": wl,
                                           "pass": bool(h["pass"] and wb["pass"] and wl["pass"])}
    out["b_data"] = data_gate()
    out["pass"] = bool(all(v["pass"] for v in out["a_pool_vs_plain"].values()) and all(v["pass"] for v in out["b_data"].values()))
    K.write_json(T22_RESULTS / "train_gates.json", out)
    print(json.dumps(out, indent=1, default=str))
    print("TRAIN GATES 2 PASS" if out["pass"] else "TRAIN GATES 2 FAIL")
    return 0 if out["pass"] else 1


def data_gate() -> dict:
    """Each new pool loads its 508 training and 92 validation structures, node dim 400, edge dim 802 / 2, finite."""
    import numpy as np
    import EdgeGATConv_Modal_GNN as eg
    P.install_cohorient()
    tr, va = K.read_list(K.TRAIN600), K.read_list(K.VAL600)
    out = {}
    for pool, d in NEW_POOLS.items():
        for edge, want in (("cpsd_full_orient", 802), ("geom_orient", 2)):
            r = {"n_train": len(tr), "n_val": len(va), "edge_dim_expected": want, "pass": False}
            files = [Path(d) / n for n in tr + va]
            r["n_missing"] = sum(not f.exists() for f in files)
            if not r["n_missing"] and (len(tr), len(va)) == (508, 92):
                ds = eg.Phase2AEdgeDataset(files, edge_feature_mode=edge, shape_target_mode="signed", expected_n_modes=4)
                dims, nodes, finite = set(), set(), True
                for i in range(len(files)):
                    g, _ = ds[i]
                    dims.add(int(g.edata["edge_x"].shape[1]))
                    nodes.add(int(g.ndata["x"].shape[1]))
                    finite &= bool(np.isfinite(g.edata["edge_x"].numpy()).all() and np.isfinite(g.ndata["x"].numpy()).all())
                r.update({"edge_dims": sorted(dims), "node_dims": sorted(nodes), "finite": finite,
                          "pass": bool(dims == {want} and nodes == {400} and finite)})
            out[f"{pool}/{edge}"] = r
    return out


def launch2(names: list[str]) -> int:
    """The 18 phase-2a runs in two waves of 9 (wave 1: coherency + orientation, wave 2: orientation)."""
    path = T22_RESULTS / "train_gates.json"
    if not path.exists() or not json.loads(path.read_text(encoding="utf-8")).get("pass"):
        raise SystemExit("results/T22_excitation_study/train_gates.json missing or does not pass (run --gates2)")
    T22_LOGS.mkdir(parents=True, exist_ok=True)
    out = T22_RESULTS / "train_launch.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    rc = 0
    for arm in BASE_ARMS:
        wave = [n for n in names if RUNS2[n]["arm"] == arm]
        if not wave:
            continue
        res = _spawn({n: ["--job", n] for n in wave}, {n: T22_LOGS / f"T22_p2a_train_{n}.log" for n in wave})
        old.update(res)
        K.write_json(out, old)
        rc |= int(any(v["rc"] for v in res.values()))
    return rc


def launch(names: list[str]) -> int:
    path = K1K4_RESULTS / "train_gates.json"
    if not path.exists() or not json.loads(path.read_text(encoding="utf-8")).get("pass"):
        raise SystemExit("train_gates.json missing or does not pass")
    T22_LOGS.mkdir(parents=True, exist_ok=True)
    res = _spawn({n: ["--job", n] for n in names}, {n: T22_LOGS / f"T22_K1K4_train_{n}.log" for n in names})
    out = K1K4_RESULTS / "train_launch.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    old.update(res)
    K.write_json(out, old)
    return 0 if all(v["rc"] == 0 for v in res.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gates", action="store_true")
    g.add_argument("--launch", action="store_true")
    g.add_argument("--gates2", action="store_true")
    g.add_argument("--launch2", action="store_true")
    g.add_argument("--job")
    g.add_argument("--gate-job")
    ap.add_argument("--runs", nargs="+", default=None, choices=list(RUNS) + list(RUNS2))
    a = ap.parse_args()
    if a.gates:
        return gates()
    if a.gates2:
        return gates2()
    if a.launch2:
        return launch2(a.runs or list(RUNS2))
    if a.launch:
        return launch(a.runs or list(RUNS))
    if a.gate_job:
        return gate_job(a.gate_job)
    return run_job(a.job)


if __name__ == "__main__":
    sys.exit(main())
