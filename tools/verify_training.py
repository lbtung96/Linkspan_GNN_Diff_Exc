"""Retrain the archive's networks with THIS repository's trainer and compare them with the archived runs.

    python tools/run_stage.py tools/verify_training.py --prefix [--epochs 50] [--parallel 6] [--only NAME ...]
    python tools/run_stage.py tools/verify_training.py --full-t17 [--parallel 6]
    python tools/run_stage.py tools/verify_training.py --report

The archive trained every EC network through fr_train.main() with in-memory substitutions (fr_train.jobs and
sys.argv replaced, the per-epoch record draw installed by k_train.install_augmentation, the sign-invariant loss
by p_common.install_signinv).  Here they are code (fr_train.train, records.py, Job.shape_loss, library edge
modes).  This stage retrains through the stage wrappers' own entry points (h_train.make_job + fr_train.train,
k_train.run_one, p_train.run_arm, q_train.run), each run in a fresh process with 2 torch threads, into
runs/repro/<mode>/<name>, never into runs/ec/:

  --prefix    every training set-up the archive ran (T11 2 arms, T13 5 arms, T16 6 arms, T20 one seed per
              excitation), first --epochs epochs: training_history.csv must equal the archived run's first
              rows number for number (t_gates.same_history: epoch, every loss, MAE, sizes, seed, lr - every
              column but n_epochs).  No learning-rate schedule and no early stopping, so a short run is the
              long run's prefix.
              The T20 runs need data/T20 (pools p0-p3), removed 2026-11-25: they are skipped with a message while
              it is absent.
  --full-t17  the six T17 networks, all 1000 epochs: the whole history, and best_model.pt / last_model.pt
              weights bit-identical (k_train.same_weights), best epoch and best validation loss equal.
              Identical weights imply identical evaluation (q_eval, q_template_compare, u_decomposition).
  --report    write results/reproduction/training_summary.csv and training_gates.json from whatever has run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "pipeline")]
THREADS = 2
ROOT = REPO / "runs" / "repro"
OUT = REPO / "results" / "reproduction"


def specs() -> dict:
    """name -> (task, mode, reference run dir, archived epochs)."""
    import q_common as Q
    import v_common as V
    K, H, P = Q.K, Q.H, Q.P
    out = {}
    for n in H.ARMS:
        out[n] = ("T11", "h", K.EC_RUNS / n)
    for n in K.ARMS:
        out[n] = ("T13", "k", K.EC_RUNS / n)
    for n in P.ARMS:
        out[n] = ("T16", "p", K.EC_RUNS / n)
    for n in Q.RUNS:
        out[n] = ("T17", "q", K.EC_RUNS / n)
    for n, a in V.RUNS.items():
        out[n] = ("T20", "v", K.EC_RUNS / n)
    # GraphSAGE runs (added 2026-11-30 with the T25 arch jobs, which touch the GraphSAGE library and fr_train's GraphSAGE branch):
    # the archive's four paper jobs ("g": fr_train.jobs(), runs/paper) and T21's four arms ("w": record pools + sign-invariant loss).
    # Neither is in --prefix / --full-t17; check them one at a time:  --job NAME --epochs 5 --root runs/repro/<dir>
    import fr_train
    import w_common as W
    for n in fr_train.jobs():
        if fr_train.jobs()[n].arch == "graphsage":
            out[n] = ("paper-GS", "g", Q.C.RUNS / n)
    for n in W.ARMS:
        out[n] = ("T21", "w", K.EC_RUNS / n)
    return out


PREFIX_SET = None  # filled in main(): T11, T13, T16 all arms; T20 seed 123 of each excitation


def run_job(name: str, epochs: int, root: Path) -> int:
    """One retraining in this process (the launcher sets the thread environment first)."""
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))
    import q_common as Q
    import v_common as V
    import w_common as W
    K, H, P = Q.K, Q.H, Q.P
    task, mode, _ref = specs()[name]
    root.mkdir(parents=True, exist_ok=True)
    if mode == "h":
        import fr_train
        import h_train
        return fr_train.train(h_train.make_job(name), threads=THREADS, resume_every=25, epochs=epochs, run_root=root,
                              train_list=H.TRAIN_LIST, val_list=H.VAL_LIST, pool=H.TRAINVAL_DIR)
    if mode == "k":
        import k_train
        a = K.ARMS[name]
        pools = list(a["pools"])
        return k_train.run_one(name, THREADS, epochs, root, pools[0], pools if len(pools) > 1 else None,
                               a["train"], a["val"], a["edge"], a["n"], k_train.arm_note(name))
    if mode == "p":
        import p_train
        return p_train.run_arm(name, THREADS, epochs, run_root=root)
    if mode == "g":      # an archived paper GraphSAGE job through fr_train.train, as fr_train.main() does (one record, mse)
        import fr_train
        return fr_train.train(fr_train.jobs()[name], threads=THREADS, resume_every=25, epochs=epochs, run_root=root)
    if mode == "w":      # a T21 arm: w_train.run_arm's call, into `root` instead of runs/ec
        import fr_train
        import w_train
        pools = [Path(p) for p in W.POOLS]
        return fr_train.train(w_train.make_job(name), threads=THREADS, resume_every=25, epochs=epochs, run_root=root,
                              train_list=K.TRAIN600, val_list=K.VAL600, pool=pools[0], pools=pools, epoch_seed=K.EPOCH_SEED)
    if mode == "q":
        import q_train
        a = Q.RUNS[name]
        return q_train.run(name, a, a["seed"], 2000, list(Q.POOLS), K.TRAIN2000, K.VAL2000, epochs or Q.EPOCHS, root,
                           f"reproduction of {name}")
    if mode == "v":
        import q_train
        a = V.RUNS[name]
        return q_train.run(name, a, a["seed"], 2000, V.pools(a["exc"]), K.TRAIN2000, K.VAL2000, epochs or V.EPOCHS,
                           root, f"reproduction of {name}")
    raise ValueError(mode)


def launch(names: list[str], epochs: int | None, root: Path, parallel: int) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
           "OPENBLAS_NUM_THREADS": str(THREADS), "PYTHONIOENCODING": "utf-8"}
    logs = REPO / "logs"
    logs.mkdir(exist_ok=True)
    pending, running, res = list(names), {}, {}
    while pending or running:
        while pending and len(running) < parallel:
            n = pending.pop(0)
            log = logs / f"repro_{root.name}_{n}.log"
            fh = log.open("a", encoding="utf-8")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--job", n, "--root", str(root)]
            if epochs:
                cmd += ["--epochs", str(epochs)]
            running[n] = (subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT), fh,
                          time.time(), log)
            print(f"[launch] {n} -> {log.relative_to(REPO)}", flush=True)
        for n, (p, fh, t0, log) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                res[n] = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1), "log": log.relative_to(REPO).as_posix()}
                print(f"[exit] {n}: rc {p.returncode}, {res[n]['wall_s'] / 60:.1f} min", flush=True)
                del running[n]
        time.sleep(5)
    return res


def compare(name: str, mode: str) -> dict:
    import k_train
    import t_gates
    import torch
    task, _m, ref = specs()[name]
    d = ROOT / mode / name
    h = d / "training_history.csv"
    if not h.exists():
        return {"run": name, "task": task, "mode": mode, "ran": False, "pass": False}
    n = sum(1 for _ in h.open(encoding="utf-8")) - 1
    out = {"run": name, "task": task, "mode": mode, "ran": True, "epochs": n,
           "reference": ref.relative_to(REPO).as_posix()}
    cmp = t_gates.same_history(h, ref / "training_history.csv", n)
    out.update({"history_pass": cmp["pass"], "history_n_diffs": cmp["n_diffs"], "first_diffs": cmp["first_diffs"]})
    ok = cmp["pass"]
    if mode == "full":
        for ck in ("best_model.pt", "last_model.pt"):
            w = k_train.same_weights(d / "checkpoints" / ck, ref / "checkpoints" / ck)
            out[f"{ck}_identical"] = w["pass"]
            out[f"{ck}_n_differing"] = w["n_differing"]
            ok &= w["pass"]
        sa = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
        sb = json.loads((ref / "run_summary.json").read_text(encoding="utf-8"))
        out["best_epoch"], out["best_epoch_archive"] = sa["best_epoch"], sb["best_epoch"]
        out["best_val_loss_equal"] = sa["best_val_loss"] == sb["best_val_loss"]
        ok &= out["best_val_loss_equal"] and sa["best_epoch"] == sb["best_epoch"]
    out["pass"] = bool(ok)
    return out


def report() -> int:
    import k_common as K
    rows = []
    for mode in ("prefix", "full"):
        if not (ROOT / mode).exists():
            continue
        for d in sorted((ROOT / mode).iterdir()):
            if d.is_dir() and d.name in specs():
                r = compare(d.name, mode)
                r["first_diffs"] = json.dumps(r.get("first_diffs", []))
                rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    K.write_csv(OUT / "training_summary.csv", rows)
    gates = {"runs": {f"{r['mode']}/{r['run']}": r["pass"] for r in rows},
             "pass": bool(rows) and all(r["pass"] for r in rows)}
    K.write_json(OUT / "training_gates.json", gates)
    for r in rows:
        extra = (f"  weights best {r.get('best_model.pt_identical')} last {r.get('last_model.pt_identical')}"
                 f"  best epoch {r.get('best_epoch')}/{r.get('best_epoch_archive')}") if r["mode"] == "full" else ""
        print(f"{r['mode']:<6} {r['task']:<4} {r['run']:<44} epochs {r.get('epochs', 0):5}  history "
              f"{'equal' if r.get('history_pass') else 'DIFFERS'}{extra}  {'PASS' if r['pass'] else 'FAIL'}")
    print("TRAINING PASS" if gates["pass"] else "TRAINING FAIL")
    return 0 if gates["pass"] else 1


# ------------------------------------------------------------------------------------------------------------------
# T26 gates (2026-12-01, additive).  T26 adds edge modes to both libraries and job kinds to d_common; these gates show
# that nothing that existed changed:
#   --t26-snapshot TAG   (TAG before | after)  every registered job (all kinds, label sets v2 and orig, seeds 123-130,
#                        the mock registries and the mask hook) and every edge array of every library edge mode (both
#                        libraries, _resolve_edge_attr_array and the dataset classes, fr_edge_modes.edge_input) on 8
#                        pool structures (2 per Ng) -> runs/T26_gate/<TAG>/{jobs.json, edge_arrays.npz}
#   --t26-compare        before vs after: jobs field for field, arrays bit for bit (values and dtype); the new modes
#                        (GraphSAGE = EdgeGAT, real / magnitude columns = those of the T25 cpsd_real_orient /
#                        cpsd_mag_orient arrays, orientation columns = edge_orientation); the before / after short
#                        training runs (runs/T26_gate/<TAG>/<job>, d_train --job ... --epochs 3) history and weights
#                        identical -> results/T26_ablation/train/t26_gates.json
# ------------------------------------------------------------------------------------------------------------------
T26_GATE = REPO / "runs" / "T26_gate"
T26_OUT = REPO / "results" / "T26_ablation" / "train"
T26_GATE_RUNS = ("t25_arch_sage_cohorient_N2000_s123", "t25_sweep_N600_s123")
T26_NEW_MODES = ("cpsd_real", "cpsd_mag", "cpsd_real_orient", "cpsd_mag_orient")


def _t26_samples() -> list[Path]:
    pool = REPO / "data" / "T25_pool5000" / "samples"
    names = [s.strip() for s in (REPO / "data" / "splits_v2" / "N2000_train.txt").read_text(encoding="utf-8").splitlines()
             if s.strip()]
    out = []
    for g in (2, 3, 4, 5):
        out += [pool / n for n in names if f"_Ng{g}_" in n][:2]
    return out


def _t26_jobs() -> dict:
    import d_common as D
    import d_train
    seeds = (123, 124, 125, 126, 127, 128, 129, 130)
    out = {}
    for ls in ("v2", "orig"):
        regs = {"all_jobs": D.all_jobs(ls, seeds), "mask": d_train._mask_jobs(ls, seeds), "mock": D.mock_jobs(ls),
                "mock_arch": D.mock_arch_jobs(ls)}
        if hasattr(D, "t26_jobs"):                      # the after snapshot: the new registries (listed as new entries)
            regs.update({"t26": D.t26_jobs(ls), "t26_mock": D.t26_mock_jobs(ls)})
        for reg, jobs in regs.items():
            for n, s in jobs.items():
                out[f"{ls}|{reg}|{n}"] = {"name": s.name, "kind": s.kind, "n": s.n, "seed": s.seed, "epochs": s.epochs,
                                          "edge": s.edge, "pool": str(s.pool), "train_list": str(s.train_list),
                                          "val_list": str(s.val_list), "label_set": s.label_set, "note": s.note,
                                          "extra": json.loads(json.dumps(s.extra, default=str, sort_keys=True)),
                                          "weight": s.weight}
    return out


def _t26_arrays() -> dict:
    import numpy as np
    import fr_edge_modes
    import EdgeGATConv_Modal_GNN as eg
    import GraphSAGE_Modal_GNN as gs
    fr_edge_modes.install_t25_modes()
    files = _t26_samples()
    arr = {}
    for lib, mod in (("eg", eg), ("gs", gs)):
        for m in mod.EDGE_FEATURE_MODES:
            for f in files:
                with np.load(f, allow_pickle=True) as d:
                    try:
                        arr[f"{lib}|resolve|{m}|{f.stem}"] = mod._resolve_edge_attr_array(d, m)
                    except KeyError:
                        pass                                   # the field is not stored (cpsd / cpsd_resonance)
            try:
                if lib == "eg":
                    ds = eg.Phase2AEdgeDataset(files, edge_feature_mode=m, shape_target_mode="signed", expected_n_modes=4,
                                               label_set="orig")
                else:
                    ds = gs.Phase1NPZDataset(files, 400, 4, edge_feature_mode=m, shape_target_mode="signed", label_set="orig")
            except (KeyError, ValueError):
                continue
            for f, (g, _y) in zip(files, (ds[i] for i in range(len(ds)))):
                arr[f"{lib}|dataset|{m}|{f.stem}"] = g.edata["edge_x"].cpu().numpy()
    modes = [m for m in ("cpsd_full", "geom_orient", "zero", "cpsd_full_orient", *T26_NEW_MODES)]
    for m in modes:
        for f in files:
            with np.load(f, allow_pickle=True) as d:
                coh = np.asarray(d["edge_attr_cpsd_full"], dtype=np.float32)
                try:
                    arr[f"fr|edge_input|{m}|{f.stem}"] = fr_edge_modes.edge_input(m, coh, gs.edge_orientation(d))
                except ValueError:
                    pass                                       # a mode fr_edge_modes does not know (yet)
            arr[f"orient|{f.stem}"] = gs.edge_orientation(np.load(f, allow_pickle=True))
    return arr


def t26_snapshot(tag: str) -> int:
    import numpy as np
    d = T26_GATE / tag
    d.mkdir(parents=True, exist_ok=True)
    jobs = _t26_jobs()
    (d / "jobs.json").write_text(json.dumps(jobs, indent=1, sort_keys=True), encoding="utf-8")
    arr = _t26_arrays()
    np.savez(d / "edge_arrays.npz", **arr)
    print(f"[t26-snapshot] {tag}: {len(jobs)} job entries, {len(arr)} arrays -> {d}")
    return 0


def _same(a, b) -> bool:
    import numpy as np
    return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))


def t26_compare() -> int:
    import numpy as np
    import k_train
    import t_gates
    res: dict = {"date": time.strftime("%Y-%m-%d %H:%M"), "samples": [f.name for f in _t26_samples()]}
    jb = json.loads((T26_GATE / "before" / "jobs.json").read_text(encoding="utf-8"))
    ja = json.loads((T26_GATE / "after" / "jobs.json").read_text(encoding="utf-8"))
    changed = [k for k in jb if ja.get(k) != jb[k]]
    new = sorted(k for k in ja if k not in jb)
    kinds: dict = {}
    for k in new:
        kinds.setdefault(f"{k.split('|')[0]}|{ja[k]['kind']}", []).append(ja[k]["name"])
    res["jobs"] = {"n_before": len(jb), "n_after": len(ja), "n_changed_or_missing": len(changed), "changed": changed[:20],
                   "new_by_labelset_kind": {k: len(v) for k, v in sorted(kinds.items())},
                   "pass": not changed}
    ab = dict(np.load(T26_GATE / "before" / "edge_arrays.npz"))
    aa = dict(np.load(T26_GATE / "after" / "edge_arrays.npz"))
    bad = [k for k in ab if k not in aa or not _same(ab[k], aa[k])]
    res["existing_arrays"] = {"n_compared": len(ab), "n_differ": len(bad), "differ": bad[:20],
                              "modes": sorted({k.split("|")[2] for k in ab if k.count("|") == 3}), "pass": not bad}
    # new modes
    checks = []
    stems = [f.stem for f in _t26_samples()]
    for m in T26_NEW_MODES + ("cpsd_full",):
        for st in stems:
            ref_g = aa.get(f"eg|resolve|{m}|{st}")
            for key in (f"gs|resolve|{m}|{st}", f"gs|dataset|{m}|{st}", f"eg|dataset|{m}|{st}", f"fr|edge_input|{m}|{st}"):
                checks.append((f"{key} == eg|resolve|{m}", key in aa and ref_g is not None and _same(aa[key], ref_g)))
    for st in stems:
        ro, mo, ori = ab[f"eg|resolve|cpsd_real_orient|{st}"], ab[f"eg|resolve|cpsd_mag_orient|{st}"], ab[f"orient|{st}"]
        for lib in ("eg", "gs"):
            checks.append((f"{lib} cpsd_real == T25 cpsd_real_orient[:, :400] ({st})",
                           _same(aa[f"{lib}|resolve|cpsd_real|{st}"], np.ascontiguousarray(ro[:, :400]))))
            checks.append((f"{lib} cpsd_mag == T25 cpsd_mag_orient[:, :400] ({st})",
                           _same(aa[f"{lib}|resolve|cpsd_mag|{st}"], np.ascontiguousarray(mo[:, :400]))))
            for m, ref in (("cpsd_real_orient", ro), ("cpsd_mag_orient", mo)):
                a = aa[f"{lib}|resolve|{m}|{st}"]
                checks.append((f"{lib} {m} == T25 {m} ({st})", _same(a, ref)))
                checks.append((f"{lib} {m}[:, 400:] == edge_orientation ({st})", _same(np.ascontiguousarray(a[:, 400:]), ori)))
        checks.append((f"dims ({st})", aa[f"gs|resolve|cpsd_real|{st}"].shape[1] == 400 and aa[f"gs|resolve|cpsd_mag|{st}"].shape[1] == 400
                       and aa[f"gs|resolve|cpsd_real_orient|{st}"].shape[1] == 402))
    fails = [c for c, ok in checks if not ok]
    res["new_modes"] = {"n_checks": len(checks), "n_fail": len(fails), "fail": fails[:20], "pass": not fails}
    # training before / after
    tr = {}
    for name in T26_GATE_RUNS:
        b, a = T26_GATE / "before" / name, T26_GATE / "after" / name
        if not (b / "run_summary.json").exists() or not (a / "run_summary.json").exists():
            tr[name] = {"ran": False, "pass": False}
            continue
        n = sum(1 for _ in (b / "training_history.csv").open(encoding="utf-8")) - 1
        h = t_gates.same_history(a / "training_history.csv", b / "training_history.csv", n)
        hb = (b / "training_history.csv").read_text(encoding="utf-8") == (a / "training_history.csv").read_text(encoding="utf-8")
        w = {ck: k_train.same_weights(a / "checkpoints" / ck, b / "checkpoints" / ck)["pass"]
             for ck in ("best_model.pt", "last_model.pt", "best_shape_model.pt")}
        real = REPO / "runs" / "T25" / name / "training_history.csv"
        hr = t_gates.same_history(b / "training_history.csv", real, n) if real.exists() else {"pass": None}
        tr[name] = {"ran": True, "epochs": n, "history_equal": h["pass"], "history_bytes_equal": hb, "weights_identical": w,
                    "prefix_of_real_T25_run": hr["pass"], "pass": bool(h["pass"] and hb and all(w.values()))}
    res["training"] = {"runs": tr, "pass": all(v["pass"] for v in tr.values())}
    res["pass"] = all(res[k]["pass"] for k in ("jobs", "existing_arrays", "new_modes", "training"))
    T26_OUT.mkdir(parents=True, exist_ok=True)
    (T26_OUT / "t26_gates.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k in ("jobs", "existing_arrays", "new_modes", "training"):
        print(f"{k:<16} {'PASS' if res[k]['pass'] else 'FAIL'}  " + json.dumps({x: y for x, y in res[k].items() if x != 'pass'})[:400])
    print("T26 GATES PASS" if res["pass"] else "T26 GATES FAIL")
    return 0 if res["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prefix", action="store_true")
    g.add_argument("--full-t17", action="store_true")
    g.add_argument("--report", action="store_true")
    g.add_argument("--job")
    g.add_argument("--t26-snapshot", choices=["before", "after"], help="T26: jobs + edge arrays -> runs/T26_gate/<tag>")
    g.add_argument("--t26-compare", action="store_true", help="T26: before vs after -> results/T26_ablation/train/t26_gates.json")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--only", nargs="+", default=None)
    a = ap.parse_args()
    if a.t26_snapshot:
        return t26_snapshot(a.t26_snapshot)
    if a.t26_compare:
        return t26_compare()
    if a.job:
        return run_job(a.job, a.epochs, a.root)
    if a.report:
        return report()
    sp = specs()
    if a.prefix:
        names = [n for n, (t, m, _) in sp.items() if t in ("T11", "T13", "T16") or (t == "T20" and n.endswith("_s123"))]
        names = [n for n in names if (sp[n][2] / "training_history.csv").exists()]
        if a.only:
            names = [n for n in names if n in a.only]
        if not (REPO / "data" / "T20").exists():  # the T20 pools p0-p3 live there
            t20 = [n for n in names if sp[n][0] == "T20"]
            if t20:
                print(f"[skip] {len(t20)} T20 run(s): data/T20 removed 2026-11-25, the pools p0-p3 are needed "
                      f"(regenerate: DATA.md, 'T20 data removed'): {', '.join(t20)}", flush=True)
            names = [n for n in names if sp[n][0] != "T20"]
        res = launch(names, a.epochs or 50, ROOT / "prefix", a.parallel)
    else:
        names = [n for n, (t, m, _) in sp.items() if t == "T17"]
        if a.only:
            names = [n for n in names if n in a.only]
        res = launch(names, None, ROOT / "full", a.parallel)
    OUT.mkdir(parents=True, exist_ok=True)
    if res:  # nothing launched (e.g. only T20 runs asked for, data/T20 absent): keep the last launch record
        (OUT / f"training_launch_{'prefix' if a.prefix else 'full'}.json").write_text(json.dumps(res, indent=1),
                                                                                      encoding="utf-8")
    return report()


if __name__ == "__main__":
    sys.exit(main())
