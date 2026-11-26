"""T25 - job definitions and scheduler for every network the downstream re-run trains.

    python tools/run_stage.py pipeline/d_train.py --list [--kind main sweep ec04 mask]
    python tools/run_stage.py pipeline/d_train.py --launch main sweep ec04 [--max-parallel 6] [--slots 3]
    python tools/run_stage.py pipeline/d_train.py --job t25_sweep_N600_s123            # one run in this process
    python tools/run_stage.py pipeline/d_train.py --collect                             # train_times.csv
    python tools/run_stage.py pipeline/d_train.py --mock                                # N = 100, 3 epochs, 1 seed, every job type

Jobs (d_common.all_jobs): the main network (N 2000, 5000 epochs, seeds 123-125), the sweep (N 100..5000 x 1000 epochs
x 3 seeds, data/splits_v2, pool data/T13/trainval_N2000 for N <= 2000 and data/T25_pool5000 for N = 5000), and the
EC-04 edge-input ablation at N 600 x 1000 epochs x 3 seeds with edge inputs
    full (802-d)  = the sweep's N 600 networks (reused, never retrained)
    real_orient   cpsd_real_orient  real part of the coherency + orientation   402-d
    mag_orient    cpsd_mag_orient   coherency magnitude + orientation          402-d
    orient        geom_orient       orientation only                           2-d
The two new modes live in fr_edge_modes (install_t25_modes, in memory, in the training process).

Every job is fr_train.train(Job(arch="edgegat", shape_loss="signinv", node_feature_mode="psd", label_set=...),
pools=None): ONE own record per training structure, 2 torch threads, the paper's hyperparameters, resumable
(resume.pt every 25 epochs; a run is complete when run_summary.json exists).  fr_train writes best_model.pt,
last_model.pt and (WP-A) best_shape_model.pt and epoch_times.csv; train_time_s is in run_summary.json and
--collect tabulates it.

Scheduler: heaviest first; a job occupies d_common.JobSpec.weight "slots" (an N = 2000 network 1.0, N = 5000 2.5,
N <= 1000 0.25-0.5) of --slots (default 3, hard rule 5: at most three N = 2000 networks at once) and one of
--max-parallel processes.  Finished runs are skipped; a failed run is reported, not retried (re-launch resumes it).

WP-C hook (the launcher's --label-set and --seeds are passed through: job_specs(label_set, seeds)): if pipeline/d_mask_train.py exists and defines job_specs() -> list[d_common.JobSpec] and
run_job(spec, threads, epochs, run_root) -> int, `--launch mask` schedules its jobs with the same scheduler.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402

C = D.C


def _spec(name: str) -> D.JobSpec:
    for reg in (D.all_jobs(), D.mock_jobs(), D.mock_jobs("v2"), _mask_jobs("all")):
        if name in reg:
            return reg[name]
    raise SystemExit(f"unknown job {name!r}")


def _mask_jobs(label_set: str | None = None, seeds=D.SEEDS) -> dict[str, D.JobSpec]:
    """WP-C's jobs through the hook (empty until d_mask_train.py exists), on the launcher's label set / seeds
    (d_mask_train.job_specs(label_set, seeds); label_set "all" = both, used to resolve a --job by name)."""
    if not (HERE / "d_mask_train.py").exists():
        return {}
    mod = importlib.import_module("d_mask_train")
    return {s.name: s for s in mod.job_specs(label_set or D.LABEL_SET, seeds)}


def run_job(spec: D.JobSpec, threads: int = D.THREADS, epochs: int | None = None, run_root: Path | None = None) -> int:
    """One EdgeGAT run through fr_train.train (what k_train.run_one does, plus label_set and pools=None)."""
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    run_root = Path(run_root) if run_root else (D.T25_MOCK_RUNS if spec.kind == "mock" else D.T25_RUNS)
    if run_root.resolve() == C.RUNS.resolve():
        raise SystemExit("refusing to train into the paper's runs/")
    import fr_edge_modes
    import fr_train

    fr_edge_modes.install_t25_modes()
    if spec.kind == "mask":
        return importlib.import_module("d_mask_train").run_job(spec, threads, epochs, run_root)
    miss = [s for s in D.read_csv_lines(spec.train_list) + D.read_csv_lines(spec.val_list) if not (spec.pool / s).exists()]
    if miss:
        raise SystemExit(f"{spec.name}: {len(miss)} samples missing from {spec.pool}, e.g. {miss[0]}")
    fields = {f.name for f in dataclasses.fields(fr_train.Job)}
    kw = dict(name=spec.name, arch="edgegat", n=spec.n, edge_feature_mode=spec.edge, epochs=spec.epochs, seed=spec.seed,
              note=spec.note, shape_loss="signinv", node_feature_mode="psd")
    if "label_set" in fields:
        kw["label_set"] = spec.label_set
    elif spec.label_set != "orig":
        raise SystemExit(f"{spec.name}: fr_train.Job has no label_set field yet (WP-A) - cannot train on {spec.label_set!r}")
    job = fr_train.Job(**kw)
    return fr_train.train(job, threads=threads, resume_every=25, epochs=epochs, run_root=run_root,
                          train_list=spec.train_list, val_list=spec.val_list, pool=spec.pool, pools=None)


def status(spec: D.JobSpec, root: Path) -> str:
    rd = root / spec.name
    if (rd / "run_summary.json").exists():
        return "done"
    if (rd / "checkpoints" / "resume.pt").exists():
        return "partial"
    return "todo"


def schedule(specs: list[D.JobSpec], max_parallel: int, slots: float, epochs: int | None, run_root: Path,
             log_dir: Path) -> dict:
    """Run the jobs as subprocesses, heaviest first, within the process and memory-slot budgets."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(D.THREADS), "MKL_NUM_THREADS": str(D.THREADS),
           "OPENBLAS_NUM_THREADS": str(D.THREADS), "PYTHONIOENCODING": "utf-8"}
    todo = sorted([s for s in specs if status(s, run_root) != "done"], key=lambda s: (-(s.n * s.epochs), s.name))
    done_already = [s.name for s in specs if status(s, run_root) == "done"]
    for n in done_already:
        D.log(f"[skip] {n}: complete")
    running: dict[str, tuple] = {}
    results: dict[str, dict] = {}
    used = 0.0
    while todo or running:
        i = 0
        while i < len(todo) and len(running) < max_parallel:
            s = todo[i]
            if used + s.weight <= slots + 1e-9 or not running:        # a job heavier than the budget runs alone
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--job", s.name, "--threads", str(D.THREADS),
                       "--run-root", str(run_root)]
                if epochs:
                    cmd += ["--epochs", str(epochs)]
                fh = (log_dir / f"T25_train_{s.name}.log").open("a", encoding="utf-8")
                p = subprocess.Popen(cmd, cwd=str(C.REPO), env=env, stdout=fh, stderr=subprocess.STDOUT)
                running[s.name] = (p, fh, time.time(), s)
                used += s.weight
                D.log(f"[launch] {s.name} pid {p.pid} (slots {used:.2f}/{slots}, {len(running)} running)")
                todo.pop(i)
            else:
                i += 1
        time.sleep(2.0)
        for n, (p, fh, t0, s) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                used -= s.weight
                results[n] = {"rc": rc, "wall_s": round(time.time() - t0, 1)}
                running.pop(n)
                D.log(f"[exit] {n}: rc {rc}, {D.fmt_s(results[n]['wall_s'])}")
    return results


def collect(run_root: Path, out: Path) -> list[dict]:
    """train_times.csv: per run, N, epochs, train time (run_summary.json), epoch-time median (epoch_times.csv if any)."""
    import statistics
    rows = []
    for rd in sorted(run_root.glob("t25*")):
        sj = rd / "run_summary.json"
        if not sj.exists():
            continue
        import json
        s = json.loads(sj.read_text(encoding="utf-8"))
        r = {"run": rd.name, "n_population": s["n_population"], "edge": s["edge_feature_mode"], "epochs": s["epochs"],
             "seed": s["seed"], "best_epoch": s["best_epoch"], "best_val_loss": s["best_val_loss"],
             "train_time_s": s["train_time_s"], "threads": s["threads"], "label_set": s.get("label_set", "orig")}
        et = D.read_csv(rd / "epoch_times.csv")
        if et:
            v = [float(x["epoch_time_s"]) for x in et]
            r["epoch_time_median_s"], r["epoch_time_mean_s"] = statistics.median(v), sum(v) / len(v)
        else:
            r["epoch_time_mean_s"] = s["train_time_s"] / max(1, s["epochs"])
        rows.append(r)
    if rows:
        D.write_csv(out / "train_times.csv", rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--launch", nargs="+", choices=["main", "sweep", "ec04", "mask"])
    g.add_argument("--job")
    g.add_argument("--collect", action="store_true")
    g.add_argument("--mock", action="store_true", help="N 100, 3 epochs, one seed, one job per type (runs/T25_mock)")
    ap.add_argument("--max-parallel", type=int, default=6)
    ap.add_argument("--slots", type=float, default=3.0, help="memory budget in N = 2000-network units (rule 5: 3)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(D.SEEDS))
    ap.add_argument("--names", nargs="+", default=None, help="only these job names")
    ap.add_argument("--kind", nargs="+", default=None)
    ap.add_argument("--label-set", default="orig")
    ap.add_argument("--threads", type=int, default=D.THREADS)
    ap.add_argument("--epochs", type=int, default=None, help="override (mock / smoke only)")
    ap.add_argument("--run-root", type=Path, default=None)
    a = ap.parse_args()
    if a.mock or (a.job and a.job.startswith("t25m_")):
        D.set_mock(True)
    D.LABEL_SET = a.label_set          # d_mask_train reads it
    root = a.run_root or D.runs_root()

    if a.job:
        return run_job(_spec(a.job), a.threads, a.epochs, root)
    if a.collect:
        rows = collect(root, D.out_dir("train"))
        for r in rows:
            D.log(f"{r['run']:<34} N {r['n_population']:>5} ep {r['epochs']:>5} {D.fmt_s(r['train_time_s']):>9} "
                  f"best epoch {r['best_epoch']}")
        return 0
    if a.list:
        reg = {**D.all_jobs(a.label_set, a.seeds), **_mask_jobs(a.label_set, a.seeds)}
        tot = 0.0
        for nm, s in reg.items():
            if a.kind and s.kind not in a.kind:
                continue
            D.log(f"{s.kind:<6} {nm:<34} N {s.n:>5} ep {s.epochs:>5} edge {s.edge:<17} w {s.weight:.2f} {status(s, root)}")
            tot += s.n * s.epochs
        D.log(f"graph-epochs total {tot:.3g}")
        return 0
    if a.mock:
        specs = list(D.mock_jobs(a.label_set).values())
        res = schedule(specs, min(a.max_parallel, 4), a.slots, a.epochs, D.T25_MOCK_RUNS, D.LOGS)
        D.write_json(D.out_dir("train") / "mock_launch.json", res)
        collect(D.T25_MOCK_RUNS, D.out_dir("train"))
        return 0 if all(v["rc"] == 0 for v in res.values()) else 1

    reg = {**D.all_jobs(a.label_set, a.seeds), **_mask_jobs(a.label_set, a.seeds)}
    specs = [s for s in reg.values() if s.kind in a.launch and (not a.names or s.name in a.names)]
    if "mask" in a.launch and not any(s.kind == "mask" for s in specs):
        D.log("[note] no mask jobs: pipeline/d_mask_train.py (WP-C) is not there or defines none")
    miss = sorted({str(s.pool) for s in specs if not s.pool.exists()} | {str(p) for s in specs for p in (s.train_list, s.val_list)
                                                                        if not p.exists()})
    if miss:
        raise SystemExit(f"missing inputs: {miss}")
    res = schedule(specs, a.max_parallel, a.slots, a.epochs, root, D.LOGS)
    path = D.out_dir("train") / "train_launch.json"
    import json
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(res)
    D.write_json(path, old)
    collect(root, D.out_dir("train"))
    return 0 if all(v["rc"] == 0 for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
