"""Trainer additions of 2026-11-26 (label_set, best_shape_model.pt, epoch_times.csv): proof that nothing moved.

    python tools/run_stage.py pipeline/z_trainer_check.py [--epochs 30]

1. Archived runs retrained with the edited trainer and library (label_set 'orig', the default), through
   tools/verify_training.py --job (the stage wrappers' own entry points, 2 torch threads, a fresh process each),
   into runs/repro/wpA_trainer_check/: training_history.csv must equal the archived run's first --epochs rows
   number for number (t_gates.same_history), as verify_training --prefix requires.
     ec_t16_cohorient_signinv   802-d coherency + orientation, sign-invariant loss, 4 record pools (the current set-up)
     ec_varexc_edgegat_N600     T11: 800-d coherency, MSE, one record per structure
2. The additions themselves, on a 3-epoch v2 smoke run (N600, 802-d, signinv, label_set 'v2', one record):
   config.json / run_summary.json carry label_set 'v2'; best_shape_model.pt and last_model.pt exist and
   best_shape_epoch = argmin of the validation shape loss; epoch_times.csv has one row per epoch.  The run is
   stopped after 2 epochs, the shape-best keys are deleted from its resume state (an old-format state) and it
   is resumed: it must finish, and epoch_times.csv must still hold each epoch once.
Writes results/T23_relabel_ng2/trainer_check.json (read by z_relabel.py --gates).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import z_common as Z

ROOT = Z.REPO / "runs" / "repro" / "wpA_trainer_check"
RUNS = ("ec_t16_cohorient_signinv", "ec_varexc_edgegat_N600")


def launch(epochs: int) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
           "PYTHONIOENCODING": "utf-8"}
    procs = {}
    for n in RUNS:
        shutil.rmtree(ROOT / n, ignore_errors=True)
        log = Z.REPO / "logs" / f"wpA_trainer_check_{n}.log"
        fh = log.open("w", encoding="utf-8")
        cmd = [sys.executable, "-u", str(Z.REPO / "tools" / "verify_training.py"), "--job", n, "--root", str(ROOT),
               "--epochs", str(epochs)]
        procs[n] = (subprocess.Popen(cmd, cwd=str(Z.REPO), env=env, stdout=fh, stderr=subprocess.STDOUT), fh, time.time())
        print(f"[launch] {n}", flush=True)
    out = {}
    for n, (p, fh, t0) in procs.items():
        rc = p.wait()
        fh.close()
        out[n] = {"rc": rc, "wall_s": round(time.time() - t0, 1)}
        print(f"[exit] {n}: rc {rc} ({out[n]['wall_s']:.0f} s)", flush=True)
    return out


def compare(epochs: int, rc: dict) -> dict:
    import t_gates
    import k_common as K
    res = {}
    for n in RUNS:
        h = ROOT / n / "training_history.csv"
        c = t_gates.same_history(h, K.EC_RUNS / n / "training_history.csv", epochs) if h.exists() else {"pass": False}
        cfg = json.loads((ROOT / n / "config.json").read_text(encoding="utf-8")) if h.exists() else {}
        res[n] = {**rc.get(n, {}), "history_equal_archive": c["pass"], "epochs_compared": epochs,
                  "n_diffs": c.get("n_diffs"), "first_diffs": c.get("first_diffs"),
                  "label_set": cfg.get("pipeline_options", {}).get("label_set"),
                  "best_shape_model": (ROOT / n / "checkpoints" / "best_shape_model.pt").exists(),
                  "epoch_times_rows": sum(1 for _ in (ROOT / n / "epoch_times.csv").open()) - 1
                  if (ROOT / n / "epoch_times.csv").exists() else 0}
        res[n]["pass"] = bool(res[n]["history_equal_archive"] and res[n]["label_set"] == "orig"
                              and res[n]["best_shape_model"] and res[n]["epoch_times_rows"] == epochs)
    return res


def smoke_v2() -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    import torch
    import fr_train
    import h_common as H
    name = "wpA_v2_smoke"
    shutil.rmtree(ROOT / name, ignore_errors=True)
    job = fr_train.Job(name, "edgegat", 600, "cpsd_full_orient", epochs=3, shape_loss="signinv", label_set="v2",
                       note="trainer-addition smoke test (z_trainer_check.py)")
    kw = dict(threads=2, resume_every=25, run_root=ROOT, train_list=H.TRAIN_LIST, val_list=H.VAL_LIST,
              pool=H.TRAINVAL_DIR)
    fr_train.train(job, stop_after=2, **kw)
    rp = ROOT / name / "checkpoints" / "resume.pt"
    st = torch.load(rp, map_location="cpu", weights_only=False)
    had = {k: st.pop(k, None) for k in ("best_val_shape", "best_shape_epoch")}
    torch.save(st, rp)                                   # an old-format resume state
    fr_train.train(job, **kw)
    d = ROOT / name
    summ = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    hist = list(csv.DictReader((d / "training_history.csv").open(encoding="utf-8")))
    times = list(csv.DictReader((d / "epoch_times.csv").open(encoding="utf-8")))
    shp = [float(r["val_loss_shape"]) for r in hist]
    # after the resume the shape-best restarted at epoch 2 (old-format state): it is the best of epoch 2 alone
    out = {"label_set_config": cfg["pipeline_options"]["label_set"], "label_set_summary": summ["label_set"],
           "resume_state_had_shape_keys": {k: v is not None for k, v in had.items()},
           "best_epoch": summ["best_epoch"], "best_shape_epoch": summ["best_shape_epoch"],
           "val_loss_shape": shp, "epoch_times_epochs": [int(r["epoch"]) for r in times],
           "files": sorted(p.name for p in (d / "checkpoints").iterdir())}
    out["pass"] = bool(out["label_set_config"] == out["label_set_summary"] == "v2"
                       and all(out["resume_state_had_shape_keys"].values())
                       and out["epoch_times_epochs"] == [0, 1, 2]
                       and {"best_model.pt", "best_shape_model.pt", "last_model.pt"} <= set(out["files"])
                       and out["best_shape_epoch"] == 2 and len(hist) == 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--skip-retrain", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rc = {} if a.skip_retrain else launch(a.epochs)
    res = {"archived_prefix": compare(a.epochs, rc)}
    res["v2_smoke"] = smoke_v2()
    res["pass"] = all(v["pass"] for v in res["archived_prefix"].values()) and res["v2_smoke"]["pass"]
    res["seconds"] = round(time.time() - t0, 1)
    Z.write_json(Z.T23_RESULTS / "trainer_check.json", res)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
