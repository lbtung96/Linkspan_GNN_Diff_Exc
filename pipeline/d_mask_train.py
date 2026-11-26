"""T25 mask arm (EC-30 / EC-41) - the training job definition, for d_train.py's WP-C hook.  Defines; trains nothing itself.

    python tools/run_stage.py pipeline/d_train.py --list --kind mask
    python tools/run_stage.py pipeline/d_train.py --launch mask --slots 3        # after d_mask_prepare --part data passes

The main network's job (d_common.all_jobs "main": EdgeGAT, cpsd_full_orient, sign-invariant loss, node PSD, N 2000,
MAIN_EPOCHS, seeds 123-125, data/splits_v2 N2000 train / val roles, 2 torch threads) with ONE change: the inputs are
the four sensor-layout pools of data/T25_mask (records.py draws one layout per structure per epoch, EPOCH_SEED
20261130; pools[0] is also the validation input: one fixed masked draw per validation structure).  The record is the
main network's (base 20261125), the labels are the T13 labels (byte-identical, checked by d_mask_prepare), so the
mask-trained and the dense-trained networks differ only by the masking.

Names: t25_mask_N2000_s<seed> (label set "orig") and t25_mask_<label set>_N2000_s<seed> otherwise, so a subprocess
launched by name (d_train --job) finds the label set again.  Memory: four pools at N 2000 = T17's footprint (~7 GB
resident, 9.4 GB committed per run): weight 1.0, at most three at once (CLAUDE.md rule 5).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as D  # noqa: E402
import d_mask_common as M  # noqa: E402

LABEL_SETS = ("orig", "v2")


def mask_name(seed: int, label_set: str = "orig") -> str:
    tag = "" if label_set == "orig" else f"{label_set}_"
    return f"t25_mask_{tag}N{D.MAIN_N}_s{seed}"


def job_specs(label_set: str | None = None, seeds=D.SEEDS) -> list[D.JobSpec]:
    """One label set's mask jobs (default: d_common.LABEL_SET if defined, else "orig"; pass "all" for both);
    same train / val lists and epochs as the main network.  d_train's hook calls job_specs() with no argument."""
    tr, va = D.SPLITS_V2 / f"N{D.MAIN_N}_train.txt", D.SPLITS_V2 / f"N{D.MAIN_N}_val.txt"
    pools = [str(p) for p in M.pool_dirs(M.DATA_ROOT)]
    label_set = label_set or getattr(D, "LABEL_SET", "orig")
    out = []
    for ls in (LABEL_SETS if label_set == "all" else (label_set,)):
        for s in seeds:
            out.append(D.JobSpec(mask_name(s, ls), "mask", D.MAIN_N, s, D.MAIN_EPOCHS, D.EDGE_FULL, Path(pools[0]), tr, va,
                                 ls, "T25 mask arm (EC-30/41): main network's job on 4 sensor-layout pools "
                                     "(masked + propagated inputs), one own record per structure",
                                 extra={"pools": pools}))
    return out


def run_job(spec: D.JobSpec, threads: int = D.THREADS, epochs: int | None = None, run_root: Path | None = None) -> int:
    import fr_train

    gates = M.RESULTS / "full_gates.json"
    if not gates.exists() or not json.loads(gates.read_text(encoding="utf-8")).get("pass"):
        raise SystemExit(f"{spec.name}: {gates} missing or failed - run d_mask_prepare --part data first")
    pools = [Path(p) for p in spec.extra["pools"]]
    names_tr, names_va = D.read_csv_lines(spec.train_list), D.read_csv_lines(spec.val_list)
    miss = [p / n for p in pools for n in names_tr if not (p / n).exists()]
    miss += [pools[0] / n for n in names_va if not (pools[0] / n).exists()]
    if miss:
        raise SystemExit(f"{spec.name}: {len(miss)} samples missing, e.g. {miss[0]}")
    fields = {f.name for f in dataclasses.fields(fr_train.Job)}
    kw = dict(name=spec.name, arch="edgegat", n=spec.n, edge_feature_mode=spec.edge, epochs=spec.epochs, seed=spec.seed,
              note=spec.note, shape_loss="signinv", node_feature_mode="psd")
    if "label_set" in fields:
        kw["label_set"] = spec.label_set
    elif spec.label_set != "orig":
        raise SystemExit(f"{spec.name}: fr_train.Job has no label_set field yet (WP-A)")
    job = fr_train.Job(**kw)
    return fr_train.train(job, threads=threads, resume_every=25, epochs=epochs, run_root=run_root,
                          train_list=spec.train_list, val_list=spec.val_list, pool=pools[0], pools=pools)
