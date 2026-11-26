"""T25 downstream re-run (WP-D) - shared paths, job registry, test-set registry, statistics.

Every d_*.py stage imports this.  Run from the repository root through tools/run_stage.py.

The decided protocol (2026-11-26): own excitation record per structure, ONE record per training structure
(60 s white uncorrelated support excitation, fr_train.train(pools=None)), sign-invariant shape loss + 0.25 x
frequency MSE, EdgeGATConv (hidden 32, 3 layers, 4 heads), edges cpsd_full_orient (802-d) unless an EC-04 arm
says otherwise, seeds 123-125, relabelled labels (label_set "v2" is the default of every new run; "orig" = the stored labels).

  kind    names                                          N        epochs   seeds
  main    t25_main_N2000_s<seed>                          2000     5000     123-125
  sweep   t25_sweep_N<N>_s<seed>                          100..5000 1000    123-125   (data/splits_v2)
  ec04    t25_ec04_<arm>_N600_s<seed>, arm in             600      1000     123-125   (EC-04 edge-input ablation)
          real_orient (402-d), mag_orient (402-d), orient (2-d); the 'full' arm (802-d) IS t25_sweep_N600
  mask    WP-C's sensor-mask arm (d_mask_*.py), scheduled through the hook in d_train.py

Where things live: runs/T25/<name> (mock: runs/T25_mock/<name>), results/T25_downstream/<analysis>/
(mock: results/T25_downstream/_mock/<analysis>/).  Test sets are a PARAMETER of every scoring stage; the sealed
T24 sets are never read unless named on the command line.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fr_common as C  # noqa: E402  (puts REPO and pipeline/ on sys.path)

REPO = C.REPO
MODES = tuple(C.MODE_NAMES)
DATA = REPO / "data"
T25_RUNS = REPO / "runs" / "T25"
T25_MOCK_RUNS = REPO / "runs" / "T25_mock"
T25_RESULTS = REPO / "results" / "T25_downstream"
T25_MOCK_RESULTS = T25_RESULTS / "_mock"
EC_RUNS = REPO / "runs" / "ec"
LOGS = REPO / "logs"

SPLITS_V2 = DATA / "splits_v2"           # WP-B: nested sweep splits, fixed roles, same file names as data/splits
SPLITS_V1 = DATA / "splits"
TEST_LIST = SPLITS_V1 / "test.txt"       # the 500 paper test structures (identical in splits_v2)
POOL2000 = DATA / "T13" / "trainval_N2000" / "samples"   # own record, base 20261125, N <= 2000 train + val
POOL5000 = DATA / "T25_pool5000" / "samples"             # WP-B: one own record for the 5000 pool structures

SEEDS = (123, 124, 125)
LABEL_SET = "v2"        # default label set of every new T25 run (R1 relabel); the launcher sets it (d_train --label-set)
SWEEP_N = (100, 200, 400, 600, 800, 1000, 2000, 5000)
MAIN_N, MAIN_EPOCHS, SWEEP_EPOCHS = 2000, 5000, 1000
EC04_N = 600
EDGE_FULL = "cpsd_full_orient"
CKPTS = ("best_model", "best_shape_model", "last_model")
BOOT_N, BOOT_SEED = 2000, 20261226
THREADS = 2


# ------------------------------------------------------------------------------------------ mock switch
_MOCK = False


def set_mock(flag: bool) -> None:
    global _MOCK
    _MOCK = bool(flag)


def is_mock() -> bool:
    return _MOCK


def runs_root() -> Path:
    return T25_MOCK_RUNS if _MOCK else T25_RUNS


def results_root() -> Path:
    return T25_MOCK_RESULTS if _MOCK else T25_RESULTS


def out_dir(analysis: str) -> Path:
    p = results_root() / analysis
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------ job registry
@dataclass(frozen=True)
class JobSpec:
    name: str
    kind: str                    # main | sweep | ec04 | mask | mock
    n: int
    seed: int
    epochs: int
    edge: str
    pool: Path
    train_list: Path
    val_list: Path
    label_set: str = "orig"
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def weight(self) -> float:
        """Memory budget units (hard rule 5: at most 3 N = 2000 networks at once; 1 unit ~ one N = 2000 net)."""
        return max(0.25, self.n / 2000.0) if self.n >= 1000 else 0.25


def _pool_for(n: int) -> Path:
    return POOL5000 if n > 2000 else POOL2000


def _lists(n: int, splits: Path) -> tuple[Path, Path]:
    return splits / f"N{n}_train.txt", splits / f"N{n}_val.txt"


def main_name(seed: int) -> str:
    return f"t25_main_N{MAIN_N}_s{seed}"


def sweep_name(n: int, seed: int) -> str:
    return f"t25_sweep_N{n}_s{seed}"


EC04_ARMS = {"real_orient": "cpsd_real_orient", "mag_orient": "cpsd_mag_orient", "orient": "geom_orient"}
EC04_LABEL = {"full": "complex coherency + orientation (802-d)", "real_orient": "real part + orientation (402-d)",
              "mag_orient": "magnitude + orientation (402-d)", "orient": "orientation only (2-d)"}


def ec04_name(arm: str, seed: int) -> str:
    return f"t25_ec04_{arm}_N{EC04_N}_s{seed}"


def ec04_run_of(arm: str, seed: int) -> str:
    """The run name of an EC-04 arm; the full-coherency arm is the sweep's N = 600 network (reused, not retrained)."""
    return sweep_name(EC04_N, seed) if arm == "full" else ec04_name(arm, seed)


def all_jobs(label_set: str = "v2", seeds=SEEDS) -> dict[str, JobSpec]:
    jobs: dict[str, JobSpec] = {}
    for s in seeds:
        tr, va = _lists(MAIN_N, SPLITS_V2)
        jobs[main_name(s)] = JobSpec(main_name(s), "main", MAIN_N, s, MAIN_EPOCHS, EDGE_FULL, POOL2000, tr, va,
                                     label_set, "T25 main network: N 2000, 5000 epochs, one own record per structure")
    for n in SWEEP_N:
        for s in seeds:
            tr, va = _lists(n, SPLITS_V2)
            jobs[sweep_name(n, s)] = JobSpec(sweep_name(n, s), "sweep", n, s, SWEEP_EPOCHS, EDGE_FULL, _pool_for(n),
                                             tr, va, label_set, f"T25 population-size sweep: N {n}, {SWEEP_EPOCHS} epochs")
    for arm, edge in EC04_ARMS.items():
        for s in seeds:
            tr, va = _lists(EC04_N, SPLITS_V2)
            jobs[ec04_name(arm, s)] = JobSpec(ec04_name(arm, s), "ec04", EC04_N, s, SWEEP_EPOCHS, edge, POOL2000, tr, va,
                                              label_set, f"T25 EC-04 edge-input ablation, N {EC04_N}: {EC04_LABEL[arm]}")
    return jobs


def mock_jobs(label_set: str = "orig") -> dict[str, JobSpec]:
    """One tiny job per job type: N = 100 from data/T13/trainval_N2000 and data/splits (the paper's unions), 3 epochs."""
    tr, va = _lists(100, SPLITS_V1)
    out = {}
    for kind, edge in (("main", EDGE_FULL), ("sweep", EDGE_FULL), ("ec04_real_orient", "cpsd_real_orient"),
                       ("ec04_mag_orient", "cpsd_mag_orient"), ("ec04_orient", "geom_orient")):
        nm = f"t25m_{kind}_N100_s123" + ("" if label_set == "orig" else f"_{label_set}")
        out[nm] = JobSpec(nm, "mock", 100, 123, 3, edge, POOL2000, tr, va, label_set, f"T25 mock of {kind}")
    return out


# ------------------------------------------------------------------------------------------ run resolution
def resolve_run(name: str) -> Path:
    """A run folder from its name (T25 runs, T25 mock runs, the earlier runs/ec) or an explicit path."""
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    for root in (runs_root(), T25_RUNS, T25_MOCK_RUNS, EC_RUNS, REPO / "runs"):
        if (root / name).exists():
            return root / name
    raise FileNotFoundError(f"no run folder {name!r} under runs/T25, runs/T25_mock or runs/ec")


def run_group(name: str) -> str:
    """The run name without its seed (t25_sweep_N600_s123 -> t25_sweep_N600): the unit seed spread is reported over."""
    import re
    return re.sub(r"_s\d+$", "", name)


def run_seed(name: str) -> int | None:
    import re
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def ckpt_info(run_dir: Path, ckpt: str = "best_model") -> dict:
    """Edge mode, dims and epoch of a stored checkpoint (the run's own record of what it was trained on)."""
    import torch
    ck = torch.load(Path(run_dir) / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    return {"edge": cfg.get("edge_feature_mode"), "edge_dim": int(cfg["edge_feat_dim"]), "node_dim": int(cfg["node_feat_dim"]),
            "epoch": int(ck.get("epoch", -1)), "val_loss": float(ck.get("val_loss", float("nan")))}


# ------------------------------------------------------------------------------------------ test sets
@dataclass(frozen=True)
class TestSet:
    name: str
    dir: Path
    base: int | None              # excitation base: SeedSequence([base, structure index]); None = unknown (pass --exc-base)
    t_total: float = 60.0
    sealed: bool = False


def _samples_dir(d: Path) -> Path:
    return d / "samples" if (d / "samples").is_dir() else d


def test_sets() -> dict[str, TestSet]:
    t22 = ("test_T30", "test_noise_a020", "test_noise_a050", "test_noise_a100", "test_col1", "test_col2", "test_nb",
           "test_rho05", "test_rho09", "test_rho10")
    out = {"paper_varexc": TestSet("paper_varexc", DATA / "T11" / "paper_varexc" / "samples", 20261126),
           "paper_varexc_T120": TestSet("paper_varexc_T120", DATA / "T13" / "paper_varexc_T120" / "samples", 20261126, 120.0)}
    for k in t22:
        out[k] = TestSet(k, DATA / "T22" / k / "samples", 20261126, 30.0 if k == "test_T30" else 60.0)
    # sealed sets (WP-A): scored once, at the end; the base is read from the folder's meta.json if it has one
    for k in ("T24_unseen_in", "T24_unseen_out"):
        d = _samples_dir(DATA / k)
        base = None
        for meta in (DATA / k / "meta.json", DATA / k / "prepare_summary.json"):
            if meta.exists():
                base = json.loads(meta.read_text(encoding="utf-8")).get("base")
        out[k] = TestSet(k, d, int(base) if base else None, sealed=True)
    return out


def test_files(name_or_dir: str, limit: int | None = None) -> list[Path]:
    """The structures of a test set: the 500 paper test names (data/splits/test.txt) for the paper-structure sets,
    every *.npz of the folder for the T24 sets and for an explicit directory."""
    ts = test_sets().get(name_or_dir)
    if ts is None:
        d = Path(name_or_dir)
        if not d.is_dir():
            raise SystemExit(f"unknown test set {name_or_dir!r}; known: {sorted(test_sets())}")
        ts = TestSet(d.name, _samples_dir(d), None)
    if ts.sealed:
        if not ts.dir.is_dir():
            raise SystemExit(f"sealed test set {ts.name} not found at {ts.dir}")
        files = sorted(ts.dir.glob("*.npz"))
    else:
        names = [s.strip() for s in TEST_LIST.read_text(encoding="utf-8").splitlines() if s.strip()]
        files = [ts.dir / n for n in names]
        miss = [f for f in files if not f.exists()]
        if miss:
            raise SystemExit(f"{len(miss)} samples of {ts.name} missing, e.g. {miss[0]}")
    return files[:limit] if limit else files


def spread_files(files: list[Path], k: int) -> list[Path]:
    """k structures spread over the Ng strata (mock runs: k/4 per girder count, first ones)."""
    per = max(1, k // 4)
    out = []
    for g in C.NG_VALUES:
        out += [f for f in files if f"_Ng{g}_" in f.name][:per]
    return out


def sample_ng(name: str) -> int:
    return int(Path(name).name.split("_Ng")[1][0])


def sample_index(name: str) -> int:
    return int(Path(name).stem.split("_")[1])


# ------------------------------------------------------------------------------------------ datasets / labels
def load_dataset(files: list[Path], edge: str, label_set: str = "orig"):
    """Evaluation dataset of `files` for a network of edge mode `edge` (T25 edge modes installed).

    label_set "orig": the stored labels (EdgeGATConv_Modal_GNN.Phase2AEdgeDataset, signed targets).
    label_set "v2": WP-A's relabelled labels.  WP-A's loader is not in the tree yet; this is the ONE place to
    adapt once it lands (label_sets.py).  Until then "v2" raises rather than silently scoring the old labels."""
    import fr_edge_modes
    import EdgeGATConv_Modal_GNN as eg

    fr_edge_modes.install_t25_modes()
    if label_set == "orig":
        return eg.Phase2AEdgeDataset([Path(f) for f in files], edge_feature_mode=edge, shape_target_mode="signed",
                                     expected_n_modes=4)
    try:
        import label_sets as LS
    except ImportError as e:  # pragma: no cover - WP-A not landed
        raise RuntimeError("label_set != 'orig' needs WP-A's label_sets.py (not present yet)") from e
    for fn in ("load_eval_dataset", "eval_dataset", "load_eval_samples", "make_dataset"):
        if hasattr(LS, fn):
            return getattr(LS, fn)([Path(f) for f in files], edge_feature_mode=edge, label_set=label_set)
    raise RuntimeError("label_sets.py has no evaluation loader under any of the names d_common.load_dataset tries")


def load_net(run_dir: Path, ckpt: str = "best_model"):
    """(model in eval mode on CPU, frequency stats, input-normalisation stats or None, checkpoint dict)."""
    import torch
    import fr_edge_modes
    import EdgeGATConv_Modal_GNN as eg
    from infer_phase2a_unseen_structure import load_frequency_normalization
    from infer_phase2a_unseen_structure_edgegat import load_input_normalization

    fr_edge_modes.install_t25_modes()
    ck = Path(run_dir) / "checkpoints" / f"{ckpt}.pt"
    model, checkpoint = eg.load_trained_model_checkpoint(ck, device=torch.device("cpu"))
    model.eval()
    fstats = load_frequency_normalization(checkpoint_path=ck, checkpoint=checkpoint, run_dir=Path(run_dir))
    return model, fstats, load_input_normalization(Path(run_dir)), checkpoint


# ------------------------------------------------------------------------------------------ statistics
def mac(u, v) -> float:
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return float(np.dot(u, v) ** 2 / (np.dot(u, u) * np.dot(v, v) + 1e-30))


def strat_boot(values, strata, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95 % bootstrap interval of the mean, resampling structures with replacement WITHIN each stratum (girder count
    Ng) so every replicate keeps the test set's Ng composition.  Unit: the test structure; replicates: n_boot;
    percentile interval; fixed seed.  (Random training seeds are NOT part of this interval - see seed_table.)"""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(strata)
    rng = np.random.default_rng(seed)
    tot = np.zeros(n_boot)
    for g in np.unique(s):
        x = v[s == g]
        tot += x[rng.integers(0, x.size, size=(n_boot, x.size))].sum(axis=1)
    m = tot / v.size
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sd(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if v.size > 1 else float("nan")


# ------------------------------------------------------------------------------------------ io
def write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    import gzip
    opener = (lambda p: gzip.open(p, "wt", newline="", encoding="utf-8")) if path.suffix == ".gz" else \
        (lambda p: open(p, "w", newline="", encoding="utf-8"))
    with opener(path) as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv_lines(path: Path) -> list[str]:
    return [s.strip() for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def read_csv(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    import gzip
    opener = (lambda p: gzip.open(p, "rt", newline="", encoding="utf-8")) if path.suffix == ".gz" else \
        (lambda p: open(p, "r", newline="", encoding="utf-8"))
    with opener(path) as fh:
        return list(csv.DictReader(fh))


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def num(rows: list[dict], col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows], dtype=np.float64)


def fmt_s(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def keep_awake() -> None:
    C.keep_awake()


def log(msg: str) -> None:
    print(msg, flush=True)
