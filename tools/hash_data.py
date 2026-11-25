"""SHA-256 of every file this repository needs but does not keep in git (data, networks, field files).

    python tools/run_stage.py tools/hash_data.py [--workers 4]

Writes DATA_MANIFEST.tsv.gz (tracked: path, bytes, sha256 per file) and data_summary.csv (per folder: files,
bytes, and a folder hash = sha256 of the sorted "path<TAB>sha256" lines), which DATA.md quotes.  Anyone who has
the data can check it against the public repository with --check.

    python tools/hash_data.py --check        # re-hash and compare with DATA_MANIFEST.tsv.gz
    python tools/run_stage.py tools/hash_data.py --add data/T22 [runs/ec/ec_t22_ ...]
                                             # additive: hash only the files under these path prefixes and merge their rows
                                             # into the manifest and data_summary.csv; every other row is kept byte for byte
                                             # (the absent T20 rows included).  Checked in the run: the rows outside the
                                             # prefixes are unchanged, and the summary of the old manifest reproduces the
                                             # old data_summary.csv, so the folder rows outside the prefixes are unchanged too.

data/T20 was removed on 2026-11-25: its rows stay in the manifest (do not regenerate it without the data), and
--check reports them as absent, not as failures.  Without --check the manifest would be rewritten WITHOUT them;
run that only after restoring the data.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOTS = ["data", "runs", "field_measurements_raw", "SSI_modal_infor", "phase3_real_graphs",
         "experiments/E6_controls/task2_raw", "experiments/E19_mode_identification/cache",
         "experiments/E18_population_basis/prior.npz"]
SKIP_PARTS = {"__pycache__"}
REMOVED_PREFIX = "data/T20/"  # removed 2026-11-25; the manifest and data_summary.csv keep its rows
MANIFEST = REPO / "DATA_MANIFEST.tsv.gz"
SUMMARY = REPO / "data_summary.csv"


def files() -> list[Path]:
    out = []
    for r in ROOTS:
        p = REPO / r
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and not SKIP_PARTS & set(f.parts)
                    and not f.name.endswith(".tmp") and "_verify_" not in f.as_posix()
                    and "/runs/repro/" not in f.as_posix()]
    return sorted(out)


def sha(p: str) -> tuple[str, int, str]:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return p, Path(p).stat().st_size, h.hexdigest()


def folder_of(rel: str) -> str:
    parts = rel.split("/")
    depth = 3 if parts[0] in ("data", "runs") else 2
    return "/".join(parts[:depth]) if len(parts) > depth else "/".join(parts[:-1]) or rel


def summary_rows(rows: list) -> list[list]:
    groups: dict[str, list] = {}
    for p, n, h in rows:
        groups.setdefault(folder_of(p), []).append((p, n, h))
    out = []
    for g in sorted(groups):
        lines = "".join(f"{p}\t{h}\n" for p, _n, h in sorted(groups[g]))
        out.append([g, len(groups[g]), sum(n for _p, n, _h in groups[g]), hashlib.sha256(lines.encode("utf-8")).hexdigest()])
    return out


def read_manifest() -> list[tuple]:
    with gzip.open(MANIFEST, "rt", encoding="utf-8") as fh:
        return [(r[0], int(r[1]), r[2]) for r in csv.reader(fh, delimiter="\t") if r[0] != "path"]


def add(prefixes: list[str], workers: int) -> int:
    """Additive mode: rows under `prefixes` are re-hashed and replaced; all other manifest rows are kept as they are."""
    old = read_manifest()
    old_summary = [[r[0], int(r[1]), int(r[2]), r[3]] for r in csv.reader(SUMMARY.open(encoding="utf-8")) if r[0] != "folder"]
    if summary_rows(old) != old_summary:
        print("refused: the old manifest does not reproduce the old data_summary.csv")
        return 1
    pre = tuple(p.rstrip("/") for p in prefixes)
    # a prefix ending in "_" matches any path that starts with it (runs/ec/ec_t22_); otherwise a folder or a file
    sel = lambda rel: any(rel.startswith(q) if q.endswith("_") else (rel == q or rel.startswith(q + "/")) for q in pre)
    fl = [f for f in files() if sel(f.relative_to(REPO).as_posix())]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        new = [(Path(p).relative_to(REPO).as_posix(), n, h) for p, n, h in ex.map(sha, map(str, fl), chunksize=64)]
    keep = [r for r in old if not sel(r[0])]
    rows = sorted(keep + new, key=lambda r: Path(r[0]))        # files()'s own order (sorted Paths)
    # old rows outside the prefixes: identical, in the same order, in the new manifest
    assert [r for r in rows if not sel(r[0])] == keep, "rows outside the prefixes changed"
    with gzip.open(MANIFEST, "wt", newline="", encoding="utf-8", compresslevel=9) as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["path", "bytes", "sha256"])
        w.writerows(rows)
    new_summary = summary_rows(rows)
    old_by = {r[0]: r for r in old_summary}
    changed = [r[0] for r in new_summary if r[0] in old_by and old_by[r[0]] != r]
    dropped = [f for f in old_by if f not in {r[0] for r in new_summary}]
    with SUMMARY.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["folder", "files", "bytes", "folder_sha256"])
        w.writerows(new_summary)
    print(f"added/replaced {len(new)} files under {', '.join(pre)}; {len(keep)} other rows kept; "
          f"summary folders: {len(old_summary)} -> {len(new_summary)}; old folders changed: {len(changed)}, dropped: {len(dropped)}")
    return 0 if not changed and not dropped else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--add", nargs="+", metavar="PREFIX", help="additive: re-hash only files under these path prefixes")
    a = ap.parse_args()
    if a.add:
        return add(a.add, a.workers)
    fl = files()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [(Path(p).relative_to(REPO).as_posix(), n, h) for p, n, h in ex.map(sha, map(str, fl), chunksize=64)]
    if a.check:
        ref = {}
        with gzip.open(MANIFEST, "rt", encoding="utf-8") as fh:
            for r in csv.reader(fh, delimiter="\t"):
                if r[0] != "path":
                    ref[r[0]] = (int(r[1]), r[2])
        cur = {p: (n, h) for p, n, h in rows}
        missing = sorted(set(ref) - set(cur))
        extra = sorted(set(cur) - set(ref))
        bad = sorted(p for p in set(ref) & set(cur) if ref[p] != cur[p])
        # data/T20 was removed on 2026-11-25 (its rows stay in the manifest): absent, not a failure, while the
        # whole folder is gone.  If any of it is back, every missing file counts again.
        removed = [p for p in missing if p.startswith(REMOVED_PREFIX)] \
            if not any(p.startswith(REMOVED_PREFIX) for p in cur) else []
        missing = [p for p in missing if p not in set(removed)]
        print(f"{len(ref)} in manifest, {len(cur)} on disk: {len(missing)} missing, {len(extra)} not in manifest, "
              f"{len(bad)} differ")
        if removed:
            print(f"{len(removed)} rows under {REMOVED_PREFIX} absent (removed 2026-11-25, 21.8 GB; not failures; "
                  f"regenerate: DATA.md)")
        for p in (missing + bad)[:20]:
            print("  ", p)
        return 0 if not missing and not bad else 1
    with gzip.open(MANIFEST, "wt", newline="", encoding="utf-8", compresslevel=9) as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["path", "bytes", "sha256"])
        w.writerows(rows)
    groups: dict[str, list] = {}
    for p, n, h in rows:
        groups.setdefault(folder_of(p), []).append((p, n, h))
    with SUMMARY.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["folder", "files", "bytes", "folder_sha256"])
        for g in sorted(groups):
            lines = "".join(f"{p}\t{h}\n" for p, _n, h in sorted(groups[g]))
            w.writerow([g, len(groups[g]), sum(n for _p, n, _h in groups[g]),
                        hashlib.sha256(lines.encode("utf-8")).hexdigest()])
    print(f"{len(rows)} files, {sum(n for _p, n, _h in rows) / 1e9:.1f} GB -> {MANIFEST.name}, {SUMMARY.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
