"""T22 step 1 - fit the measurement-noise floor ALPHA_s for the paper's support excitation on the nine FE twins.

    python tools/run_stage.py pipeline/y_fit_noise.py [--alpha X]

Exactly T20's fit (v_fit_noise.py), for the excitation T20 left out: each LOOCV bridge's FE twin (s6's deterministic
solve, all 15 modes), simulated for the field record's length under the paper's support excitation with T18's draw
(SeedSequence([20261140, bridge, 0])), read at the field sensors.  White noise sigma = ALPHA_s x the in-band RMS
over the deck nodes is added before the 1.5-20 Hz bandpass (v_common.simulate's rule); ALPHA_s is found by
bisection so that the median over the nine bridges of T18's peak_to_bg equals the field's median.  Noise draws:
SeedSequence([20261209, bridge]).  The SSI labels are not used.

Gate (noise_fit.json, "t18"): with ALPHA = 0 every statistic of T18's `supports` rows (bands, shares, peak_to_bg,
sensor spread, coherencies, T1 antiphase) is reproduced to 1e-6 relative.  Fit gate: the fitted median is within
1 % of the field's.

Noise can only lower peak_to_bg (it fills the background and the peaks alike), so a median that is already below the
field's at ALPHA = 0 has no solution; the scan table says how the statistics move with ALPHA either way.  --alpha X
records a chosen ALPHA_s instead of fitting one ("alpha_source": "manual"; the t18 gate still decides `pass`).
Rule recorded for T22 (--alpha 0.2): manual.  Peak-to-background cannot be matched for support excitation (16.65 at
ALPHA 0 < field 23.45).  0.2 matches the field's background coherency (0.477) and is within 0.02 of its coherency at
the modes (0.941); see noise_fit_scan.csv.
Writes results/T22_excitation_study/noise_fit.json, noise_fit_bridges.csv, noise_fit_scan.csv.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from copy import deepcopy  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

import y_common as Y  # noqa: E402
import v_fit_noise as VF  # noqa: E402

V, K, C = Y.V, Y.K, Y.C
SCAN = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
STAT_COLS = ["band_1.5_4", "band_4_8", "band_8_12", "band_12_20", "share_B1", "share_T1", "share_B2", "share_T2",
             "peak_to_bg", "sensor_spread", "coh_mode", "coh_bg", "t1_antiphase_pairs", "t1_antiphase"]


RULE_0P2 = ("manual. Peak-to-background cannot be matched for support excitation (16.65 at ALPHA 0 < field 23.45). "
            "0.2 matches the field's background coherency (0.477) and is within 0.02 of its coherency at the modes "
            "(0.941); see noise_fit_scan.csv.")


def bridge_job(s: str) -> dict:
    import s6_decomposition as S6
    import simulate_uniform_inertial_u3_white_noise as SIM
    from export_projected_graph import build_projected_graph_from_model
    from grid_modal_Kinematic_MPC import gdof0

    pos = list(C.LOOCV).index(s)
    d = np.load(C.REAL_FEATURES / s / "phase3_dataset_corrected.npz", allow_pickle=False)
    fo = np.load(C.FIELD_OUTPUTS / s / "data" / "field_modal_filtering_outputs.npz", allow_pickle=False)
    T = np.asarray(fo["raw_u3_timeseries_clean"]).shape[0] / float(d["fs_hz"])
    pkg = S6.load_graph_package(s, graph_root=str(S6.GRAPH_ROOT))
    near = pkg["nearest_fe_node_idx"].astype(int)
    params = deepcopy(S6._build_params(s))
    params["nmodes"] = S6.N_CANDIDATE_MODES
    params.pop("mode_col_swap", None)
    params.pop("mode_candidate_override", None)
    sr = S6.run_solver(params, ref_x_fracs=S6.REF_X_FRACS, tol_x=S6.REF_SENSOR_TOL_X)
    gp = build_projected_graph_from_model(sr.model, include_sensor_map=False)
    gids = np.asarray(gp["graph_node_ids"], dtype=np.int64)
    sup = set(int(v) for v in SIM._resolve_support_nodes(sr.model))
    is_sup = np.array([int(g) in sup for g in gids])
    if is_sup[near].any():
        raise RuntimeError(f"{s}: a field sensor maps to a support node")
    model = dict(sr.model)
    model["M_full"] = sr.M_full
    S = {"model": model, "Phi": np.asarray(sr.phi_full, float), "M": sr.M_full, "freqs": np.asarray(sr.freq_all_hz, float),
         "zrow": np.array([gdof0(int(g), 3) for g in gids]), "is_sup": is_sup}
    ss = np.random.SeedSequence([VF.T18_BASE, pos, 0])                       # T18's supports draw
    a, _ = V.support_record(S, ss, T)
    nt = a.shape[1]
    return {"structure": s, "T": T, "fe_f": d["fe_target_freq_hz"].astype(float),
            "t1_fe": d["fe_target_mode_shape"].astype(float)[near, 1], "sens": a[near],
            "ref": V._rms(V._bp(a)[~is_sup]),
            "noise": np.random.default_rng(np.random.SeedSequence([Y.FIT_NOISE_BASE, pos])).standard_normal((near.size, nt))}


def record(b: dict, alpha: float) -> np.ndarray:
    return V._bp(b["sens"] + alpha * b["ref"] * b["noise"])


def full_stats(b: dict, alpha: float) -> dict:
    import r_excitation_realism as R18
    import simulate_uniform_inertial_u3_white_noise as SIM

    f, S = R18.spectra(record(b, alpha), float(SIM.FS))
    st = R18.stats(f, S, b["fe_f"], b["t1_fe"])
    st.pop("_log_sensor_power")
    st.pop("_tot_norm")
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=None, help="record this ALPHA_s instead of fitting one")
    ap.add_argument("--rule", default=RULE_0P2, help="the rule behind a manual ALPHA_s (recorded in noise_fit.json)")
    a = ap.parse_args()
    t0 = time.time()
    with get_context("spawn").Pool(9) as pool:
        br = pool.map(bridge_job, list(C.LOOCV))
    rows18 = K.read_csv(VF.T18_DIR / "per_bridge.csv")
    t18 = {(r["structure"], r["source"]): r for r in rows18}
    target = float(np.median([float(t18[(s, "field")]["peak_to_bg"]) for s in C.LOOCV]))
    # gate: alpha 0 reproduces T18's supports statistics
    worst, per = 0.0, {}
    for b in br:
        st = full_stats(b, 0.0)
        ref = t18[(b["structure"], "supports")]
        for c in STAT_COLS:
            x, y = float(st[c]), float(ref[c])
            if np.isnan(x) and np.isnan(y):
                continue
            rel = abs(x - y) / max(abs(y), 1e-300)
            per[f"{b['structure']}/{c}"] = rel
            worst = max(worst, rel)
    gates = {"t18_reproduced": {"max_rel_diff": worst, "worst": max(per, key=per.get), "pass": worst < 1e-6}}

    med = lambda al: float(np.median([_ptb(b, al) for b in br]))  # noqa: E731
    m0 = med(0.0)
    out = {"target_field_median_peak_to_bg": target, "median_peak_to_bg_alpha0": m0}
    if a.alpha is not None:
        al, src = float(a.alpha), "manual"
        gates["fit"] = {"pass": True, "note": "alpha_s chosen, not fitted", "rule": a.rule}
        out["rule"] = a.rule
    elif m0 <= target:
        al, src = None, "unreachable"
        gates["fit"] = {"pass": False, "note": f"the median peak_to_bg is {m0:.2f} at ALPHA = 0, below the field's "
                                               f"{target:.2f}; noise only lowers it"}
    else:
        lo, hi = 0.0, 0.25
        while med(hi) > target and hi < 64:
            hi *= 2
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if med(mid) > target:
                lo = mid
            else:
                hi = mid
        al, src = 0.5 * (lo + hi), "fitted"
        miss = abs(med(al) - target) / target
        gates["fit"] = {"max_rel_miss": miss, "pass": miss < 0.01}
    # scan: how the statistics move with ALPHA (field in the first row)
    field = [r for r in rows18 if r["source"] == "field"]
    scan = [{"alpha": "field", "median_peak_to_bg": target,
             **{f"mean_{c}": float(np.nanmean([float(r[c]) for r in field])) for c in
                ("share_B1", "share_T1", "share_B2", "share_T2", "coh_mode", "coh_bg", "t1_antiphase")}}]
    for x in sorted(set(SCAN) | ({al} if al is not None else set())):
        sts = [full_stats(b, x) for b in br]
        scan.append({"alpha": x, "median_peak_to_bg": float(np.median([s["peak_to_bg"] for s in sts])),
                     **{f"mean_{c}": float(np.nanmean([s[c] for s in sts])) for c in
                        ("share_B1", "share_T1", "share_B2", "share_T2", "coh_mode", "coh_bg", "t1_antiphase")}})
    rows = [{"structure": b["structure"], "alpha_s": al, "peak_to_bg_alpha0": _ptb(b, 0.0),
             "peak_to_bg_at_alpha_s": _ptb(b, al) if al is not None else None,
             "peak_to_bg_field": float(t18[(b["structure"], "field")]["peak_to_bg"]), "record_s": round(b["T"], 1)}
            for b in br]
    Y.T22_RESULTS.mkdir(parents=True, exist_ok=True)
    K.write_csv(Y.T22_RESULTS / "noise_fit_bridges.csv", rows)
    K.write_csv(Y.T22_RESULTS / "noise_fit_scan.csv", scan)
    out.update({"alpha_s": al, "alpha_source": src, "median_peak_to_bg_at_alpha_s": med(al) if al is not None else None,
                "gates": gates, "pass": all(v["pass"] for v in gates.values()), "seconds": round(time.time() - t0, 1)})
    K.write_json(Y.NOISE_FIT, out)
    import json
    print(json.dumps(out, indent=1))
    for r in scan:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return 0 if out["pass"] else 1


def _ptb(b: dict, alpha: float) -> float:
    import simulate_uniform_inertial_u3_white_noise as SIM

    f, P = VF.psd(record(b, alpha), float(SIM.FS))
    return VF.peak_to_bg(f, P, b["fe_f"])


if __name__ == "__main__":
    sys.exit(main())
