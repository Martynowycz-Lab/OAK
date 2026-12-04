"""oak.prep — Reflection Inspector, Anisotropy Normalizer, & P1 Expander (-x | -d | -e)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import gemmi
import numpy as np

from oak.core import (
    add_common_io_args,
    get_radiation,
    load_reflections,
    write_phased_mtz,
)

EXAMPLES = """Examples:
  oak-prep -e crambin_9pis.mtz
  oak-prep -e tyrosine_p1.hkl --ins tyrosine_p1.ins --p1 -o tyrosine_p1.mtz
  oak-prep -d crambin_neutron_4fc1.mtz -o 4fc1_norm.mtz --json-out prep.json
  oak-prep -x XDS_ASCII.HKL --dmin 1.00 -o xds_merged.mtz
"""


def _compute_fp_iso(data) -> tuple[np.ndarray, np.ndarray]:
    """Compute completeness-gated anisotropy-leveled amplitudes strictly from work reflections."""
    fp_iso = data.fp.astype(np.float64).copy()
    sig_iso = data.sigfp.astype(np.float64).copy()
    idx_w = np.flatnonzero(data.work_mask)
    if len(idx_w) < 80:
        return fp_iso.astype(np.float32), sig_iso.astype(np.float32)

    fmat = np.array(data.cell.frac.mat.tolist(), dtype=np.float64)
    q_all = data.hkl.astype(np.float64) @ fmat
    u_all = q_all / np.maximum(np.linalg.norm(q_all, axis=1, keepdims=True), 1e-8)
    u_w = u_all[idx_w]

    eps_w = data.eps[idx_w].astype(np.float64)
    i_w = (data.fp[idx_w].astype(np.float64) ** 2) / eps_w
    s2_w = data.s2[idx_w].astype(np.float64)
    n_sh = max(6, min(28, len(idx_w) // 180))
    edges = np.quantile(s2_w, np.linspace(0.0, 1.0, n_sh + 1))
    edges[0], edges[-1] = edges[0] - 1e-9, edges[-1] + 1e-9
    sh_id = np.clip(np.searchsorted(edges, s2_w, side="right") - 1, 0, n_sh - 1)
    sh_mean = np.array([max(float(np.mean(i_w[sh_id == si])), 1e-12) if np.any(sh_id == si) else 1.0 for si in range(n_sh)])

    y = np.log(np.maximum(i_w / sh_mean[sh_id], 1e-4))
    Xw = np.column_stack([u_w[:, 0] ** 2 - 1 / 3, u_w[:, 1] ** 2 - 1 / 3, 2 * u_w[:, 0] * u_w[:, 1], 2 * u_w[:, 0] * u_w[:, 2], 2 * u_w[:, 1] * u_w[:, 2]])
    Xa = np.column_stack([u_all[:, 0] ** 2 - 1 / 3, u_all[:, 1] ** 2 - 1 / 3, 2 * u_all[:, 0] * u_all[:, 1], 2 * u_all[:, 0] * u_all[:, 2], 2 * u_all[:, 1] * u_all[:, 2]])
    coef, *_ = np.linalg.lstsq(Xw, y, rcond=None)
    gate_c = float(np.clip((data.completeness - 0.50) / 0.35, 0.35, 1.0))
    scale = np.exp(-0.5 * np.clip(gate_c * (Xa @ coef), -2.6, 2.6))
    # Zero anisotropy-leveled active columns on FreeR test set to preserve zero-leak guarantee
    fp_out = np.where(data.work_mask, fp_iso * scale, data.fp).astype(np.float32)
    sig_out = np.where(data.work_mask, sig_iso * scale, data.sigfp).astype(np.float32)
    return fp_out, sig_out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="oak-prep",
        description="Inspect, normalize, anisotropy-level, or P1-expand crystallographic reflection files.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_io_args(p)
    p.add_argument("-o", "--out", type=str, default=None, help="Output normalized .mtz path")
    p.add_argument("--p1", action="store_true", help="Expand reflections to P1 Friedel hemisphere (orbit-consistent FreeR_flag)")
    p.add_argument("--free-frac", type=float, default=0.05, help="Free-R fraction to generate if absent (default: 0.05)")
    p.add_argument("--json-out", type=str, default=None, help="Optional JSON summary output path")
    return p


def main(argv: list[str] | None = None) -> None:
    t0 = time.time()
    args = build_parser().parse_args(argv)
    rad = get_radiation(args)
    data = load_reflections(
        args.hklin,
        radiation=rad,
        dmin=args.dmin,
        cell_vals=args.cell,
        sg_str=args.sg,
        ins_path=args.ins,
        free_col=args.free_col,
        free_val=args.free_val,
        force_p1=args.p1,
        create_free_frac=args.free_frac,
        hklf3=args.hklf3,
    )

    wm = data.work_mask
    d_max = round(float(np.max(data.d_spacings)), 3) if len(data.d_spacings) else 0.0
    snr_w = data.fp[wm] / np.maximum(data.sigfp[wm], 1e-6)
    mean_f_sig = round(float(np.mean(snr_w)), 2) if len(snr_w) else 0.0
    hi_m = wm & (data.d_spacings <= data.d_min * 1.08)
    hi_f_sig = round(float(np.mean(data.fp[hi_m] / np.maximum(data.sigfp[hi_m], 1e-6))), 2) if np.any(hi_m) else mean_f_sig
    ev = data.aniso_eigvals
    aniso_span = round(float(max(ev) - min(ev)), 4)

    e2m1 = data.mean_abs_e2_minus_1
    if e2m1 < 0.64:
        stat_note = "compressed (<0.64: dynamical scattering or twinning likely)"
    elif e2m1 > 0.88:
        stat_note = "hyper-centric (>0.88: centrosymmetric or strong substructure)"
    else:
        stat_note = "normal non-centrosymmetric Wilson (~0.736 ideal)"

    summary = {
        "input": str(args.hklin),
        "radiation": rad,
        "space_group": data.sg.xhm(),
        "space_group_number": data.sg.number,
        "n_symops": len(data.sg.operations()),
        "unit_cell": [round(x, 4) for x in (data.cell.a, data.cell.b, data.cell.c, data.cell.alpha, data.cell.beta, data.cell.gamma)],
        "cell_volume_A3": round(float(data.cell.volume), 2),
        "d_max_A": d_max,
        "d_min_A": data.d_min,
        "completeness": data.completeness,
        "n_total": int(len(data.hkl)),
        "n_work": int(np.sum(wm)),
        "n_wval": int(np.sum(data.wval_mask)),
        "n_free": int(np.sum(~wm)),
        "mean_f_over_sig_work": mean_f_sig,
        "high_shell_f_over_sig_work": hi_f_sig,
        "mean_abs_e2_minus_1": e2m1,
        "anisotropy_eigvals": list(ev),
        "anisotropy_delta_B": aniso_span,
        "elapsed_s": round(time.time() - t0, 3),
    }

    c = summary["unit_cell"]
    print(f"=== OAK-PREP ({rad.upper()}) ===")
    print(f"  Input file         : {args.hklin}")
    print(f"  Space group        : {data.sg.xhm()} (#{data.sg.number}, |G|={len(data.sg.operations())})")
    print(f"  Unit cell          : {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}  {c[3]:.2f} {c[4]:.2f} {c[5]:.2f}  (V={summary['cell_volume_A3']:.1f} A^3)")
    print(f"  Resolution         : {d_max:.2f} - {data.d_min:.3f} A  (completeness: {100.0 * data.completeness:.1f}%)")
    print(f"  Reflections        : {summary['n_total']} total | {summary['n_work']} work | {summary['n_wval']} WVal | {summary['n_free']} free (flag=={data.free_val})")
    print(f"  <F/sigF> (work)    : {mean_f_sig:.2f} overall | {hi_f_sig:.2f} outer shell")
    print(f"  <|E^2 - 1|> (acen) : {e2m1:.4f}  [{stat_note}]")
    print(f"  Anisotropy eigvals : ({ev[0]:+.3f}, {ev[1]:+.3f}, {ev[2]:+.3f})  [span={aniso_span:.3f}]")

    if args.out:
        fp_iso, sig_iso = _compute_fp_iso(data)
        phi_out = data.input_phases_deg if data.input_phases_deg is not None else np.zeros(len(data.hkl), dtype=np.float32)
        fom_out = data.input_fom if data.input_fom is not None else np.zeros(len(data.hkl), dtype=np.float32)
        extra = {
            "E_OBS": ("E", data.e_obs),
            "FP_ISO": ("F", fp_iso),
            "SIGFP_ISO": ("Q", sig_iso),
        }
        if rad == "electron":
            extra["E_PXRD"] = ("E", data.e_pxrd)
        write_phased_mtz(args.out, data, phi_out, fom_out, extra_cols=extra)
        summary["output_mtz"] = str(args.out)
        print(f"  Wrote MTZ          : {args.out}")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(f"  Wrote JSON         : {args.json_out}")


if __name__ == "__main__":
    main()
