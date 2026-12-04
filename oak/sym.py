"""oak-sym: Cold-P1 SUPERFLIP & Bipolar Neutron Space-Group + Origin Finder."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gemmi
import numpy as np

from oak.core import (
    OakData,
    add_common_io_args,
    get_radiation,
    load_reflections,
    optimal_grid_shape,
    write_ccp4_map,
    write_phased_mtz,
)


def _laue_residual(hkl: np.ndarray, intensity: np.ndarray, sg: gemmi.SpaceGroup) -> tuple[float, int]:
    asu = hkl.astype(np.int32, copy=True)
    sg.switch_to_asu(asu)
    _, idx, counts = np.unique(asu, axis=0, return_inverse=True, return_counts=True)
    idx = idx.reshape(-1)
    repeated = counts[idx] > 1
    total = intensity[repeated].sum()
    if total <= 0:
        return 0.0, 0
    means = np.bincount(idx, weights=intensity) / counts
    return float(np.abs(intensity[repeated] - means[idx[repeated]]).sum() / total), int(repeated.sum())


def _work_absences(hkl_w: np.ndarray, e2_w: np.ndarray, ops: gemmi.GroupOps) -> tuple[int, float, int]:
    cen_vecs = [tuple(c) for c in ops.cen_ops if tuple(c) != (0, 0, 0)]
    if cen_vecs:
        cent_abs = np.any((hkl_w @ np.asarray(cen_vecs, dtype=np.int32).T) % gemmi.Op.DEN != 0, axis=1)
        if (n_cv := int(np.sum(e2_w[cent_abs] > 0.28))) > 0:
            return n_cv, 1.0, 0
    else:
        cent_abs = np.zeros(len(hkl_w), dtype=bool)
    sg_e2 = e2_w[~cent_abs & ops.systematic_absences(hkl_w)]
    return 0, (float(np.mean(sg_e2)) if len(sg_e2) else 0.0), int(cent_abs.sum()) + len(sg_e2)


def _p1_map_from_data(data: OakData, sharp: bool = True) -> np.ndarray:
    nx, ny, nz = shape = optimal_grid_shape(data.cell, gemmi.SpaceGroup("P 1"), data.d_min, grid_factor=3.0)
    grid = np.zeros(shape, dtype=np.complex128)
    assert data.input_phases_deg is not None, "Input reflections lack phases and --map-in was not provided."
    fom = np.clip(data.input_fom, 0.0, 1.0) if data.input_fom is not None else np.ones_like(data.fp)
    w_idx = np.flatnonzero(data.work_mask & (data.fp > 0))
    fp_norm = data.fp[w_idx] / max(float(np.mean(data.fp[w_idx])), 1e-6)
    amp = ((0.65 * data.e_obs[w_idx] + 0.35 * fp_norm) if sharp else data.fp[w_idx]) * fom[w_idx]
    z = amp * np.exp(1j * np.deg2rad(data.input_phases_deg[w_idx].astype(np.float64)))
    h, k, l = data.hkl[w_idx, 0], data.hkl[w_idx, 1], data.hkl[w_idx, 2]
    grid[(-h) % nx, (-k) % ny, (-l) % nz] = z
    grid[h % nx, k % ny, l % nz] = np.conj(z)
    return np.fft.ifftn(grid).real.astype(np.float64)


def _trilin(cc_grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
    nx, ny, nz = cc_grid.shape
    u, v, w = (pts[:, 0] % 1.0) * nx, (pts[:, 1] % 1.0) * ny, (pts[:, 2] % 1.0) * nz
    fu, fv, fw = np.floor(u), np.floor(v), np.floor(w)
    i0, j0, k0 = fu.astype(np.int32) % nx, fv.astype(np.int32) % ny, fw.astype(np.int32) % nz
    i1, j1, k1 = (i0 + 1) % nx, (j0 + 1) % ny, (k0 + 1) % nz
    du, dv, dw = u - fu, v - fv, w - fw
    c0 = (cc_grid[i0, j0, k0] * (1 - du) + cc_grid[i1, j0, k0] * du) * (1 - dv) + (cc_grid[i0, j1, k0] * (1 - du) + cc_grid[i1, j1, k0] * du) * dv
    c1 = (cc_grid[i0, j0, k1] * (1 - du) + cc_grid[i1, j0, k1] * du) * (1 - dv) + (cc_grid[i0, j1, k1] * (1 - du) + cc_grid[i1, j1, k1] * du) * dv
    return c0 * (1 - dw) + c1 * dw


def _compute_rot_cc_maps(rho_p1: np.ndarray, radiation: str, rot_list: list[tuple[tuple[int, ...], ...]]) -> dict[tuple[tuple[int, ...], ...], np.ndarray]:
    """Compute Uranium-immune 3D-FFT normalized CC_sym(R, t) grids (Bipolar signed in -d mode)."""
    nx, ny, nz = rho_p1.shape
    z = 4.5 * np.tanh(((rho_p1 - float(np.mean(rho_p1))) / max(float(np.std(rho_p1)), 1e-12)) / 4.5)
    if radiation == "neutron":
        channels = [(0.65, np.sign(z) * (np.maximum(np.abs(z) - 0.55, 0.0) ** 1.4)), (0.20, np.maximum(z - 0.70, 0.0)), (0.15, np.maximum(-z - 0.70, 0.0))]
    else:
        channels = [(1.0, 0.80 * np.maximum(z - 0.55, 0.0) + 0.20 * z)]
    specs = [(wt, np.fft.fftn(s - float(np.mean(s))), float(np.sum((s - float(np.mean(s))) ** 2))) for wt, s in channels if float(np.std(s)) > 1e-8]
    KX, KY, KZ = np.meshgrid(
        np.fft.fftfreq(nx, d=1.0 / nx).astype(np.int32),
        np.fft.fftfreq(ny, d=1.0 / ny).astype(np.int32),
        np.fft.fftfreq(nz, d=1.0 / nz).astype(np.int32),
        indexing="ij",
    )
    w_sum = max(sum(w for w, _, _ in specs), 1e-12)
    cc_maps: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
    for r_key in rot_list:
        R = np.asarray(r_key, dtype=np.int32)
        m0, m1, m2 = (R[0, 0] * KX + R[1, 0] * KY + R[2, 0] * KZ) % nx, (R[0, 1] * KX + R[1, 1] * KY + R[2, 1] * KZ) % ny, (R[0, 2] * KX + R[1, 2] * KY + R[2, 2] * KZ) % nz
        cc_maps[r_key] = sum((wt / w_sum) * (np.fft.ifftn(Sk * np.conj(Sk[m0, m1, m2])).real / nrm) for wt, Sk, nrm in specs)
    return cc_maps


def _best_origin_for_sg(sg: gemmi.SpaceGroup, cc_maps: dict[tuple[tuple[int, ...], ...], np.ndarray], shape: tuple[int, int, int]) -> tuple[np.ndarray, float, float]:
    non_id, polar = [], [True, True, True]
    for op in sg.operations():
        R, t = np.asarray(op.rot, dtype=np.int32) // op.DEN, np.asarray(op.tran, dtype=np.float64) / op.DEN
        if np.array_equal(R, np.eye(3, dtype=np.int32)) and np.allclose(t % 1.0, 0.0):
            continue
        ImR = (np.eye(3, dtype=np.int32) - R).astype(np.float64)
        for a in range(3):
            polar[a] = polar[a] and not np.any(np.abs(ImR[:, a]) > 0)
        non_id.append((tuple(tuple(int(x) for x in row) for row in R), t, ImR))
    if not non_id:
        return np.zeros(3, dtype=np.float64), 1.0, 1.0

    if len(non_id) == 1 and np.allclose(non_id[0][2], 2.0 * np.eye(3)):
        cmap = cc_maps[non_id[0][0]]
        idx = np.unravel_index(int(np.argmax(cmap)), cmap.shape)
        seeds = [(0.5 * (np.array([idx[0] / cmap.shape[0], idx[1] / cmap.shape[1], idx[2] / cmap.shape[2]]) - non_id[0][1])) % 1.0]
    else:
        cap = 72 if sum(not p for p in polar) <= 2 else 48
        # An origin shift is redundant if every (I-R) maps it to a lattice translation.
        counts = np.clip(shape, 32, cap)
        periods = np.gcd.reduce(np.vstack([op[2] for op in non_id]).astype(int), axis=0)
        grids = [np.arange(n // np.gcd(n, p)) / n for n, p in zip(counts, periods)]
        OX, OY, OZ = np.meshgrid(grids[0], grids[1], grids[2], indexing="ij")
        o_pts = np.stack([OX.ravel(), OY.ravel(), OZ.ravel()], axis=1)
        vals = [_trilin(cc_maps[rk], tg[None, :] + o_pts @ ImR.T) for rk, tg, ImR in non_id]
        score = np.minimum.reduce(vals) + 0.35 * (sum(vals) / len(non_id))
        seeds = [o_pts[int(i)].copy() for i in np.argpartition(score, -min(4, len(score)))[-min(4, len(score)) :]]

    best_o, best_mean, best_min = np.zeros(3, dtype=np.float64), -9.0, -9.0
    for cur in seeds:
        for rad_step in (0.024, 0.005, 0.001):
            zg = [np.array([0.0]) if polar[a] else (cur[a] + np.linspace(-rad_step, rad_step, 9)) % 1.0 for a in range(3)]
            ZX, ZY, ZZ = np.meshgrid(zg[0], zg[1], zg[2], indexing="ij")
            zp = np.stack([ZX.ravel(), ZY.ravel(), ZZ.ravel()], axis=1)
            zv = [_trilin(cc_maps[rk], tg[None, :] + zp @ ImR.T) for rk, tg, ImR in non_id]
            cur = zp[int(np.argmax(np.minimum.reduce(zv) + 0.35 * (sum(zv) / len(non_id))))].copy()
        o_cand = np.array([0.0 if polar[a] else (float(cur[a]) % 1.0) for a in range(3)], dtype=np.float64)
        ccs = [float(_trilin(cc_maps[rk], (tg + ImR @ o_cand)[None, :])[0]) for rk, tg, ImR in non_id]
        mc, mnc = float(np.mean(ccs)), float(np.min(ccs))
        if mnc > best_min + 0.01 or (abs(mnc - best_min) <= 0.01 and mc > best_mean):
            best_o, best_mean, best_min = o_cand, mc, mnc
    return best_o, best_mean, best_min


def _symmetrize_map(rho_p1: np.ndarray, sg: gemmi.SpaceGroup, o_star: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz = rho_p1.shape
    KX, KY, KZ = np.meshgrid(
        np.fft.fftfreq(nx, d=1.0 / nx).astype(np.int32),
        np.fft.fftfreq(ny, d=1.0 / ny).astype(np.int32),
        np.fft.fftfreq(nz, d=1.0 / nz).astype(np.int32),
        indexing="ij",
    )
    G_std = np.fft.fftn(rho_p1.astype(np.float64)) * np.exp(2j * np.pi * (KX * o_star[0] + KY * o_star[1] + KZ * o_star[2]))
    ops = list(sg.operations())
    G_sym, G_abs = np.zeros_like(G_std), np.zeros(rho_p1.shape, dtype=np.float64)
    for op in ops:
        R_inv, t_g = np.asarray(op.inverse().rot, dtype=np.int32) // op.DEN, np.asarray(op.tran, dtype=np.float64) / op.DEN
        m0 = R_inv[0, 0] * KX + R_inv[1, 0] * KY + R_inv[2, 0] * KZ
        m1 = R_inv[0, 1] * KX + R_inv[1, 1] * KY + R_inv[2, 1] * KZ
        m2 = R_inv[0, 2] * KX + R_inv[1, 2] * KY + R_inv[2, 2] * KZ
        gm = G_std[m0 % nx, m1 % ny, m2 % nz]
        G_sym += gm * np.exp(2j * np.pi * (m0 * t_g[0] + m1 * t_g[1] + m2 * t_g[2]))
        G_abs += np.abs(gm)
    G_sym /= max(len(ops), 1)
    G_abs /= max(len(ops), 1)
    return (np.fft.ifftn(G_sym).real).astype(np.float32), G_sym, np.clip(np.abs(G_sym) / np.maximum(G_abs, 1e-12), 0.0, 1.0)


def _merge_and_export(data: OakData, sg: gemmi.SpaceGroup, sym_pack: tuple[np.ndarray, np.ndarray, np.ndarray] | None, mean_cc: float, out_mtz: str) -> dict:
    """Merge P1 OakData into `sg` with strict orbit-consistent FreeR_flag == free_val quarantine."""
    gops, rec_asu = sg.operations(), gemmi.ReciprocalAsu(sg)
    work_b: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    free_b: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    wval_keys: set[tuple[int, int, int]] = set()
    for i in range(len(data.hkl)):
        hk = (int(data.hkl[i, 0]), int(data.hkl[i, 1]), int(data.hkl[i, 2]))
        if gops.is_systematically_absent(hk):
            continue
        ah, _ = rec_asu.to_asu(hk, gops)
        key = (int(ah[0]), int(ah[1]), int(ah[2]))
        if not data.work_mask[i]:
            free_b.setdefault(key, []).append((float(data.fp[i]), float(data.sigfp[i])))
        else:
            work_b.setdefault(key, []).append((float(data.fp[i]), float(data.sigfp[i]), float(data.e_obs[i])))
            if data.wval_mask[i]:
                wval_keys.add(key)
    for fk in free_b:
        work_b.pop(fk, None)
        wval_keys.discard(fk)

    keys = sorted(set(work_b) | set(free_b))
    n, hkl_m = len(keys), np.asarray(keys, dtype=np.int32)
    fp_m, sig_m, e_m = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    free_m = np.full(n, 1 if data.free_val == 0 else 0, dtype=np.int32)
    work_m, wval_m = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for idx, key in enumerate(keys):
        arr = np.asarray(free_b[key] if key in free_b else work_b[key], dtype=np.float64)
        w = 1.0 / np.maximum(arr[:, 1], 1e-4) ** 2
        fp_m[idx], sig_m[idx] = float(np.sum(w * arr[:, 0]) / np.sum(w)), float(1.0 / math.sqrt(float(np.sum(w))))
        if key in free_b:
            free_m[idx] = int(data.free_val)
        else:
            e_m[idx], work_m[idx], wval_m[idx] = float(np.mean(arr[:, 2])), True, (key in wval_keys)

    d_sp = np.array([data.cell.calculate_d(list(h)) for h in hkl_m], dtype=np.float32)
    merged = OakData(
        cell=data.cell, sg=sg, radiation=data.radiation, hkl=hkl_m, fp=fp_m, sigfp=sig_m,
        d_spacings=d_sp, s2=(1.0 / (4.0 * np.maximum(d_sp, 1e-4) ** 2)).astype(np.float32),
        free_flag=free_m, free_val=data.free_val, work_mask=work_m, wval_mask=wval_m,
        train_mask=(work_m & ~wval_m), e_obs=e_m, e_pxrd=e_m.copy(),
        completeness=data.completeness, d_min=float(np.min(d_sp)) if n else data.d_min,
        mean_abs_e2_minus_1=data.mean_abs_e2_minus_1, input_phases_deg=None, input_fom=None,
    )

    phi_out, fom_out, fwt_out = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    if sym_pack is not None:
        rho_sym, G_sym, coh_grid = sym_pack
        nx, ny, nz = rho_sym.shape
        op_mats = [(np.asarray(op.rot, dtype=np.int32) // 24, np.asarray(op.tran, dtype=np.int32)) for op in gops]
        fom_base = float(np.clip(0.30 + 0.65 * max(mean_cc, 0.0), 0.15, 0.96))
        for idx in np.flatnonzero(work_m):
            hv = hkl_m[idx]
            ix, iy, iz = (-hv[0]) % nx, (-hv[1]) % ny, (-hv[2]) % nz
            z = complex(G_sym[ix, iy, iz])
            if gops.is_reflection_centric(hv.tolist()) and abs(z) > 1e-12:
                for r_mat, t24 in op_mats:
                    if np.all(r_mat.T @ hv == -hv):
                        c_ref = np.exp(1j * ((math.pi * (int(np.dot(hv, t24)) / 24.0)) % math.pi))
                        z = abs(z) * (c_ref if (z.real * c_ref.real + z.imag * c_ref.imag) >= 0 else -c_ref)
                        break
            if abs(z) > 1e-12:
                phi_out[idx] = float(math.degrees(math.atan2(z.imag, z.real)) % 360.0)
                fom_v = float(np.clip(fom_base * (0.35 + 0.65 * float(coh_grid[ix, iy, iz])), 0.05, 0.98))
                fom_out[idx], fwt_out[idx] = fom_v, fom_v * fp_m[idx]
    write_phased_mtz(out_mtz, merged, phi_out, fom_out, fwt=fwt_out)
    return {"n_merged": int(n), "n_work": int(np.sum(work_m)), "n_free": int(np.sum(~work_m))}


def main(argv: list[str] | None = None) -> int:
    epilog = (
        "Examples:\n"
        "  oak-sym -e p1_phased.mtz -o symm_phased.mtz --map-out symm.ccp4\n"
        "  oak-sym -d tgs_p1_phased.mtz -o tgs_p21.mtz --json-out sym.json\n"
        "  oak-sym -x tmp_p1.hkl --ins tmp_p1.ins --from-intensities\n"
    )
    ap = argparse.ArgumentParser(
        prog="oak-sym", description="OAK Cold-P1 SUPERFLIP & Bipolar Neutron Space-Group + Origin Finder.",
        epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_io_args(ap)
    ap.add_argument("-o", "--out", default=None, help="Output merged & symmetrized .mtz path")
    ap.add_argument("--map-in", default=None, help="Input P1 CCP4 map (default: synthesize from hklin phases)")
    ap.add_argument("--map-out", default=None, help="Optional symmetrized CCP4 map output path")
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    ap.add_argument("--from-intensities", action="store_true", help="Deduce SG from unphased Laue R_int + absences")
    ap.add_argument("--chiral", action="store_true", help="Restrict search to Sohncke (chiral) space groups")
    ap.add_argument("--sg-override", default=None, help="Force origin search & merge into specified space group")
    ap.add_argument("--cc-min", type=float, default=None, help="Min operator CC_sym cutoff (default: 0.45)")
    ap.add_argument("--lat-tol", type=float, default=1.5, help="Metric lattice angular tolerance in deg (default: 1.5)")
    args = ap.parse_args(argv)

    t0, rad = time.perf_counter(), get_radiation(args)
    data = load_reflections(
        args.hklin, rad, dmin=args.dmin, cell_vals=args.cell, sg_str=args.sg or "P 1", ins_path=args.ins,
        free_col=args.free_col, free_val=args.free_val, force_p1=False, hklf3=getattr(args, "hklf3", False),
    )

    intensity_mode = bool(args.from_intensities or (args.map_in is None and data.input_phases_deg is None))
    lat_ops = gemmi.find_lattice_symmetry(data.cell, "P", 0.20 if intensity_mode else float(args.lat_tol))
    lat_rots = {tuple(tuple(int(sgn * x) for x in r) for r in op.rot) for op in lat_ops for sgn in (1, -1)}

    rho_sharp = rho_fwt = None
    cc_maps: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
    if not intensity_mode:
        rho_sharp = np.array(gemmi.read_ccp4_map(args.map_in, setup=True).grid, dtype=np.float64) if args.map_in else _p1_map_from_data(data, sharp=True)
        rho_fwt = rho_sharp if args.map_in else _p1_map_from_data(data, sharp=False)
        cc_maps = _compute_rot_cc_maps(rho_sharp, rad, sorted({tuple(tuple(x // 24 for x in r) for r in rk) for rk in lat_rots}))

    cc_cut = float(args.cc_min) if args.cc_min is not None else 0.45
    e2m1 = float(data.mean_abs_e2_minus_1)
    looks_centric = (not args.chiral) and (e2m1 > 0.83)
    w_idx = np.flatnonzero(data.work_mask & (data.fp > 0))
    hkl_w, i_w, e2_w = data.hkl[w_idx], (data.fp[w_idx].astype(np.float64)) ** 2, (data.e_obs[w_idx].astype(np.float64)) ** 2
    laue_cache = {}

    cands: list[dict] = []
    sg_iter = [gemmi.SpaceGroup(args.sg_override)] if args.sg_override else [
        s for s in gemmi.spacegroup_table() if s.number <= 230 and s.ext != "1" and "(a)" not in s.hm and not s.hm.endswith("2a")
    ]
    for sg in sg_iter:
        if args.chiral and not sg.is_sohncke():
            continue
        ops = sg.operations()
        op_rots = [tuple(tuple(int(x) for x in r) for r in op.rot) for op in ops]
        if not args.sg_override and not all(rk in lat_rots for rk in op_rots):
            continue
        lkey = frozenset(op_rots) | frozenset(tuple(tuple(-x for x in r) for r in rk) for rk in op_rots)
        if lkey not in laue_cache:
            laue_cache[lkey] = _laue_residual(hkl_w, i_w, sg)
        r_int, n_equivalent = laue_cache[lkey]
        # Missing mates cannot establish a higher Laue class by intensity agreement.
        if intensity_mode and not args.sg_override and len(lkey) > 2 and n_equivalent < 12:
            continue
        if not args.sg_override and len(ops) > 1 and r_int > 0.20:
            continue
        n_cv, sg_e2, abs_spec = _work_absences(hkl_w, e2_w, ops)
        if not args.sg_override and (n_cv > 0 or sg_e2 > 0.38):
            continue
        o_star, mean_cc, min_cc = _best_origin_for_sg(sg, cc_maps, rho_sharp.shape) if rho_sharp is not None else (np.zeros(3), 1.0 - r_int, 1.0 - r_int)
        cands.append({
            "hm": sg.xhm(), "number": sg.number, "n_ops": len(ops), "is_ref": sg.is_reference_setting(), "is_cen": sg.is_centrosymmetric(),
            "centro_ok": (sg.is_centrosymmetric() == looks_centric) if not args.chiral else True,
            "r_int": round(r_int, 4), "n_equivalent_rows": n_equivalent, "abs_e2": round(sg_e2, 4), "abs_spec": abs_spec,
            "mean_cc": round(mean_cc, 4), "min_cc": round(min_cc, 4), "origin_shift": [round(float(x), 5) for x in o_star],
        })

    max_nt_cc = max((c["min_cc"] for c in cands if c["n_ops"] > 1), default=0.0)
    eff_cut = max(cc_cut, 0.72 * max_nt_cc)
    if intensity_mode:
        cands.sort(key=lambda c: (c["centro_ok"], c["n_ops"], c["abs_spec"], -round(c["r_int"], 3), c["mean_cc"], c["is_ref"], -c["number"]), reverse=True)
    else:
        def _sf_key(c: dict) -> tuple:
            req = max(eff_cut, 0.68) if (c["is_cen"] and e2m1 < 0.78 and not args.sg_override) else eff_cut
            ok = c["min_cc"] >= req
            return (ok, c["n_ops"] if ok else 1, round(c["mean_cc"] + 0.05 * min(c["abs_spec"], 18) / 18.0 - 0.15 * c["abs_e2"], 3), c["centro_ok"], c["is_ref"], -c["number"])
        cands.sort(key=_sf_key, reverse=True)

    if not cands:
        raise ValueError("No symmetry candidate satisfies the requested constraints")
    win = cands[0]
    sg_win = gemmi.SpaceGroup(win["hm"])
    mode_lbl = "INTENSITIES (Laue + Absences)" if intensity_mode else f"SUPERFLIP ({'Bipolar Neutron' if rad == 'neutron' else rad.upper()})"
    print(f"=== OAK-SYM [{mode_lbl}] | Cell: {[round(x, 3) for x in data.cell.parameters]} | <|E^2-1|>={data.mean_abs_e2_minus_1:.3f} ===")
    print(f"{'Rank':<5} {'SpaceGroup':<14} {'#':>3} {'|G|':>4} {'CC_mean':>8} {'CC_min':>8} {'R_int':>7}  {'Origin Shift (dx, dy, dz)'}")
    for rk, c in enumerate(cands[:8], 1):
        print(f"{'*' if rk == 1 else ' '}{rk:<4} {c['hm']:<14} {c['number']:>3} {c['n_ops']:>4} {c['mean_cc']:>8.4f} {c['min_cc']:>8.4f} {c['r_int']:>7.4f}  {c['origin_shift']}")

    sym_pack = _symmetrize_map(rho_fwt, sg_win, np.asarray(win["origin_shift"])) if rho_fwt is not None else None
    export_info = _merge_and_export(data, sg_win, sym_pack, win["mean_cc"], args.out) if args.out else {}
    if args.map_out and sym_pack is not None:
        write_ccp4_map(args.map_out, sym_pack[0], data.cell, sg_win)
    summary = {
        "mode": "intensities" if intensity_mode else "superflip", "radiation": rad,
        "evidence": "override" if args.sg_override else ("intensity_candidate" if intensity_mode else ("map_supported" if win["n_ops"] > 1 else "no_higher_map_symmetry")),
        "selected_spacegroup": win["hm"], "spacegroup_number": win["number"], "n_sym_ops": win["n_ops"],
        "origin_shift_abc": win["origin_shift"], "cc_sym_mean": win["mean_cc"], "cc_sym_min": win["min_cc"],
        "r_int_work": win["r_int"], "mean_abs_e2_minus_1": round(e2m1, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 3), "export": export_info, "top_candidates": cands[:8],
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2))
    print(f"Winner: {win['hm']} (#{win['number']}, |G|={win['n_ops']}) | CC_sym={win['mean_cc']:.4f} | R_int={win['r_int']:.4f} | {summary['elapsed_sec']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
