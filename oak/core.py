"""oak.core — Shared I/O, Multi-Radiation Scattering (-x/-d/-e), Normalization, & GPU FFT Primitives."""
from __future__ import annotations

import argparse, hashlib, math, re, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import gemmi, numpy as np, torch

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

@dataclass
class OakData:
    cell: gemmi.UnitCell; sg: gemmi.SpaceGroup; radiation: str
    hkl: np.ndarray; fp: np.ndarray; sigfp: np.ndarray; d_spacings: np.ndarray; s2: np.ndarray
    free_flag: np.ndarray; free_val: int; work_mask: np.ndarray; wval_mask: np.ndarray; train_mask: np.ndarray
    e_obs: np.ndarray; e_pxrd: np.ndarray; completeness: float; d_min: float; mean_abs_e2_minus_1: float
    input_phases_deg: np.ndarray | None = None; input_fom: np.ndarray | None = None
    eps: np.ndarray | None = None; is_centric: np.ndarray | None = None
    aniso_eigvals: tuple[float, float, float] = (1.0, 1.0, 1.0)
    work_fold: np.ndarray | None = None

def add_common_io_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("hklin", help="Input reflection file (.mtz, SHELX .hkl, XDS_ASCII.HKL, or *-sf.cif)")
    rg = parser.add_mutually_exclusive_group()
    rg.add_argument("-x", "--xray", dest="radiation", action="store_const", const="xray", help="X-ray scattering (it92)")
    rg.add_argument("-d", "--neutron", dest="radiation", action="store_const", const="neutron", help="Neutron nuclear scattering (Sears92: H=-3.739 fm, D=+6.671 fm)")
    rg.add_argument("-e", "--electron", dest="radiation", action="store_const", const="electron", help="Electron Mott-Bethe scattering (c4322, default)")
    parser.set_defaults(radiation="electron")
    parser.add_argument("--cell", nargs=6, type=float, default=None, metavar=("A", "B", "C", "AL", "BE", "GA"), help="Unit cell (for raw SHELX .hkl)")
    parser.add_argument("--sg", type=str, default=None, help="Space group name or number (for raw SHELX .hkl)")
    parser.add_argument("--ins", type=str, default=None, help="SHELX .ins/.res file providing CELL, SYMM, and SFAC")
    parser.add_argument("--hklf3", action="store_true", help="Treat SHELX .hkl column 4 as amplitude F instead of intensity I")
    parser.add_argument("--dmin", type=float, default=None, help="High-resolution cutoff in Angstroms")
    parser.add_argument("--free-col", type=str, default=None, help="Explicit Free-R flag column name in .mtz")
    parser.add_argument("--free-val", type=int, default=0, help="Free-R test flag integer value (default: 0)")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: auto, cuda, cuda:0,1,2, mps, or cpu")
    return parser

def get_radiation(args: argparse.Namespace) -> str:
    rad = getattr(args, "radiation", None) or "electron"
    if rad not in ("xray", "neutron", "electron"): raise ValueError(f"Unsupported radiation '{rad}'; expected xray, neutron, or electron.")
    return rad

def select_devices(device_str: str = "auto") -> list[torch.device]:
    s = (device_str or "auto").strip().lower()
    if s == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0: return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        return [torch.device("mps")] if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else [torch.device("cpu")]
    if "," in s: return [torch.device(f"cuda:{p.strip()}" if p.strip().isdigit() else p.strip()) for p in s.split(",")]
    return [torch.device("cuda:0" if s == "cuda" else s)]

def _resolve_sg(sg_str: str | int | None) -> gemmi.SpaceGroup:
    if sg_str is None: return gemmi.find_spacegroup_by_name("P 1")
    sg = gemmi.find_spacegroup_by_number(int(str(sg_str).strip())) if (isinstance(sg_str, int) or str(sg_str).strip().isdigit()) else gemmi.find_spacegroup_by_name(str(sg_str).strip())
    if sg is None: raise ValueError(f"Unrecognized space group: {sg_str}")
    return sg

def parse_shelx_ins(ins_path: str | Path) -> dict[str, Any]:
    cell, latt, symm_ops, sfac, unit = None, 1, [gemmi.Op("x,y,z")], [], []
    for raw in Path(ins_path).read_text(errors="replace").splitlines():
        toks = raw.split("!")[0].strip().split()
        if not toks: continue
        kw = toks[0].upper()
        if kw == "CELL" and len(toks) >= 8: cell = gemmi.UnitCell(*[float(x) for x in toks[2:8]])
        elif kw == "LATT" and len(toks) >= 2: latt = int(toks[1])
        elif kw == "SYMM" and len(toks) >= 2: symm_ops.append(gemmi.Op("".join(toks[1:]).lower()))
        elif kw == "SFAC" and len(toks) >= 2 and toks[1][0].isalpha(): sfac.extend([t.strip("$").capitalize() for t in toks[1:] if t[0].isalpha()])
        elif kw == "UNIT" and len(toks) >= 2: unit = [float(x) for x in toks[1:]]
    cen = {1: [(0, 0, 0)], 2: [(0, 0, 0), (12, 12, 12)], 3: [(0, 0, 0), (16, 8, 8), (8, 16, 16)], 4: [(0, 0, 0), (0, 12, 12), (12, 0, 12), (12, 12, 0)], 5: [(0, 0, 0), (0, 12, 12)], 6: [(0, 0, 0), (12, 0, 12)], 7: [(0, 0, 0), (12, 12, 0)]}.get(abs(latt), [(0, 0, 0)])
    full_ops = []
    for op in symm_ops:
        for inv in ([1] if latt < 0 else [1, -1]):
            for tx, ty, tz in cen:
                o = gemmi.Op(); o.rot = [[inv * r for r in row] for row in op.rot]; o.tran = [(op.tran[0] + tx) % 24, (op.tran[1] + ty) % 24, (op.tran[2] + tz) % 24]
                full_ops.append(o)
    sg = gemmi.find_spacegroup_by_ops(gemmi.GroupOps(full_ops)) or gemmi.find_spacegroup_by_name("P 1")
    return {"cell": cell, "sg": sg, "sfac": sfac, "unit": unit, "formula": dict(zip(sfac, unit)) if len(unit) == len(sfac) else {}}

def _orbit_hash_u32(group: gemmi.SpaceGroup | gemmi.GroupOps, hkl: np.ndarray) -> np.ndarray:
    ops = group.operations() if isinstance(group, gemmi.SpaceGroup) else group
    ops.add_inversion()
    laue = gemmi.find_spacegroup_by_ops(ops)
    canonical = hkl.astype(np.int32, copy=True)
    if laue is not None:
        laue.switch_to_asu(canonical)
    else:
        # An oblique setting may have lattice operators absent from the tabulated settings.
        for i, row in enumerate(hkl.tolist()):
            canonical[i] = min(op.apply_to_hkl(row) for op in ops)
    return np.fromiter((int.from_bytes(hashlib.blake2s(f"{h},{k},{l}".encode(), digest_size=4).digest(),
                                      "little") for h,k,l in canonical.tolist()), dtype=np.uint32, count=len(hkl))

def _intensity_to_amplitude(i_obs: np.ndarray, sig_i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth positive approximation for weak intensities; strong observations use sqrt(I)."""
    sig = np.where(sig_i > 0, sig_i, np.nan); z = i_obs / sig
    fp = np.sqrt(np.maximum(np.where(z > 3.0, i_obs, sig * np.log1p(np.exp(np.clip(z, -20.0, 20.0))) * 0.85 + np.maximum(i_obs, 0.0) * 0.15), 1e-6))
    return fp.astype(np.float32), (0.5 * sig / np.maximum(fp, 0.25 * np.sqrt(sig))).astype(np.float32)

def _merge_unmerged_to_asu(hkl_in: np.ndarray, val_in: np.ndarray, sig_in: np.ndarray, sg: gemmi.SpaceGroup, is_intensity: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = hkl_in.any(axis=1) & np.isfinite(val_in) & np.isfinite(sig_in) & (sig_in > 0)
    if not keep.any():
        raise ValueError("No observations with finite values and positive uncertainties")
    asu = np.ascontiguousarray(hkl_in[keep], dtype=np.int32)
    sg.switch_to_asu(asu)
    keys, group = np.unique(asu, axis=0, return_inverse=True)
    group = group.ravel()
    w = 1.0 / np.maximum(sig_in[keep].astype(np.float64) ** 2, 1e-12)
    total = np.bincount(group, weights=w)
    v_u, s_u = np.bincount(group, weights=w * val_in[keep]) / total, 1.0 / np.sqrt(total)
    fp_u, sig_u = _intensity_to_amplitude(v_u, s_u) if is_intensity else (np.maximum(v_u, 1e-5).astype(np.float32), np.maximum(s_u, 1e-5).astype(np.float32))
    return keys, fp_u, sig_u

def _expand_asu_to_p1(hkl: np.ndarray, fp: np.ndarray, sigfp: np.ndarray, free_flag: np.ndarray, phi_deg: np.ndarray | None, fom: np.ndarray | None, sg_orig: gemmi.SpaceGroup):
    mtz = gemmi.Mtz(with_base=False)
    mtz.spacegroup, mtz.cell = sg_orig, gemmi.UnitCell(10.0, 10.0, 10.0, 90.0, 90.0, 90.0)
    mtz.add_dataset("HKL_base")
    cols = [("H", "H", hkl[:, 0]), ("K", "H", hkl[:, 1]), ("L", "H", hkl[:, 2]), ("FP", "F", fp), ("SIGFP", "Q", sigfp), ("FREE", "I", free_flag)]
    if phi_deg is not None: cols.append(("PHI", "P", phi_deg))
    if fom is not None: cols.append(("FOM", "W", fom))
    for lbl, tp, _ in cols: mtz.add_column(lbl, tp)
    mtz.set_data(np.column_stack([c[2] for c in cols]).astype(np.float32))
    mtz.expand_to_p1()
    mtz.ensure_asu()
    arr = np.array(mtz, copy=False)
    h_p1 = np.rint(arr[:, :3]).astype(np.int32)
    order = np.lexsort((h_p1[:, 2], h_p1[:, 1], h_p1[:, 0]))
    arr = arr[order]
    idx_phi = 6 if phi_deg is not None else None
    idx_fom = (7 if phi_deg is not None else 6) if fom is not None else None
    return (h_p1[order], arr[:, 3].astype(np.float32), arr[:, 4].astype(np.float32), np.rint(arr[:, 5]).astype(np.int32),
            (np.mod(arr[:, idx_phi], 360.0).astype(np.float32) if idx_phi is not None else None),
            (arr[:, idx_fom].astype(np.float32) if idx_fom is not None else None))

def _compute_normalized_es(cell: gemmi.UnitCell, hkl: np.ndarray, fp: np.ndarray, s2: np.ndarray, eps: np.ndarray, work_mask: np.ndarray, radiation: str, completeness: float, fit_mask: np.ndarray):
    e_obs, e_pxrd, idx_w = np.zeros(len(hkl), dtype=np.float32), np.zeros(len(hkl), dtype=np.float32), np.flatnonzero(work_mask)
    if len(idx_w) == 0: raise ValueError("No work reflections. Check the free-flag convention.")
    fit = fit_mask[idx_w]
    if not np.any(fit):
        raise ValueError("No training reflections available for normalization")
    q_cart = hkl[idx_w].astype(np.float64) @ np.array(cell.frac.mat.tolist(), dtype=np.float64)
    u = q_cart / np.maximum(np.linalg.norm(q_cart, axis=1, keepdims=True), 1e-8)
    i_w, s2_w = (fp[idx_w].astype(np.float64) ** 2) / eps[idx_w].astype(np.float64), s2[idx_w].astype(np.float64)
    n_sh = max(1, min(28, int(fit.sum()) // 180))
    edges = np.quantile(s2_w[fit], np.linspace(0.0, 1.0, n_sh + 1)); edges[0] -= 1e-9; edges[-1] += 1e-9
    sh_id = np.clip(np.searchsorted(edges, s2_w, side="right") - 1, 0, n_sh - 1)
    sh_mean = np.array([max(float(np.mean(i_w[fit & (sh_id == si)])), 1e-12) if np.any(fit & (sh_id == si)) else 1.0 for si in range(n_sh)])
    eigvals, fp_iso_w = (1.0, 1.0, 1.0), fp[idx_w].astype(np.float64).copy()
    if fit.sum() >= 80:
        X = np.column_stack([u[:, 0] ** 2 - 1 / 3, u[:, 1] ** 2 - 1 / 3, 2 * u[:, 0] * u[:, 1], 2 * u[:, 0] * u[:, 2], 2 * u[:, 1] * u[:, 2]])
        coef, *_ = np.linalg.lstsq(X[fit], np.log(np.maximum(i_w[fit] / sh_mean[sh_id[fit]], 1e-4)), rcond=None)
        fp_iso_w = fp_iso_w * np.exp(-0.5 * np.clip(float(np.clip((completeness - 0.50) / 0.35, 0.35, 1.0)) * (X @ coef), -2.6, 2.6))
        b11, b22, b12, b13, b23 = coef
        ev = np.linalg.eigvalsh(np.array([[b11, b12, b13], [b12, b22, b23], [b13, b23, -(b11 + b22)]]))
        eigvals = (round(float(ev[0]), 4), round(float(ev[1]), 4), round(float(ev[2]), 4))
    def _snorm(amp: np.ndarray) -> np.ndarray:
        out = np.empty_like(amp)
        for si in np.unique(sh_id):
            m = sh_id == si
            if np.any(m):
                eps_m = eps[idx_w[m]].astype(np.float64)
                used = m & fit
                if not np.any(used):
                    used = fit
                power = np.mean(amp[used] ** 2 / eps[idx_w[used]])
                out[m] = amp[m] / np.sqrt(eps_m * max(float(power), 1e-12))
        return np.clip(out, 0.0, 5.5).astype(np.float32)
    e_obs[idx_w] = _snorm(fp_iso_w)
    if radiation == "electron":
        fx = np.array([gemmi.Element("C").it92.calculate_sf(float(v)) for v in s2_w], dtype=np.float64)
        fe = np.maximum([gemmi.Element("C").c4322.calculate_sf(float(v)) for v in s2_w], 1e-4)
        e_pxrd[idx_w] = _snorm(fp_iso_w * (fx / fe))
    else: e_pxrd[idx_w] = e_obs[idx_w]
    return e_obs, e_pxrd, eigvals

def load_reflections(path: str | Path, radiation: str = "electron", dmin: float | None = None, cell_vals: list[float] | tuple[float, ...] | None = None,
                     sg_str: str | None = None, ins_path: str | Path | None = None, free_col: str | None = None, free_val: int = 0,
                     force_p1: bool = False, create_free_frac: float = 0.05, hklf3: bool = False) -> OakData:
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(f"Reflection file not found: {p}")
    ext = p.suffix.lower()
    ins_info = parse_shelx_ins(ins_path) if ins_path else (parse_shelx_ins(p.with_suffix(".ins")) if ext == ".hkl" and p.with_suffix(".ins").exists() else {})
    phi_in = fom_in = free_in = None
    if ext in (".mtz", ".cif", ".ent", ".sf"):
        status = None
        if ext == ".mtz":
            mtz = gemmi.read_mtz_file(str(p))
        else:
            blocks = list(gemmi.as_refln_blocks(gemmi.cif.read(str(p))))
            if len(blocks) != 1:
                raise ValueError("Select one diffraction block from the reflection CIF.")
            rb = blocks[0]
            status = np.array(list(rb.block.find_values("_refln.status")))
            mtz = gemmi.CifToMtz().convert_block_to_mtz(rb)
        if sg_str:
            mtz.spacegroup = _resolve_sg(sg_str)
        mtz.ensure_asu()
        cell, sg = (gemmi.UnitCell(*cell_vals) if cell_vals else mtz.cell), (_resolve_sg(sg_str) if sg_str else (mtz.spacegroup or gemmi.find_spacegroup_by_name("P 1")))
        arr, cols = np.array(mtz, copy=False), [c.label for c in mtz.columns]
        col_l, hkl = {c.lower(): i for i, c in enumerate(cols)}, np.rint(arr[:, :3]).astype(np.int32)
        pairs = {
            "F": [("FP", "SIGFP"), ("F", "SIGF"), ("FOBS", "SIGFOBS"), ("F-OBS", "F-OBS-SIGMA"),
                  ("F_MEAS_AU", "F_MEAS_SIGMA_AU"), ("FP_ED", "SIGFP_ED")],
            "J": [("I", "SIGI"), ("IMEAN", "SIGIMEAN"), ("IOBS", "SIGIOBS"), ("I-OBS", "I-OBS-SIGMA")],
        }
        observed = []
        for kind, names in pairs.items():
            for label, sigma in names:
                for c in mtz.columns:
                    if c.type == kind and c.label.upper() == label:
                        observed.extend((c, q) for q in mtz.columns if q.dataset_id == c.dataset_id
                                        and q.type == "Q" and q.label.upper() == sigma)
        if not observed or len({c.dataset_id for c, _ in observed}) != 1:
            raise ValueError(f"Expected measured F/sigma or I/sigma in one dataset, found {cols}")
        kind = observed[0][0].type
        if sum(c.type == kind for c, _ in observed) != 1:
            raise ValueError(f"Ambiguous measured observation pairs in {p}: {cols}")
        c, q = observed[0]
        print(f"Observations: {c.label}/{q.label} (dataset {c.dataset_id})")
        fp, sigfp = c.array.copy(), q.array.copy()
        if kind == "J":
            fp, sigfp = _intensity_to_amplitude(fp, sigfp)
        if free_col and free_col.lower() not in col_l:
            raise ValueError(f"Free flag column {free_col!r} is absent")
        free_labels = [free_col.lower()] if free_col else ["freer_flag", "free", "r-free-flags", "r_free_flags"]
        free_cols = [c for c in mtz.columns if c.label.lower() in free_labels]
        if len(free_cols) > 1:
            raise ValueError("Ambiguous free flags; select one labeled dataset.")
        if free_cols:
            free_in = free_cols[0].array.copy()
        if status is not None and status.size and not rb.block.find_values("_refln.pdbx_r_free_flag"):
            free_in = np.where(status == "f", free_val, int(free_val == 0)) if np.any(status == "f") else None
        p_idx, w_idx = next((col_l[k] for k in ("phiout", "phwt", "phi", "phic") if k in col_l), None), next((col_l[k] for k in ("wtout", "fom") if k in col_l), None)
        if p_idx is not None:
            phi_in = np.nan_to_num(arr[:, p_idx], nan=0.0).astype(np.float32)
            fom_in = np.nan_to_num(arr[:, w_idx], nan=0.0).astype(np.float32) if w_idx is not None else np.ones(len(fp), dtype=np.float32)
        vm = np.isfinite(fp) & (fp > 0.0) & np.isfinite(sigfp) & (sigfp > 0.0)
        if status is not None and status.size:
            vm &= np.isin(status, ["o", "f", ".", "?"])
        if free_in is not None:
            if not np.isfinite(free_in[vm]).all():
                raise ValueError("Measured reflections have missing free flags")
            free_in = np.where(vm, free_in, free_val).astype(np.int32)
        hkl, fp, sigfp, orbit_sg = hkl[vm], fp[vm], sigfp[vm], sg
        free_in, phi_in, fom_in = (free_in[vm] if free_in is not None else None), (phi_in[vm] if phi_in is not None else None), (fom_in[vm] if fom_in is not None else None)
        check = hkl.copy()
        sg.switch_to_asu(check)
        if len(np.unique(check, axis=0)) != len(check):
            raise ValueError("Duplicate symmetry-equivalent observations. Supply merged ASU data.")
        if ext != ".mtz":
            order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0]))
            hkl, fp, sigfp = hkl[order], fp[order], sigfp[order]
            free_in, phi_in, fom_in = (v[order] if v is not None else None for v in (free_in, phi_in, fom_in))
    else:
        lines = p.read_text(errors="replace").splitlines()
        if any(ln.startswith("!FORMAT=XDS_ASCII") or ln.startswith("!UNIT_CELL_CONSTANTS") for ln in lines[:40]):
            x_cell, x_sg, cmap, rows = None, 1, {"H": 0, "K": 1, "L": 2, "IOBS": 3, "SIGMA": 4}, []
            for ln in lines:
                ls = ln.strip()
                if ls.startswith("!END_OF_DATA"): break
                if not ls or ls.startswith("!"):
                    if ls.startswith("!UNIT_CELL_CONSTANTS="): x_cell = [float(x) for x in ls.split("=", 1)[1].split()[:6]]
                    elif ls.startswith("!SPACE_GROUP_NUMBER="): x_sg = int(ls.split("=", 1)[1].split()[0])
                    elif ls.startswith("!ITEM_"):
                        kv = ls[6:].split("=")
                        if len(kv) == 2 and kv[1].strip().isdigit(): cmap[kv[0].strip()] = int(kv[1].strip()) - 1
                    continue
                pt, sig_k = ls.split(), ("SIGMA(IOBS)" if "SIGMA(IOBS)" in cmap else "SIGMA")
                if len(pt) >= 5: rows.append((int(pt[cmap["H"]]), int(pt[cmap["K"]]), int(pt[cmap["L"]]), float(pt[cmap["IOBS"]]), float(pt[cmap[sig_k]])))
            cell, orbit_sg = gemmi.UnitCell(*(cell_vals or x_cell)), _resolve_sg(sg_str or x_sg)
            sg, arr_x = (gemmi.find_spacegroup_by_name("P 1") if force_p1 else orbit_sg), np.array(rows, dtype=np.float64)
            hkl, fp, sigfp = _merge_unmerged_to_asu(arr_x[:, :3].astype(np.int32), arr_x[:, 3], arr_x[:, 4], sg, is_intensity=True)
        else:
            cell = gemmi.UnitCell(*cell_vals) if cell_vals else ins_info.get("cell")
            if cell is None: raise ValueError(f"Unit cell required for SHELX .hkl '{p}': pass --ins file.ins or --cell a b c al be ga.")
            orbit_sg = _resolve_sg(sg_str) if sg_str else (ins_info.get("sg") or gemmi.find_spacegroup_by_name("P 1"))
            sg, rows = (gemmi.find_spacegroup_by_name("P 1") if force_p1 else orbit_sg), []
            for line_no, ln in enumerate(lines, 1):
                if not ln.strip():
                    continue
                try:
                    hi, ki, li = int(ln[:4]), int(ln[4:8]), int(ln[8:12])
                    if hi == ki == li == 0:
                        break
                    vf, sf = float(ln[12:20]), float(ln[20:28])
                    if any(" " in field.strip() for field in (ln[:4], ln[4:8], ln[8:12], ln[12:20], ln[20:28])):
                        raise ValueError
                except ValueError:
                    try:
                        fields = ln.split()
                        hi, ki, li = map(int, fields[:3])
                        if hi == ki == li == 0:
                            break
                        vf, sf = map(float, fields[3:5])
                    except ValueError as error:
                        raise ValueError(f"Malformed SHELX observation at {p}:{line_no}") from error
                rows.append((hi, ki, li, vf, sf))
            if not rows:
                raise ValueError(f"No SHELX observations in {p}")
            arr_s = np.array(rows, dtype=np.float64)
            hkl, fp, sigfp = _merge_unmerged_to_asu(arr_s[:, :3].astype(np.int32), arr_s[:, 3], arr_s[:, 4], sg, is_intensity=(not hklf3))
    # Hidden symmetry must not put copied or plausibly equivalent P1 rows on opposite sides of a generated split.
    split_sg = gemmi.find_lattice_symmetry(cell, "P", 0.2) if orbit_sg.number == 1 else orbit_sg
    if free_in is None:
        free_in = np.where((_orbit_hash_u32(split_sg, hkl) % max(1, int(round(1.0 / max(create_free_frac, 0.01))))) == 0, free_val, 1 if free_val == 0 else 0).astype(np.int32)
    if force_p1 and sg.hm != "P 1":
        hkl, fp, sigfp, free_in, phi_in, fom_in = _expand_asu_to_p1(hkl, fp, sigfp, free_in, phi_in, fom_in, sg)
        sg = gemmi.find_spacegroup_by_name("P 1")
    d_sp = cell.calculate_d_array(hkl).astype(np.float32)
    if dmin is not None:
        md = d_sp >= float(dmin) - 1e-6
        hkl, fp, sigfp, d_sp, free_in = hkl[md], fp[md], sigfp[md], d_sp[md], free_in[md]
        phi_in, fom_in = (phi_in[md] if phi_in is not None else None), (fom_in[md] if fom_in is not None else None)
    if len(hkl) == 0:
        raise ValueError("No usable observations at this resolution")
    d_min_eff = float(np.min(d_sp)) if len(d_sp) > 0 else float(dmin or 1.0)
    s2, ops = (1.0 / np.maximum(4.0 * (d_sp.astype(np.float64) ** 2), 1e-12)).astype(np.float32), sg.operations()
    eps = ops.epsilon_factor_array(hkl).astype(np.float32)
    is_cen = ops.centric_flag_array(hkl)
    work_mask = (free_in != int(free_val)) & np.isfinite(fp) & (fp > 0.0)
    wval_mask = work_mask & (((_orbit_hash_u32(split_sg, hkl) // 97) % 10) == 0)
    fold_slot = (_orbit_hash_u32(split_sg, hkl) // 131) % 20
    work_fold = np.where(work_mask & (fold_slot < 3), fold_slot, -1).astype(np.int8)
    comp = round(min(1.0, float(len(hkl)) / max(1.0, float(len(gemmi.make_miller_array(cell, sg, d_min_eff))))), 4)
    e_obs, e_pxrd, eigvals = _compute_normalized_es(cell, hkl, fp, s2, eps, work_mask, radiation, comp, work_mask & ~wval_mask)
    eval_m = (work_mask & (~is_cen)) if np.any(work_mask & (~is_cen)) else work_mask
    mean_e2m1 = round(float(np.mean(np.abs((e_obs[eval_m] ** 2) - 1.0))), 4) if np.any(eval_m) else 0.0
    phi_in, fom_in = (np.where(work_mask, phi_in, 0.0).astype(np.float32) if phi_in is not None else None), (np.where(work_mask, fom_in, 0.0).astype(np.float32) if fom_in is not None else None)
    return OakData(cell, sg, radiation, hkl, fp, sigfp, d_sp, s2, free_in, int(free_val), work_mask, wval_mask, work_mask & (~wval_mask), e_obs, e_pxrd, comp, round(d_min_eff, 4), mean_e2m1, phi_in, fom_in, eps, is_cen, eigvals, work_fold)

def atomic_scattering_factor(element: str, s2: np.ndarray | float, radiation: str = "electron") -> np.ndarray | float:
    sym = re.sub(r"[^A-Za-z]", "", str(element).strip()).capitalize()
    is_deut = sym == "D" or str(element).strip().upper() in ("D", "2H")
    el, arr = gemmi.Element("D" if (is_deut and radiation == "neutron") else ("H" if is_deut else sym)), np.atleast_1d(np.asarray(s2, dtype=np.float64))
    if radiation == "neutron": out = np.full(arr.shape, 6.671 if is_deut else (-3.739 if el.name == "H" else float(el.neutron92.calculate_sf(0.0))), dtype=np.float32)
    elif radiation == "xray": out = np.array([el.it92.calculate_sf(float(v)) for v in arr.ravel()], dtype=np.float32).reshape(arr.shape)
    elif radiation == "electron": out = np.array([el.c4322.calculate_sf(float(v)) for v in arr.ravel()], dtype=np.float32).reshape(arr.shape)
    else: raise ValueError(f"Unknown radiation '{radiation}'")
    return float(out.item()) if np.isscalar(s2) else out

def _coerce_structure(src: Any, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, b_add: float = 0.0) -> gemmi.Structure:
    if isinstance(src, (str, Path)): st = gemmi.read_structure(str(src)).clone()
    elif isinstance(src, gemmi.Structure): st = src.clone()
    elif isinstance(src, gemmi.Model): st = gemmi.Structure(); st.add_model(src.clone())
    else:
        st, mod, ch, res = gemmi.Structure(), gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
        res.name, res.seqid = "DUM", gemmi.SeqId(1, " ")
        arr_in = np.asarray(src) if isinstance(src, np.ndarray) else None
        for idx, it in enumerate(arr_in if (arr_in is not None and arr_in.ndim == 2 and arr_in.shape[1] == 3) else list(src), 1):
            at = gemmi.Atom(); at.name = f"A{idx}"
            if isinstance(it, np.ndarray): at.element, at.pos, at.occ, at.b_iso = gemmi.Element("C"), cell.orthogonalize(gemmi.Fractional(*it)), 1.0, 8.0
            elif isinstance(it, dict): at.element, at.pos, at.occ, at.b_iso = gemmi.Element(str(it.get("element", "C"))), (cell.orthogonalize(gemmi.Fractional(*it["frac"])) if "frac" in it else gemmi.Position(*it["xyz"])), float(it.get("occ", 1.0)), float(it.get("b_iso", 8.0))
            else: at.element, at.pos, at.occ, at.b_iso = gemmi.Element(str(it[0])), (cell.orthogonalize(gemmi.Fractional(*it[1])) if (len(it) >= 5 and it[4]) else gemmi.Position(*it[1])), (float(it[2]) if len(it) >= 3 else 1.0), (float(it[3]) if len(it) >= 4 else 8.0)
            res.add_atom(at)
        ch.add_residue(res); mod.add_chain(ch); st.add_model(mod)
    st.cell, st.spacegroup_hm = cell, sg.xhm()
    if abs(b_add) > 1e-7:
        for m in st:
            for c in m:
                for r in c:
                    for a in r: a.b_iso = max(0.5, float(a.b_iso) + float(b_add))
    return st

def calc_structure_factors(structure_or_atoms: Any, data: OakData, radiation: str | None = None, b_add: float = 0.0) -> np.ndarray:
    rad, st = (radiation or data.radiation), _coerce_structure(structure_or_atoms, data.cell, data.sg, b_add=b_add)
    dc = {"xray": gemmi.DensityCalculatorX, "electron": gemmi.DensityCalculatorE, "neutron": gemmi.DensityCalculatorN}[rad]()
    dc.d_min, dc.rate = max(0.45, float(data.d_min) * 0.92), 1.8
    dc.set_grid_cell_and_spacegroup(st)
    dc.set_refmac_compatible_blur(st[0])
    dc.put_model_density_on_grid(st[0])
    sf_grid = gemmi.transform_map_to_f_phi(dc.grid, half_l=True)
    fc = sf_grid.get_value_by_hkl(data.hkl, unblur=dc.blur)
    if not np.isfinite(fc).all():
        raise ValueError("Nonfinite calculated structure factors; check the model coordinates and displacement parameters")
    return fc

def _next_smooth_even(n: int, mult: int = 2) -> int:
    n = max(mult, ((n + mult - 1) // mult) * mult)
    while True:
        x = n
        for p in (2, 3, 5):
            while x % p == 0: x //= p
        if x == 1: return n
        n += mult

def optimal_grid_shape(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, d_min: float, grid_factor: float = 3.0) -> tuple[int, int, int]:
    gf = sg.operations().find_grid_factors()
    raw = [max(16, int(math.ceil(grid_factor * l / max(d_min, 0.35)))) for l in (cell.a, cell.b, cell.c)]
    return tuple(_next_smooth_even(r, max(2, int(m))) for r, m in zip(raw, gf))  # type: ignore[return-value]

def fft_r2c(rho: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftn(torch.fft.rfft(rho, dim=-1), dim=(-3, -2)) if rho.device.type == "mps" else torch.fft.rfftn(rho, dim=(-3, -2, -1))

def ifft_c2r(spec: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    if spec.device.type == "mps":
        # Metal irfft in PyTorch 2.3 can reflect a map along its last axis.
        half = torch.fft.ifftn(spec, s=shape[:2], dim=(-3, -2))
        mirror = half[..., 1:(shape[2]+1)//2].flip(-1).conj()
        return torch.fft.ifft(torch.cat((half, mirror), dim=-1), n=shape[2], dim=-1).real
    return torch.fft.irfftn(spec, s=shape, dim=(-3, -2, -1))

def symmetrize_asu_grid(rho: torch.Tensor, sg: gemmi.SpaceGroup) -> torch.Tensor:
    ops = list(sg.operations())
    if len(ops) <= 1: return rho
    is_3d, vol = (rho.ndim == 3), (rho.unsqueeze(0) if rho.ndim == 3 else rho)
    nx, ny, nz = vol.shape[-3], vol.shape[-2], vol.shape[-1]
    gx, gy, gz = torch.meshgrid(torch.arange(nx, device=vol.device) / nx, torch.arange(ny, device=vol.device) / ny, torch.arange(nz, device=vol.device) / nz, indexing="ij")
    acc = torch.zeros_like(vol)
    for op in ops:
        rot, trn = np.array(op.rot, dtype=np.float32) / 24.0, np.array(op.tran, dtype=np.float32) / 24.0
        ux, uy, uz = ((rot[0, 0] * gx + rot[0, 1] * gy + rot[0, 2] * gz + trn[0]) % 1.0) * nx, ((rot[1, 0] * gx + rot[1, 1] * gy + rot[1, 2] * gz + trn[1]) % 1.0) * ny, ((rot[2, 0] * gx + rot[2, 1] * gy + rot[2, 2] * gz + trn[2]) % 1.0) * nz
        if max(float((ux - ux.round()).abs().max()), float((uy - uy.round()).abs().max()), float((uz - uz.round()).abs().max())) < 1e-3:
            acc = acc + vol[:, ux.round().long() % nx, uy.round().long() % ny, uz.round().long() % nz]
        else:
            xf, yf, zf = ux.floor(), uy.floor(), uz.floor()
            dx, dy, dz, x0, y0, z0 = ux - xf, uy - yf, uz - zf, xf.long() % nx, yf.long() % ny, zf.long() % nz
            x1, y1, z1 = (x0 + 1) % nx, (y0 + 1) % ny, (z0 + 1) % nz
            c0 = (vol[:, x0, y0, z0] * (1 - dx) + vol[:, x1, y0, z0] * dx) * (1 - dy) + (vol[:, x0, y1, z0] * (1 - dx) + vol[:, x1, y1, z0] * dx) * dy
            c1 = (vol[:, x0, y0, z1] * (1 - dx) + vol[:, x1, y0, z1] * dx) * (1 - dy) + (vol[:, x0, y1, z1] * (1 - dx) + vol[:, x1, y1, z1] * dx) * dy
            acc = acc + c0 * (1 - dz) + c1 * dz
    acc = acc / float(len(ops))
    return acc[0] if is_3d else acc

def write_phased_mtz(out_path: str | Path, data: OakData, phi_deg: np.ndarray, fom: np.ndarray, fwt: np.ndarray | None = None,
                     delfwt: np.ndarray | None = None, phdelwt: np.ndarray | None = None, extra_cols: dict[str, Any] | None = None, phwt: np.ndarray | None = None) -> None:
    wm = data.work_mask
    phi_w = np.where(wm, np.mod(np.nan_to_num(phi_deg, nan=0.0), 360.0), 0.0).astype(np.float32)
    fom_w = np.where(wm, np.clip(np.nan_to_num(fom, nan=0.0), 0.0, 1.0), 0.0).astype(np.float32)
    mtz = gemmi.Mtz(with_base=False); mtz.spacegroup, mtz.cell = data.sg, data.cell; mtz.add_dataset("HKL_base")
    ds = mtz.add_dataset("OAK"); ds.project_name, ds.crystal_name, ds.cell = "OAK", data.radiation, data.cell
    ds.wavelength = 0.0251 if data.radiation == "electron" else (1.5418 if data.radiation == "neutron" else 1.0)
    col_defs: list[tuple[str, str, int, np.ndarray]] = [
        ("H", "H", 0, data.hkl[:, 0].astype(np.float32)), ("K", "H", 0, data.hkl[:, 1].astype(np.float32)), ("L", "H", 0, data.hkl[:, 2].astype(np.float32)),
        ("FP", "F", 1, data.fp.astype(np.float32)), ("SIGFP", "Q", 1, data.sigfp.astype(np.float32)), ("FreeR_flag", "I", 0, data.free_flag.astype(np.float32)),
        ("PHIOUT", "P", 1, phi_w), ("WTOUT", "W", 1, fom_w),
    ]
    if fwt is not None: col_defs.extend([("FWT", "F", 1, np.where(wm, np.nan_to_num(fwt, nan=0.0), 0.0).astype(np.float32)), ("PHWT", "P", 1, phi_w if phwt is None else np.where(wm, phwt % 360, 0.0))])
    if delfwt is not None:
        ph_d = np.where(wm, np.mod(np.nan_to_num(phdelwt if phdelwt is not None else phi_w, nan=0.0), 360.0), 0.0).astype(np.float32)
        col_defs.extend([("DELFWT", "F", 1, np.where(wm, np.nan_to_num(delfwt, nan=0.0), 0.0).astype(np.float32)), ("PHDELWT", "P", 1, ph_d)])
    if extra_cols:
        for lbl, spec in extra_cols.items():
            ctype, vals = spec if isinstance(spec, tuple) else ("R", spec)
            arr_v = np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0)
            if ctype in ("P", "W", "A") or lbl.upper() in ("FWT", "PHWT", "DELFWT", "PHDELWT", "E_OBS"): arr_v = np.where(wm, arr_v, 0.0).astype(np.float32)
            col_defs.append((lbl, ctype, 1, arr_v))
    for lbl, ctype, dsid, _ in col_defs: mtz.add_column(lbl, ctype, dataset_id=dsid)
    mtz.set_data(np.column_stack([c[3] for c in col_defs]).astype(np.float32))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True); mtz.write_to_file(str(out_path))

def write_ccp4_map(out_path: str | Path, rho: np.ndarray, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup) -> None:
    arr = np.asarray(rho, dtype=np.float32); arr = (arr - float(np.mean(arr))) / (float(np.std(arr)) + 1e-8)
    grid = gemmi.FloatGrid(arr.shape[0], arr.shape[1], arr.shape[2]); grid.set_unit_cell(cell); grid.spacegroup = sg
    np.copyto(np.array(grid, copy=False), arr)
    cmap = gemmi.Ccp4Map(); cmap.grid = grid; cmap.update_ccp4_header(2, True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True); cmap.write_ccp4_map(str(out_path))
