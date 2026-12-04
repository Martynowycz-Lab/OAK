"""oak.seed — Standalone Multi-Radiation (-x/-d/-e) Disulfide, Heavy-Atom, & 6D Fragment Seeder."""

from __future__ import annotations

import argparse, json, math, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gemmi, numpy as np, torch

from oak.core import OakData, add_common_io_args, atomic_scattering_factor, get_radiation, ifft_c2r, load_reflections, optimal_grid_shape, select_devices
from oak.dm import OakDMEngine


def _nerf(a: np.ndarray, b: np.ndarray, c: np.ndarray, bl: float, ang: float, tor: float) -> np.ndarray:
    u = (c - b) / max(float(np.linalg.norm(c - b)), 1e-12)
    nu = np.cross(b - a, u); nu /= max(float(np.linalg.norm(nu)), 1e-12)
    th, ph = math.radians(180.0 - ang), math.radians(tor)
    return c + bl * (u * math.cos(th) + np.cross(nu, u) * math.sin(th) * math.cos(ph) + nu * math.sin(th) * math.sin(ph))


def build_math_fragment(mode: str, length: int, n_strands: int = 2, crick_r0: float = 0.0, parallel: bool = False, radiation: str = "electron"):
    """Generate 100% pure-math IUPAC NeRF L-Ala right-handed alpha-helix or beta-sheet (0 external PDBs)."""
    if mode == "strand" and not 1 <= n_strands <= 62:
        raise ValueError("Use between 1 and 62 strands")
    blocks, elems, meta, (phi, psi) = [], [], [], ((-119.0, 113.0) if mode == "strand" else (-57.8, -47.0))
    for si in range(n_strands if mode == "strand" else 1):
        pc, pn, pca, pts, ch = np.array([-1.2, 0.7, -0.8]), np.array([0.0, 0.0, 0.0]), np.array([1.458, 0.0, 0.0]), [], "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"[si]
        for r_i in range(1, length + 1):
            ci = _nerf(pc, pn, pca, 1.525, 111.2, phi if r_i > 1 else -60.0)
            pts.extend([pn, pca, ci, _nerf(pn, pca, ci, 1.231, 120.8, psi + 180.0)])
            for nm, el in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")): elems.append(el); meta.append((ch, "ALA", r_i, nm))
            pts.append(_nerf(pn, ci, pca, 1.521, 110.5, 122.6))
            elems.append("C"); meta.append((ch, "ALA", r_i, "CB"))
            if radiation == "neutron":
                pts.append(_nerf(pn, ci, pca, 1.090, 109.5, -119.5))
                elems.append("H"); meta.append((ch, "ALA", r_i, "HA"))
            if r_i < length: nn = _nerf(pn, pca, ci, 1.329, 116.2, psi); pc, pn, pca = ci, nn, _nerf(pca, ci, nn, 1.458, 121.7, 180.0)
        arr = np.asarray(pts, dtype=np.float64) - np.mean(pts, axis=0)
        _, _, vt = np.linalg.svd(arr, full_matrices=False)
        if np.dot(arr[-1] - arr[0], vt[0]) < 0: vt[0] = -vt[0]
        if np.linalg.det(vt) < 0: vt[2] = -vt[2]
        arr = arr @ np.vstack([vt[1], vt[2], vt[0]]).T
        if mode == "helix" and crick_r0 > 1.0: th = arr[:, 2] / crick_r0; arr = np.column_stack([crick_r0 - (crick_r0 - arr[:, 0]) * np.cos(th), arr[:, 1], (crick_r0 - arr[:, 0]) * np.sin(th)])
        if mode == "strand":
            arr[:, 0] += si * 4.85
            if (not parallel) and (si % 2 == 1): arr[:, 0], arr[:, 2] = 2.0 * si * 4.85 - arr[:, 0], -arr[:, 2]
        blocks.append(arr)
    xyz = np.vstack(blocks).astype(np.float32); return xyz - xyz.mean(axis=0, keepdims=True), elems, meta


def load_pdb_fragment(pdb_path: str | Path, radiation: str):
    st, pts, elems, meta = gemmi.read_structure(str(pdb_path)), [], [], []
    for ch in st[0]:
        for res in ch:
            if res.name in ("HOH", "WAT", "DOD"): continue
            for at in res:
                if at.element.name in ("H", "D") and radiation != "neutron": continue
                pts.append([at.pos.x, at.pos.y, at.pos.z]); elems.append("D" if (at.name.startswith("D") and at.element.name == "H") else at.element.name); meta.append((ch.name or "A", res.name, int(res.seqid.num), at.name))
    xyz = np.asarray(pts, dtype=np.float32); return xyz - xyz.mean(axis=0, keepdims=True), elems, meta

def _sg_matrices(sg: gemmi.SpaceGroup) -> tuple[np.ndarray, np.ndarray]:
    ops = list(sg.operations())
    return np.array([np.array(o.rot, np.float32) / o.DEN for o in ops]), np.array([np.array(o.tran, np.float32) / o.DEN for o in ops])

def _super_fib_so3(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    r, R, a, b = np.sqrt(idx / n), np.sqrt(1.0 - idx / n), 2.0 * math.pi * idx / math.sqrt(2.0), 2.0 * math.pi * idx / 1.5337511687552043
    x, y, z, w = r * np.sin(a), r * np.cos(a), R * np.sin(b), R * np.cos(b)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1), np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2).astype(np.float32)

def _trilinear_periodic(vol: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    nx, ny, nz = vol.shape; fx, fy, fz = np.mod(u, 1.0) * nx, np.mod(v, 1.0) * ny, np.mod(w, 1.0) * nz
    x0, y0, z0 = np.floor(fx).astype(np.int64) % nx, np.floor(fy).astype(np.int64) % ny, np.floor(fz).astype(np.int64) % nz
    x1, y1, z1, tx, ty, tz = (x0 + 1) % nx, (y0 + 1) % ny, (z0 + 1) % nz, (fx - np.floor(fx)).astype(np.float32), (fy - np.floor(fy)).astype(np.float32), (fz - np.floor(fz)).astype(np.float32)
    c00, c01 = vol[x0, y0, z0] * (1 - tx) + vol[x1, y0, z0] * tx, vol[x0, y0, z1] * (1 - tx) + vol[x1, y0, z1] * tx
    c10, c11 = vol[x0, y1, z0] * (1 - tx) + vol[x1, y1, z0] * tx, vol[x0, y1, z1] * (1 - tx) + vol[x1, y1, z1] * tx
    return ((c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz).astype(np.float32)

def _work_patterson_band(data: OakData, d_high: float, d_low: float = 5.0) -> np.ndarray:
    nx, ny, nz = optimal_grid_shape(data.cell, data.sg, max(0.80, float(data.d_min)), grid_factor=2.8)
    m_hi = data.train_mask & (data.d_spacings >= max(float(d_high), float(data.d_min)) - 1e-6)
    idx = np.flatnonzero((m_hi & (data.d_spacings <= d_low)) if int(np.sum(m_hi & (data.d_spacings <= d_low))) >= 120 else m_hi)
    eb = data.e_pxrd[idx].astype(np.float64); eb /= math.sqrt(max(float(np.mean(eb * eb)), 1e-12))
    snr2 = (data.fp[idx] / np.maximum(data.sigfp[idx], 1e-4)) ** 2
    vals, grid = (((eb * eb) - 1.0) * (snr2 / (snr2 + 3.0))).astype(np.float32), np.zeros((nx, ny, nz), dtype=np.float32)
    for R in _sg_matrices(data.sg)[0]:
        hr = np.rint(data.hkl[idx] @ R).astype(np.int64)
        grid[hr[:, 0] % nx, hr[:, 1] % ny, hr[:, 2] % nz] = vals; grid[(-hr[:, 0]) % nx, (-hr[:, 1]) % ny, (-hr[:, 2]) % nz] = vals
    pat = np.fft.ifftn(grid).real.astype(np.float32) * float(nx * ny * nz)
    return (pat - float(np.mean(pat))) / (float(np.std(pat)) + 1e-8)

def _cheshire_axes(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sg.xhm() == "P 1 21 1": return np.linspace(0.0, 0.25, 34, endpoint=True, dtype=np.float32), np.array([0.25], dtype=np.float32), np.linspace(0.0, 0.50, 36, endpoint=False, dtype=np.float32)
    brick = gemmi.find_asu_brick(sg)
    delta = np.rint(_sg_matrices(sg)[0] - np.eye(3)).astype(int)
    axes = []
    for j, length in enumerate((cell.a, cell.b, cell.c)):
        column = delta[:, :, j]
        if not column.any():
            axes.append(np.array([0.25], dtype=np.float32))
            continue
        extent = brick.size[j] / gemmi.Op.DEN
        period = .5 if np.all(column % 2 == 0) else 1.
        span = min(extent, period)
        count = max(8, min(40, round(length * span / .56)))
        axes.append(np.linspace(0, span, count, endpoint=bool(brick.incl[j] and extent < period), dtype=np.float32))
    return tuple(axes)


@torch.no_grad()
def _batched_b5_screen(data: OakData, frac_coords: np.ndarray, elems: list[str], devs: list[torch.device], n_cycles: int = 20, batch_sz: int = 64, holdout_wval: bool = True, grid_factor: float = 2.4) -> tuple[np.ndarray, np.ndarray]:
    """Multi-GPU/MPS SOI-B5 v3 / Bipolar-B5 screener powered by OakDMEngine with slice-assigned FFTs."""
    if len(frac_coords) == 0: return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    shape = optimal_grid_shape(data.cell, data.sg, float(data.d_min), grid_factor=grid_factor)
    nx, ny, nz = shape; nz_h = nz // 2 + 1; R_ops, T_ops = _sg_matrices(data.sg); G = len(R_ops)
    uniq_el = sorted(set(elems)); el_i = [uniq_el.index(e) for e in elems]
    fe_np = np.stack([np.asarray(atomic_scattering_factor(e, data.s2, data.radiation), dtype=np.float32) * np.exp(-6.0 * data.s2) for e in uniq_el], 0)[el_i]
    hr_np, ph_np, apply_supp = np.einsum("ni,gij->gnj", data.hkl, R_ops).round().astype(np.float32), np.exp(2j * np.pi * np.einsum("ni,gi->gn", data.hkl, T_ops)).astype(np.complex64), (len(elems) <= 3)

    def _worker(dev: torch.device, sub_frac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eng = OakDMEngine(data, shape, dev, 0.37 if n_cycles >= 30 else 0.0, False, False, operator="neighborhood")
        fa_t, hr_t, ph_t = torch.from_numpy(fe_np).to(dev), torch.from_numpy(hr_np).to(dev), torch.from_numpy(ph_np).to(dev)
        out_sc, out_wv = np.empty(len(sub_frac), dtype=np.float32), np.empty(len(sub_frac), dtype=np.float32)
        for b0 in range(0, len(sub_frac), batch_sz):
            xf = torch.from_numpy(sub_frac[b0 : b0 + batch_sz].astype(np.float32)).to(dev); B = len(xf)
            fc = sum(torch.sum(fa_t[None] * torch.polar(torch.ones((B, len(elems), len(data.hkl)), device=dev), (2 * math.pi) * torch.einsum("bak,nk->ban", xf, hr_t[g])), 1) * ph_t[g][None] for g in range(G))
            rb = eng.run_batch(*eng.norm_ec(fc), n_cycles, holdout_wval=holdout_wval, apply_supp=apply_supp, is_random=False, keep_state=False)
            cm, wv = rb["best_cc_med"].cpu().numpy(), rb["best_wval"].cpu().numpy()
            out_sc[b0 : b0 + B], out_wv[b0 : b0 + B] = cm, wv
            if dev.type == "mps": torch.mps.empty_cache()
        return out_sc, out_wv

    if len(devs) == 1 or len(frac_coords) < 32: return _worker(devs[0], frac_coords)
    chunks = [c for c in np.array_split(frac_coords, len(devs)) if len(c) > 0]
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex: res = list(ex.map(lambda p: _worker(p[0], p[1]), zip(devs, chunks)))
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def _pose_rmsd(pa: np.ndarray, pb: np.ndarray, R_ops: np.ndarray, T_ops: np.ndarray, orth: np.ndarray) -> float:
    return min(float(np.sqrt(np.mean(np.sum((((pa - perm + 0.5) % 1.0 - 0.5) @ orth.T) ** 2, -1)))) for g in range(len(R_ops)) for perm in (((pb @ R_ops[g].T + T_ops[g][None]), (pb @ R_ops[g].T + T_ops[g][None])[::-1]) if len(pa) == 2 else ((pb @ R_ops[g].T + T_ops[g][None]),)))


def run_disulfide_or_atom_search(data: OakData, args: argparse.Namespace, devs: list[torch.device]):
    pat12 = _work_patterson_band(data, max(1.20, float(data.d_min)), d_low=5.0)
    xs, ys, zs = _cheshire_axes(data.cell, data.sg); R_ops, T_ops = _sg_matrices(data.sg)
    non_id = [g for g in range(len(R_ops)) if np.max(np.abs(R_ops[g] - np.eye(3))) + np.max(np.abs(T_ops[g])) > 1e-4]
    if args.mode == "ss":
        idx = np.arange(56, dtype=np.float64); uz = np.clip((idx + 0.5) / 56.0, 0.0, 1.0); rxy, th = np.sqrt(np.maximum(1.0 - uz * uz, 0.0)), math.pi * (3.0 - math.sqrt(5.0)) * idx
        df = (np.column_stack([rxy * np.cos(th), rxy * np.sin(th), uz]) * (0.5 * float(args.bond_len)) @ np.array(data.cell.frac.mat.tolist()).T).astype(np.float32)
        gx, gy, gz, gd = np.meshgrid(np.arange(len(xs)), np.arange(len(ys)), np.arange(len(zs)), np.arange(56), indexing="ij")
        mx, my, mz, dv = xs[gx.ravel()], ys[gy.ravel()], zs[gz.ravel()], df[gd.ravel()]
        s1, s2 = np.column_stack([mx - dv[:, 0], my - dv[:, 1], mz - dv[:, 2]]), np.column_stack([mx + dv[:, 0], my + dv[:, 1], mz + dv[:, 2]])
        poses = np.stack([s1, s2], axis=1).astype(np.float32)
        vb = _trilinear_periodic(pat12, 2 * dv[:, 0], 2 * dv[:, 1], 2 * dv[:, 2])
        if not non_id: pat_sc = (vb - float(np.mean(vb))) / (float(np.std(vb)) + 1e-8)
        else:
            acc, vmin = np.zeros_like(vb), np.full_like(vb, 1e9)
            for g in non_id:
                m1, m2 = s1 @ R_ops[g].T + T_ops[g][None], s2 @ R_ops[g].T + T_ops[g][None]
                vh1, vh2, vc = _trilinear_periodic(pat12, s1[:, 0] - m1[:, 0], s1[:, 1] - m1[:, 1], s1[:, 2] - m1[:, 2]), _trilinear_periodic(pat12, s2[:, 0] - m2[:, 0], s2[:, 1] - m2[:, 1], s2[:, 2] - m2[:, 2]), _trilinear_periodic(pat12, s1[:, 0] - m2[:, 0], s1[:, 1] - m2[:, 1], s1[:, 2] - m2[:, 2])
                vmin = np.minimum(vmin, np.minimum(np.minimum(vh1, vh2), vc)); acc += vh1 + vh2 + 0.5 * vc
            raw = 0.50 * vmin + acc / len(non_id) + 1.0 * vb; pat_sc = (raw - float(np.mean(raw))) / (float(np.std(raw)) + 1e-8)
        elems, meta = ["S", "S"], [("A", "CYS", 1, "SG"), ("A", "CYS", 2, "SG")]
    else:
        el = args.element.strip().capitalize(); gx, gy, gz = np.meshgrid(np.arange(len(xs)), np.arange(len(ys)), np.arange(len(zs)), indexing="ij")
        s1 = np.column_stack([xs[gx.ravel()], ys[gy.ravel()], zs[gz.ravel()]]).astype(np.float32); poses = s1[:, None, :]
        pat_sc = sum((_trilinear_periodic(pat12, s1[:, 0] - (s1 @ R_ops[g].T + T_ops[g][None])[:, 0], s1[:, 1] - (s1 @ R_ops[g].T + T_ops[g][None])[:, 1], s1[:, 2] - (s1 @ R_ops[g].T + T_ops[g][None])[:, 2]) for g in non_id), np.zeros(len(s1), dtype=np.float32))
        elems, meta = [el], [("A", el.upper()[:3], 1, el.upper())]
    pat_order = np.argsort(-pat_sc, kind="mergesort")
    if getattr(args, "deep", False):
        from oak.capture import screen_pairs
        order = pat_order if args.exhaustive else pat_order[:args.top_patterson]
        args.n_ddm = len(order)
        print(f"[oak-seed] {len(order):,} S–S poses, {args.dm_cycles} full cycles per pose", flush=True)
        bank, scores, wvals, args.phase_bank = screen_pairs(data, poses[order], devs, args.dm_cycles, args.n_out)
        return bank, elems, meta, scores, wvals
    blocks = [pat_order[:args.top_patterson]]
    if args.exhaustive and len(pat_order) > args.top_patterson:
        blocks.append(pat_order[args.top_patterson:])
    args.n_ddm = sum(map(len, blocks))
    print(f"[oak-seed] {len(poses):,} grid poses, {args.n_ddm:,} entering GPU DDM")
    banks = [_rank_sites(data, args, devs, poses[ids], elems, meta, R_ops, T_ops) for ids in blocks]
    if len(banks) == 1:
        return banks[0]
    # Screen finalists from both the Patterson shortlist and the wider grid at full resolution.
    coords = np.concatenate([bank[0] for bank in banks])
    elems, meta = banks[0][1:3]
    cm, selection = _batched_b5_screen(data, coords, elems, devs, n_cycles=180, batch_sz=16, grid_factor=3.1)
    order = np.argsort(-selection)[:args.n_out]
    return coords[order], elems, meta, cm[order], selection[order]


def _rank_sites(data, args, devs, cand, elems, meta, R_ops, T_ops):
    cyc = int(args.dm_cycles); sc0, _ = _batched_b5_screen(data, cand, elems, devs, n_cycles=max(12, cyc // 3), batch_sz=64, holdout_wval=True)
    n_deep = max(256, args.top_patterson // 6)
    survivors = np.argsort(-sc0)[:n_deep]
    cand = cand[survivors]
    sc_b5, wv_b5 = _batched_b5_screen(data, cand, elems, devs, n_cycles=cyc, batch_sz=64, holdout_wval=True)
    orth = np.array(data.cell.orth.mat.tolist(), dtype=np.float32)
    if args.mode == "atom" and int(args.n_sites) > 1 and len(cand) > 1:
        top_s1 = cand[np.argsort(-sc_b5)[: min(20, len(cand))]]
        for sk in range(2, int(args.n_sites) + 1):
            plist = [np.vstack([b, a[None]]) for b in top_s1[:6] for a in top_s1[:, 0, :] if all(np.linalg.norm((((a - (pv @ R_ops[g].T + T_ops[g])) + 0.5) % 1.0 - 0.5) @ orth.T) >= 3.0 for pv in b for g in range(len(R_ops)))]
            if not plist: break
            cand, elems, meta = np.stack(plist[:96], 0), [args.element.strip().capitalize()] * sk, [("A", args.element.strip().upper()[:3], j + 1, args.element.strip().upper()) for j in range(sk)]
            sc_b5, wv_b5 = _batched_b5_screen(data, cand, elems, devs, n_cycles=cyc, batch_sz=48, holdout_wval=True); top_s1 = cand[np.argsort(-sc_b5)[: min(20, len(cand))]]
    uniq_i: list[int] = []
    for ic in np.argsort(-sc_b5):
        if all(_pose_rmsd(cand[ic], cand[k], R_ops, T_ops, orth) >= (0.55 if args.mode == "ss" else 1.25) for k in uniq_i): uniq_i.append(int(ic))
        if len(uniq_i) >= max(int(args.n_out), 24): break
    uniq_i = uniq_i or [int(np.argmax(sc_b5))]
    if args.mode == "ss":
        sh9 = [(sx * 0.078 / data.cell.a, sz * 0.042 / data.cell.c) for sx in (-1.0, 0.0, 1.0) for sz in (-1.0, 0.0, 1.0)]
        mg = np.stack([cand[k] + np.array([dx, 0.0, dz], dtype=np.float32)[None, :] for k in uniq_i for dx, dz in sh9], 0)
        sc_m, wv_m = _batched_b5_screen(data, mg, elems, devs, n_cycles=cyc + 32, batch_sz=16, holdout_wval=True, grid_factor=3.1)
        ord_f = np.argsort(-(0.55 * sc_m + 0.45 * wv_m))[: int(args.n_out)]
        cand, sc_b5, wv_b5 = mg[ord_f], sc_m[ord_f], wv_m[ord_f]
    else:
        sel = uniq_i[: int(args.n_out)]; cand, sc_b5, wv_b5 = cand[sel], sc_b5[sel], wv_b5[sel]
    return cand, elems, meta, sc_b5, wv_b5


def _fragment_llg(e_obs, model_power, centric, variance):
    """Log Rice / folded-normal density, dropping pose-independent terms."""
    z = e_obs * model_power.clamp_min(1e-12).sqrt() / variance
    a = 2 * z
    log_i0 = torch.special.i0(a.clamp_max(40)).log()
    log_i0 = torch.where(a > 40, a - 0.5 * torch.log((2 * math.pi * a).clamp_min(1)), log_i0)
    log_cosh = z + torch.nn.functional.softplus(-2*z) - math.log(2)
    return torch.where(centric, log_cosh - 0.5*model_power/variance, log_i0 - model_power/variance)


def run_6d_fragment_search(data: OakData, args: argparse.Namespace, devs: list[torch.device]):
    dev, n_copies = devs[0], max(1, int(args.copies))
    l1 = int(args.length) if args.length else (6 if args.mode == "strand" else (12 if n_copies >= 2 else 14))
    lens = [int(x) for x in args.lengths.split(",")] if args.lengths else [l1] + [max(7 if args.mode == "helix" else 5, round(l1*0.6))]*(n_copies-1)
    if len(lens) != n_copies or min(lens) < 1:
        raise ValueError("Supply one positive fragment length per copy")
    R_ops, T_ops = _sg_matrices(data.sg)
    G, fmat, omat, d_min = len(R_ops), np.array(data.cell.frac.mat.tolist(), dtype=np.float32), np.array(data.cell.orth.mat.tolist(), dtype=np.float32), float(data.d_min)
    band = data.train_mask & (data.d_spacings >= max(1.20, d_min)) & (data.d_spacings <= 10.0)
    idx_b = np.flatnonzero(band if int(np.sum(band)) >= 80 else data.train_mask)
    hb, s2b, eps_b = data.hkl[idx_b], data.s2[idx_b], data.eps[idx_b]
    mult_b, eb2 = (float(G) / eps_b).astype(np.float32), (data.e_pxrd[idx_b] ** 2).astype(np.float32)
    edg = np.quantile(s2b, np.linspace(0.0, 1.0, 9)); edg[0] -= 1e-9; edg[-1] += 1e-9; shb = np.clip(np.searchsorted(edg, s2b) - 1, 0, 7)
    weight = mult_b / (1.0 + (2 * data.sigfp[idx_b] / data.fp[idx_b]) ** 2)
    yb = np.zeros_like(eb2)
    for shell in np.unique(shb):
        use = shb == shell
        yb[use] = weight[use] * (eb2[use] - np.average(eb2[use], weights=weight[use]))
    hr_b, hm = np.einsum("ni,gij->gnj", hb, R_ops).round().astype(np.int32), np.abs(hb).max(0) * 2 + 2
    nx, ny, nz = max(24, 2 * ((int(hm[0]) + 1) // 2)), max(24, 2 * ((int(hm[1]) + 1) // 2)), max(24, 2 * ((int(hm[2]) + 1) // 2)); n_vox = nx * ny * nz
    pair_q = [(g1, g2, torch.from_numpy((((hr_b[g1, :, 0] - hr_b[g2, :, 0]) % nx) * ny + ((hr_b[g1, :, 1] - hr_b[g2, :, 1]) % ny)) * nz + ((hr_b[g1, :, 2] - hr_b[g2, :, 2]) % nz)).to(torch.long).to(dev)) for g1 in range(G) for g2 in range(g1 + 1, G)]
    fix_q = [(g1, torch.from_numpy(((hr_b[g1, :, 0] % nx) * ny + (hr_b[g1, :, 1] % ny)) * nz + (hr_b[g1, :, 2] % nz)).to(torch.long).to(dev)) for g1 in range(G)]
    rots_all, yb_t, fmat_t = torch.from_numpy(_super_fib_so3(int(args.n_rot))).to(dev), torch.from_numpy(yb).to(dev), torch.from_numpy(fmat).to(dev)
    hr_b_t, ph_b_t = torch.from_numpy(hr_b.astype(np.float32)).to(dev), torch.from_numpy(np.exp(2j * np.pi * np.einsum("ni,gi->gn", hb, T_ops)).astype(np.complex64)).to(dev)
    idx_tr = np.flatnonzero(data.train_mask & (data.d_spacings <= 12.0))
    idx_tr, idx_wa = (idx_tr if len(idx_tr) >= 60 else idx_b), np.flatnonzero(data.train_mask)
    hr_all, phs_all = np.einsum("ni,gij->gnj", data.hkl, R_ops).round().astype(np.float32), np.exp(2j * np.pi * np.einsum("ni,gi->gn", data.hkl, T_ops)).astype(np.complex64)
    roots = [(np.zeros((0, 3), dtype=np.float32), [], [], None, None, 0.0, 0.0, 0.0)]

    for c_idx in range(n_copies):
        xyz, el_c, meta_c = load_pdb_fragment(args.frag, data.radiation) if args.mode == "pdb" else build_math_fragment(args.mode, lens[c_idx], int(args.n_strands), float(args.crick), bool(args.parallel), data.radiation)
        if n_copies > 1:
            chains = list(dict.fromkeys(row[0] for row in meta_c))
            names = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            if len(chains)*n_copies > len(names):
                raise ValueError("Fragment copies exceed the available PDB chain IDs")
            meta_c = [(names[c_idx*len(chains) + chains.index(ch)], rn, num, at) for ch, rn, num, at in meta_c]
        xyz_ca = xyz[np.array([i for i, m in enumerate(meta_c) if m[3] == "CA"] or list(range(0, len(el_c), max(1, len(el_c) // 8))), dtype=np.int64)]
        uniq_el = sorted(set(el_c)); el_i = np.array([uniq_el.index(e) for e in el_c], dtype=np.int64)
        def _nf(s2_s: np.ndarray, bd: float) -> torch.Tensor:
            fe = np.stack([np.asarray(atomic_scattering_factor(e, s2_s, data.radiation), dtype=np.float32) * np.exp(-bd * s2_s) for e in uniq_el], 0)[el_i]
            # A common per-carbon scale preserves the relative scattering of successive fragments.
            carbon = atomic_scattering_factor("C", s2_s, data.radiation)
            return torch.from_numpy((fe / np.maximum(carbon, 1e-4)).astype(np.float32)).to(dev)
        fa_b_t, xyz_t = _nf(s2b, 3.5), torch.from_numpy(xyz).to(dev)
        # One carbon-equivalent scatterer per ~20 A³ of crystal is a coarse Wilson scale.
        # The score models the unknown remainder of the crystal as a Gaussian structure factor.
        total_power = max(data.cell.volume / 20.0, 2 * G * len(el_c))
        model_scale = torch.from_numpy((1 / (total_power * eps_b)).astype(np.float32)).to(dev)
        variance = 1.0 - (G * fa_b_t.square().sum(0) / total_power).clamp(max=0.8)
        eo_band = torch.from_numpy(np.sqrt(eb2)).to(dev)
        centric = torch.from_numpy(data.is_centric[idx_b]).to(dev)
        reliability = torch.from_numpy(weight).to(dev)
        with torch.no_grad():
            top_r = rots_all
            if not args.exhaustive:
                rf_sc = torch.empty(len(rots_all), device=dev)
                for r0 in range(0, len(rots_all), 32):
                    rc = rots_all[r0 : r0 + 32]; xf = torch.einsum("ai,bji,kj->bak", xyz_t, rc, fmat_t)
                    i0 = sum((torch.sum(fa_b_t[None] * torch.polar(torch.ones((len(rc), len(el_c), len(idx_b)), device=dev), (2 * math.pi) * torch.einsum("bak,nk->ban", xf, hr_b_t[g])), 1).abs() ** 2) for g in range(G))
                    ic = i0 - i0.mean(1, keepdim=True); rf_sc[r0 : r0 + len(rc)] = (ic * yb_t[None]).sum(1) / torch.sqrt((ic * ic).sum(1) + 1e-12)
                top_r = rots_all[torch.argsort(rf_sc, descending=True)[:args.top_rot]]
            print(f"[oak-seed] FFT translations for {len(top_r)}/{len(rots_all)} rotations on {nx} x {ny} x {nz}")
        next_pool = []
        for r_frac, r_el, r_meta, f_fix, ca_fix, _, _, _ in roots[: (8 if c_idx > 0 else 1)]:
            ff_b_t = torch.from_numpy(f_fix[idx_b]).to(dev) if f_fix is not None else None
            raw_c = []
            with torch.no_grad():
                for c0 in range(0, len(top_r), 32):
                    rs = top_r[c0 : c0 + 32]; B = len(rs); xf = torch.einsum("ai,bji,kj->bak", xyz_t, rs, fmat_t)
                    Fg = [torch.sum(fa_b_t[None] * torch.polar(torch.ones((B, len(el_c), len(idx_b)), device=dev), (2 * math.pi) * torch.einsum("bak,nk->ban", xf, hr_b_t[g])), 1) * ph_b_t[g][None] for g in range(G)]
                    i0 = sum(fg.abs().square() for fg in Fg)
                    if ff_b_t is not None:
                        i0 += ff_b_t.abs().square()
                    grid = torch.zeros((B, n_vox), dtype=torch.complex64, device=dev)
                    if G == 2 and f_fix is None:
                        # For two symmetry copies, |Fc(t)|² = i0 + 2|cross| cos(q.t + phase).
                        # Sample this 1-D likelihood and scatter its harmonics into a translation FFT.
                        cross = Fg[0] * Fg[1].conj()
                        angle = torch.arange(8, device=dev) * (math.pi/4)
                        powers = (i0[..., None] + 2*cross.abs()[..., None]*angle.cos()) * model_scale[:, None]
                        ll = _fragment_llg(eo_band[:, None], powers, centric[:, None], variance[:, None])
                        harmonics = torch.fft.rfft(ll * reliability[:, None], dim=-1) / 8
                        phase = cross / cross.abs().clamp_min(1e-8)
                        grid.zero_()
                        for n in (1, 2, 3):
                            qn = (hr_b[0] - hr_b[1]) * n
                            flat = ((qn[:,0] % nx)*ny + qn[:,1] % ny)*nz + qn[:,2] % nz
                            grid.index_add_(1, torch.as_tensor(flat, device=dev, dtype=torch.long), 2*harmonics[..., n]*phase**n)
                        tn = harmonics[..., 0].real.sum(1)[:, None] + n_vox * torch.fft.ifftn(
                            grid.view(B, nx, ny, nz), dim=(-3,-2,-1)).real.reshape(B,-1)
                    else:
                        # First-order likelihood around the incoherent intensity, including placed copies.
                        var = 1 - ((1-variance)*(1+len(r_el)/len(el_c))).clamp(max=0.8)
                        power = i0 * model_scale
                        ll0 = _fragment_llg(eo_band, power, centric, var)
                        slope = (_fragment_llg(eo_band, power + 0.001, centric, var) - ll0) / 0.001
                        weight_h = slope * model_scale * reliability
                        for g1, g2, lt in pair_q:
                            grid.index_add_(1, lt, 2*Fg[g1]*Fg[g2].conj()*weight_h)
                        if ff_b_t is not None:
                            for g, lt in fix_q:
                                grid.index_add_(1, lt, 2*Fg[g]*ff_b_t.conj()*weight_h)
                        tn = (ll0 * reliability).sum(1)[:, None] + n_vox * torch.fft.ifftn(
                            grid.view(B, nx, ny, nz), dim=(-3,-2,-1)).real.reshape(B, -1)
                    surface = tn.reshape(B, nx, ny, nz)
                    if f_fix is None and data.sg.xhm() == "P 1 21 1":
                        # y is a free origin; translations by a/2 and c/2 are equivalent.
                        surface = surface[:, :nx//2, :1, :nz//2]
                    if G == 1 and f_fix is None:
                        surface = surface[:, :1, :1, :1]
                    tv, ti = torch.topk(surface.reshape(B, -1), k=min(3, surface[0].numel()))
                    iy, iz = surface.shape[-2:]
                    tv_n, ti_n, r_n = tv.cpu().numpy(), ti.cpu().numpy(), rs.cpu().numpy()
                    for bi in range(B):
                        raw_c.extend((float(tv_n[bi, ki]), r_n[bi], np.array([(int(ti_n[bi, ki]) // (iy * iz)) / nx, ((int(ti_n[bi, ki]) // iz) % iy) / ny, (int(ti_n[bi, ki]) % iz) / nz], dtype=np.float32)) for ki in range(ti.shape[1]))
            acc = []
            raw_c.sort(key=lambda x: -x[0])
            for sv, rm, tf in raw_c:
                caf = (xyz_ca @ rm.T) @ fmat.T + tf[None]
                if any(float(np.min(np.sum((((caf[:, None] - (caf @ R_ops[g].T + T_ops[g][None])[None] + 0.5) % 1.0 - 0.5) @ omat.T) ** 2, -1))) < 10.24 for g in range(1, G)): continue
                if ca_fix is not None and any(float(np.min(np.sum((((caf[:, None] - (ca_fix @ R_ops[g].T + T_ops[g][None])[None] + 0.5) % 1.0 - 0.5) @ omat.T) ** 2, -1))) < 10.24 for g in range(G)): continue
                if any(_pose_rmsd(caf, kept[3], R_ops, T_ops, omat) < 1.0 for kept in acc): continue
                acc.append((sv, rm, tf, caf))
                if len(acc) >= (128 if args.exhaustive else 48): break
            if not acc: continue
            args.n_ddm += len(acc)
            for offset in range(0, len(acc), 24):
                batch = acc[offset:offset + 24]
                B, r0_t, t0_t = len(batch), torch.from_numpy(np.stack([a[1] for a in batch])).to(dev), torch.from_numpy(np.stack([a[2] for a in batch])).to(dev)
                hr_tr, ph_tr, fa_tr = torch.from_numpy(hr_all[:, idx_tr]).to(dev), torch.from_numpy(phs_all[:, idx_tr]).to(dev), _nf(data.s2[idx_tr], 3.5)
                eo = torch.from_numpy(data.e_pxrd[idx_tr]).to(dev)
                eps = torch.from_numpy(data.eps[idx_tr]).to(dev)
                cen = torch.from_numpy(data.is_centric[idx_tr]).to(dev)
                precision = G / eps / torch.from_numpy(1 + (2 * data.sigfp[idx_tr]/data.fp[idx_tr])**2).to(dev)
                partial = G * fa_tr.square().sum(0) / total_power
                var = 1 - (partial * (1 + len(r_el)/len(el_c))).clamp(max=0.8)
                ff_tr = torch.from_numpy(f_fix[idx_tr]).to(dev) if f_fix is not None else None
                om, dt = torch.zeros((B, 3), device=dev, requires_grad=True), torch.zeros((B, 3), device=dev, requires_grad=True)
                opt = torch.optim.Adam([{"params": [om], "lr": 0.012}, {"params": [dt], "lr": 0.09}])
                def rotation(w):
                    x, y, z = w.unbind(1)
                    o = torch.zeros_like(x)
                    K = torch.stack((o,-z,y,z,o,-x,-y,x,o), 1).reshape(-1,3,3)
                    return (torch.eye(3, device=dev) + 2*(K + K@K)/(1+w.square().sum(1))[:,None,None]) @ r0_t
                for step in range(24):
                    opt.zero_grad()
                    xf = torch.einsum("ai,bji,kj->bak", xyz_t, rotation(om), fmat_t) + (t0_t + dt@fmat_t.T)[:, None]
                    fc = (torch.zeros((B, len(idx_tr)), dtype=torch.complex64, device=dev) if ff_tr is None else ff_tr[None].expand(B, -1)) + sum(torch.sum(fa_tr[None] * torch.polar(torch.ones((B, len(el_c), len(idx_tr)), device=dev), (2 * math.pi) * torch.einsum("bak,nk->ban", xf, hr_tr[g])), 1) * ph_tr[g][None] for g in range(G))
                    power = fc.abs().square() / (eps*total_power)
                    llg = (_fragment_llg(eo, power, cen, var) * precision).sum(1)
                    if step < 23:
                        (-llg.sum()).backward()
                        opt.step()
                with torch.no_grad():
                    R_np = rotation(om).cpu().numpy()
                    t_np = ((t0_t + dt@fmat_t.T) % 1.0).cpu().numpy()
                    nf = np.einsum("ai,bji,kj->bak", xyz, R_np, fmat) + t_np[:, None]
                    cf, cel, cmeta = (nf if not r_el else np.concatenate([np.broadcast_to(r_frac[None], (B, len(r_el), 3)), nf], 1)), r_el + el_c, r_meta + meta_c
                    sc_b5, wv_b5 = _batched_b5_screen(data, cf, cel, devs, n_cycles=24, batch_sz=24, holdout_wval=True, grid_factor=2.2)
                    hr_w_t, ph_w_t, fa_w_t, xf_w = torch.from_numpy(hr_all[:, idx_wa]).to(dev), torch.from_numpy(phs_all[:, idx_wa]).to(dev), _nf(data.s2[idx_wa], 3.5), torch.from_numpy(nf).to(dev)
                    fc_add = torch.zeros((B, len(data.hkl)), dtype=torch.complex64, device=dev)
                    fc_add[:, idx_wa] = sum(torch.sum(fa_w_t[None] * torch.polar(torch.ones((B, len(el_c), len(idx_wa)), device=dev), (2 * math.pi) * torch.einsum("bak,nk->ban", xf_w, hr_w_t[g])), 1) * ph_w_t[g][None] for g in range(G))
                    fc_tot = fc_add.cpu().numpy() if f_fix is None else (fc_add.cpu().numpy() + f_fix[None])
                    for bi in range(B):
                        can = (xyz_ca @ R_np[bi].T) @ fmat.T + t_np[bi][None]; next_pool.append((cf[bi], cel, cmeta, fc_tot[bi], can if ca_fix is None else np.vstack([ca_fix, can]), float(sc_b5[bi]), float(wv_b5[bi]), float(llg[bi])))
        # Preserve both direct diffraction likelihood and DDM-supported placements.
        by_ll = sorted(range(len(next_pool)), key=lambda i: -next_pool[i][7])
        by_ddm = sorted(range(len(next_pool)), key=lambda i: -next_pool[i][6])
        ranked = dict.fromkeys(i for pair in zip(by_ll, by_ddm) for i in pair)
        roots = []
        for i in ranked:
            pose = next_pool[i]
            if all(_pose_rmsd(pose[4], other[4], R_ops, T_ops, omat) >= 0.8 for other in roots):
                roots.append(pose)
            if len(roots) >= max(args.n_out, 8):
                break
        if not roots:
            raise ValueError("No non-clashing poses survived the fragment search")
        print(f"[oak-seed {args.mode} copy {c_idx+1}/{n_copies}] best_B5_CC={roots[0][5]:.4f} selection_CC={roots[0][6]:.4f} log_likelihood={roots[0][7]:.2f}")
    sel = roots[: int(args.n_out)]
    return np.stack([s[0] for s in sel]), sel[0][1], sel[0][2], np.array([s[5] for s in sel], dtype=np.float32), np.array([s[6] for s in sel], dtype=np.float32)


def _write_seed_pdb(out_path: str | Path, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, frac_bank: np.ndarray, elems: list[str], meta: list[tuple[str, str, int, str]], scores: np.ndarray, wvals: np.ndarray) -> None:
    st = gemmi.Structure(); st.cell = cell; st.spacegroup_hm = sg.xhm()
    for m_i in range(len(frac_bank)):
        st.raw_remarks.append(f"REMARK   3 MODEL {m_i+1} WORK_CC {scores[m_i]:.4f} SELECTION_CC {wvals[m_i]:.4f}")
        mod, ch_map, res_map = gemmi.Model(str(m_i + 1)), {}, {}
        for fxyz, el, (cn, rn, rnum, aname) in zip(frac_bank[m_i], elems, meta):
            ch = ch_map.setdefault(cn, gemmi.Chain(cn))
            if (cn, rnum, rn) not in res_map: r = gemmi.Residue(); r.name, r.seqid = rn, gemmi.SeqId(rnum, " "); ch.add_residue(r); res_map[(cn, rnum, rn)] = ch[-1]
            at = gemmi.Atom(); at.name, at.element, at.occ, at.b_iso = aname, gemmi.Element(el), 1.0, 12.0
            at.pos = cell.orthogonalize(gemmi.Fractional(float(fxyz[0]), float(fxyz[1]), float(fxyz[2]))); res_map[(cn, rnum, rn)].add_atom(at)
        for ch in ch_map.values(): mod.add_chain(ch)
        st.add_model(mod)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True); st.write_pdb(str(out_path))


def main(argv: list[str] | None = None) -> None:
    raw, norm_argv, i = list(sys.argv[1:] if argv is None else argv), [], 0
    while i < len(raw):
        if raw[i] == "--mode" and i + 2 < len(raw) and raw[i + 1] == "pdb" and not raw[i + 2].startswith("-") and Path(raw[i + 2]).suffix.lower() in (".pdb", ".ent", ".cif"): norm_argv.extend(["--mode", "pdb", "--frag", raw[i + 2]]); i += 3
        else: norm_argv.append(raw[i]); i += 1
    epilog = "Examples:\n  oak-seed -e crambin_9pis_0p85A.mtz --mode ss -o seed_ss.pdb --bank-out seeds.npz\n  oak-seed -e crambin_9pis_1p25A.mtz --mode helix --copies 2 -o seed_2h.pdb\n  oak-seed -d crambin_neutron_4fc1.mtz --mode helix --copies 2 -o seed_4fc1.pdb\n  oak-seed -x data.mtz --mode atom --element Ca --n-sites 2 -o ca_sites.pdb\n  oak-seed -e data.mtz --mode pdb core.pdb -o placed_core.pdb\n"
    ap = argparse.ArgumentParser(prog="oak-seed", description="Standalone multi-radiation (-x/-d/-e) disulfide, heavy-atom, and 6D fragment seeder.", epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_io_args(ap)
    ap.add_argument("--mode", choices=["ss", "atom", "helix", "strand", "pdb"], default="ss", help="Search mode: ss (2.04A disulfide), atom, helix, strand, or pdb (default: ss)")
    ap.add_argument("-o", "--out", default="seed.pdb", help="Output multi-MODEL seed PDB path (default: seed.pdb)")
    ap.add_argument("--phased-out", metavar="MTZ", help="Run full DDM on this pose bank and write the phased MTZ")
    ap.add_argument("--best-out", metavar="PDB", help="Write only the fragment selected by --phased-out, for external programs")
    ap.add_argument("--bank-out", default=None, help="Optional .npz pose bank output for oak-dm --seeds")
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    for fl, tp, df, hp in [("--n-out", int, 16, "Top distinct poses written"), ("--top-patterson", int, None, "Patterson poses passed to GPU SOI-B5"), ("--bond-len", float, 2.04, "Diatomic bond length (A) for --mode ss"),
                           ("--dm-cycles", int, None, "SOI-B5 cycles per pose in ss/atom mode"), ("--element", str, "S", "Element for --mode atom"), ("--n-sites", int, 1, "Heavy-atom sites (1..4) for --mode atom"),
                           ("--frag", str, None, "Fragment PDB for --mode pdb"), ("--length", int, None, "Residues per helix/strand"), ("--lengths", str, None, "Comma-separated copy lengths, e.g. '12,7'"),
                           ("--crick", float, 0.0, "Darboux curvature radius (A; 0=straight)"), ("--n-strands", int, 2, "Strands in --mode strand"), ("--copies", int, 1, "Sequential copies to place"),
                           ("--n-rot", int, None, "Uniform SO(3) orientations (2400 fast, 48000 exhaustive)"), ("--top-rot", int, 192, "Top orientations passed to 3D-FFT TF")]: ap.add_argument(fl, type=tp, default=df, help=hp)
    ap.add_argument("--parallel", action="store_true", help="Build parallel beta-sheet instead of antiparallel")
    ap.add_argument("--deep", action="store_true", help="Carry full strong-E disulfide trajectories through DDM (default 16384 Patterson poses, 120 cycles)")
    ap.add_argument("--exhaustive", action="store_true", help="Run initial DDM on every sampled S–S/site pose, or FFT translations at every sampled fragment orientation")
    args = ap.parse_args(norm_argv)
    if args.best_out and not args.phased_out:
        ap.error("--best-out requires --phased-out to select a fragment")
    if args.deep and args.mode != "ss":
        ap.error("--deep applies to --mode ss")
    args.phase_bank = None
    if args.top_patterson is None:
        args.top_patterson = 16384 if args.deep else 2400
    if args.dm_cycles is None:
        args.dm_cycles = 120 if args.deep else 52
    if args.n_rot is None:
        args.n_rot = 48000 if args.exhaustive else 2400
    args.n_ddm = 0
    if min(args.n_rot, args.top_rot, args.n_out, args.top_patterson, args.dm_cycles, args.copies, args.n_strands, args.n_sites) < 1:
        ap.error("Search counts must be positive")
    paths = [Path(v).resolve() for v in (args.hklin, args.frag, args.out, args.phased_out, args.best_out, args.bank_out, args.json_out) if v]
    if len(paths) != len(set(paths)):
        ap.error("Use distinct input and output paths")
    torch.manual_seed(20261117)
    if args.mode == "pdb" and not args.frag: ap.error("--mode pdb requires a fragment path (e.g. --mode pdb core.pdb)")
    t0, rad, devs = time.time(), get_radiation(args), select_devices(args.device)
    data = load_reflections(args.hklin, radiation=rad, dmin=args.dmin, cell_vals=args.cell, sg_str=args.sg, ins_path=args.ins, free_col=args.free_col, free_val=args.free_val, hklf3=args.hklf3)
    frac_bank, elems, meta, scores, wvals = run_disulfide_or_atom_search(data, args, devs) if args.mode in ("ss", "atom") else run_6d_fragment_search(data, args, devs)
    _write_seed_pdb(args.out, data.cell, data.sg, frac_bank, elems, meta, scores, wvals)
    if args.bank_out:
        Path(args.bank_out).parent.mkdir(parents=True, exist_ok=True)
        reference = "S" if len(elems) <= 12 else "C"
        base_sf = float(atomic_scattering_factor(reference, 0., rad)) or 1.
        weights = np.array([atomic_scattering_factor(e, 0., rad) / base_sf for e in elems], dtype=np.float32)
        phase_data = {}
        if args.deep:
            phase_data = dict(phases_deg=args.phase_bank, hkl=data.hkl, work_mask=data.work_mask,
                              cell=data.cell.parameters, spacegroup=data.sg.xhm())
        cart = frac_bank @ np.array(data.cell.orth.mat.tolist(), dtype=np.float32).T
        np.savez_compressed(args.bank_out, frac_coords=frac_bank, cart_coords=cart,
                            weights=np.broadcast_to(weights, frac_bank.shape[:2]), elements=np.array(elems),
                            scores=scores, wval_cc=wvals, mode=args.mode, radiation=rad, **phase_data)
    dt = round(time.time() - t0, 3)
    summary = {"hklin": args.hklin, "radiation": rad, "mode": args.mode, "exhaustive": args.exhaustive,
               "n_initial_ddm_poses": args.n_ddm, "n_poses_written": len(frac_bank), "out_pdb": args.out,
               "best_score": float(scores[0]), "best_wval_cc": float(wvals[0]), "elapsed_sec": dt}
    if args.deep:
        summary.update(deep_cycles=args.dm_cycles, best_medium_cc=float(scores[0]))
    if args.mode in ("helix", "strand", "pdb"):
        summary["rotations_per_copy"] = args.n_rot
        summary["translation_search_rotations_per_root"] = args.n_rot if args.exhaustive else min(args.top_rot, args.n_rot)
    print(f"[oak-seed] Wrote {len(frac_bank)} pose(s) ({len(elems)} atoms/pose, rad={rad}) -> {args.out} in {dt:.2f}s")
    if args.phased_out:
        from oak import dm
        options = dm.build_parser().parse_args([args.hklin, "--pdb", args.out, "-o", args.phased_out, "--device", args.device])
        options.radiation = rad
        summary["dm"] = dm.run(options, data, seed_phases=args.phase_bank)
        if args.best_out:
            st = gemmi.read_structure(args.out)
            trials = list(st) if args.deep else dm._pdb_trials(list(st), data.cell)[0]
            index = summary["dm"]["winner_index"]
            winner = trials[index].clone()
            del st[:]
            st.add_model(winner)
            st.raw_remarks = [f"REMARK   3 OAK DDM SELECTED TRIAL {index+1}"]
            Path(args.best_out).parent.mkdir(parents=True, exist_ok=True)
            st.write_pdb(args.best_out)
            summary["selected_pdb"] = args.best_out
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")



if __name__ == "__main__":
    main()
