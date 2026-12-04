#!/usr/bin/env python3
"""oak-peak: Radiation-aware small-molecule builder & macromolecular H/^1H/D/heavy omit peak finder."""
from __future__ import annotations
import argparse, csv, json, math, os, re
from typing import Any
import gemmi, numpy as np, torch, torch.nn.functional as F
from oak.core import (
    OakData, add_common_io_args, atomic_scattering_factor, calc_structure_factors,
    get_radiation, load_reflections, optimal_grid_shape, parse_shelx_ins, select_devices,
)

NEUTRON_BC_FM = {"H": -3.7390, "D": 6.6710, "C": 6.6460, "N": 9.3600, "O": 5.8030, "S": 2.8470, "P": 5.1300}

def _parse_formula(formula: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for sym, num in re.findall(r"([A-Z][a-z]?)\s*([0-9.]*)", formula or ""):
        el = "D" if sym == "D" else gemmi.Element(sym).name
        if el != "X" or sym == "D":
            out[el] = out.get(el, 0.0) + (float(num) if num else 1.0)
    return out

def _sym_arrays(sg: gemmi.SpaceGroup) -> tuple[np.ndarray, np.ndarray]:
    ops = list(sg.operations()); den = float(ops[0].DEN)
    return np.array([op.rot for op in ops], dtype=np.float64) / den, np.array([op.tran for op in ops], dtype=np.float64) / den

def _min_sym_dist(orth: np.ndarray, rots: np.ndarray, trans: np.ndarray, f1: np.ndarray, f2: np.ndarray) -> float:
    df = ((np.einsum("sij,j->si", rots, f2) + trans) - f1[None, :] + 0.5) % 1.0 - 0.5
    return float(np.sqrt(np.min(np.sum((df @ orth.T) ** 2, axis=1))))

def _site_occ(orth: np.ndarray, rots: np.ndarray, trans: np.ndarray, f: np.ndarray, tol: float = 0.35) -> float:
    df = ((np.einsum("sij,j->si", rots, f) + trans) - f[None, :] + 0.5) % 1.0 - 0.5
    return 1.0 / float(max(int(np.sum(np.sqrt(np.sum((df @ orth.T) ** 2, axis=1)) < tol)), 1))

def _input_phases(data: OakData, hklin: str) -> tuple[np.ndarray | None, np.ndarray]:
    fom = data.input_fom if data.input_fom is not None else np.ones_like(data.fp)
    if data.input_phases_deg is not None or not str(hklin).lower().endswith(".mtz"):
        return data.input_phases_deg, fom
    mtz = gemmi.read_mtz_file(str(hklin))
    p_col = next((c.label for c in mtz.columns if c.type == "P"), None)
    if p_col is None:
        return None, fom
    idx = mtz.column_with_label(p_col).idx
    pmap = {(int(r[0]), int(r[1]), int(r[2])): float(r[idx]) for r in np.array(mtz, copy=False)}
    return np.nan_to_num(np.array([pmap.get((int(h), int(k), int(l)), 0.0) for h, k, l in data.hkl], dtype=np.float32), nan=0.0), fom


def _work_map(data: OakData, amps: np.ndarray, phi_deg: np.ndarray, grid_factor: float = 3.6) -> np.ndarray:
    w = data.work_mask & np.isfinite(amps) & np.isfinite(phi_deg) & (amps > 0.0)
    nx, ny, nz = optimal_grid_shape(data.cell, data.sg, max(float(data.d_min), 0.55), grid_factor=grid_factor)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup, mtz.cell = data.sg, data.cell
    mtz.set_cell_for_all(data.cell); mtz.add_column("F", "F"); mtz.add_column("PHI", "P")
    mtz.set_data(np.column_stack([data.hkl[w].astype(np.float32), amps[w].astype(np.float32), (phi_deg[w] % 360.0).astype(np.float32)]))
    rho = np.array(mtz.transform_f_phi_to_map("F", "PHI", exact_size=[nx, ny, nz]), dtype=np.float32, copy=True)
    return (rho - float(np.mean(rho))) / max(float(np.std(rho)), 1e-8)


def _pick_extrema(z_map: np.ndarray, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, cut: float, min_sep: float, cap: int, troughs: bool = False) -> list[tuple[np.ndarray, float]]:
    if cap <= 0:
        return []
    work = (-z_map if troughs else z_map).astype(np.float32, copy=False)
    wt = torch.from_numpy(work)[None, None]
    pts = np.argwhere((work >= float(cut)) & (wt == F.max_pool3d(F.pad(wt, (1, 1, 1, 1, 1, 1), mode="circular"), 3, stride=1))[0, 0].numpy())
    if len(pts) == 0:
        return []
    nx, ny, nz = z_map.shape
    orth, (rots, trans) = np.array(cell.orth.mat.tolist(), dtype=np.float64), _sym_arrays(sg)
    out: list[tuple[np.ndarray, float]] = []
    for idx in np.argsort(-work[pts[:, 0], pts[:, 1], pts[:, 2]]):
        ix, iy, iz = int(pts[idx, 0]), int(pts[idx, 1]), int(pts[idx, 2])
        v0, sh = float(work[ix, iy, iz]), np.zeros(3, dtype=np.float64)
        for ax, (nd, i0) in enumerate(((nx, ix), (ny, iy), (nz, iz))):
            im, ip = (i0 - 1) % nd, (i0 + 1) % nd
            vm = float(work[im, iy, iz] if ax == 0 else (work[ix, im, iz] if ax == 1 else work[ix, iy, im]))
            vp = float(work[ip, iy, iz] if ax == 0 else (work[ix, ip, iz] if ax == 1 else work[ix, iy, ip]))
            if (den := vm - 2.0 * v0 + vp) < -1e-6:
                sh[ax] = float(np.clip(0.5 * (vm - vp) / den, -0.45, 0.45))
        frac = np.array([((ix + sh[0]) / nx) % 1.0, ((iy + sh[1]) / ny) % 1.0, ((iz + sh[2]) / nz) % 1.0], dtype=np.float64)
        if not any(_min_sym_dist(orth, rots, trans, frac, pf) < min_sep for pf, _ in out):
            out.append((frac, -v0 if troughs else v0))
            if len(out) >= cap:
                break
    return out


def _work_mfo_dfc(data: OakData, fc: np.ndarray, n_bins: int = 12) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    w, tr, wv = data.work_mask & (data.fp > 0), data.train_mask & (data.fp > 0), data.wval_mask & (data.fp > 0)
    fc_a, phi = np.abs(fc).astype(np.float64), (np.rad2deg(np.angle(fc)) % 360.0).astype(np.float32)
    edges = np.quantile(data.s2[w], np.linspace(0.0, 1.0, min(n_bins, max(int(np.sum(w)) // 25, 2)) + 1))
    edges[0], edges[-1] = -1.0, float(np.max(data.s2)) + 1.0
    k_sh, sa_sh = np.ones_like(fc_a), np.full_like(fc_a, 0.75)
    for b in range(len(edges) - 1):
        mb = (data.s2 >= edges[b]) & (data.s2 < edges[b + 1])
        mtr = mb & (tr if np.any(mb & tr) else w)
        if np.any(mtr):
            k_sh[mb] = max(float(np.sum(data.fp[mtr] * fc_a[mtr]) / max(float(np.sum(fc_a[mtr] ** 2)), 1e-8)), 1e-4)
            mev = mb & (wv if int(np.sum(mb & wv)) >= 5 else mtr)
            if int(np.sum(mev)) >= 3 and float(np.std(fc_a[mev])) > 1e-8:
                sa_sh[mb] = float(np.clip(math.sqrt(max(float(np.corrcoef(data.fp[mev], fc_a[mev])[0, 1]), 0.05)), 0.25, 0.96))
    fcs = k_sh * fc_a
    xs = np.clip(2.0 * sa_sh * (data.fp / max(float(np.median(data.fp[w])), 1e-6)) * (fcs / max(float(np.median(fcs[w])), 1e-6)) / np.maximum(1.0 - sa_sh ** 2, 0.08), 0.0, 40.0)
    diff = np.where(w, np.tanh(0.5 * xs) * data.fp - fcs, 0.0)
    rw = float(np.sum(np.abs(data.fp[w] - fcs[w])) / max(float(np.sum(data.fp[w])), 1e-8))
    fm = (~data.work_mask) & (data.fp > 0)
    rf = float(np.sum(np.abs(data.fp[fm] - fcs[fm])) / max(float(np.sum(data.fp[fm])), 1e-8)) if np.any(fm) else None
    return np.abs(diff).astype(np.float32), np.where(diff >= 0.0, phi, (phi + 180.0) % 360.0).astype(np.float32), {"r_work": round(rw, 4), "r_free": (round(rf, 4) if rf is not None else None)}


def _atoms_to_st(atoms: list[dict[str, Any]], cell: gemmi.UnitCell, sg: gemmi.SpaceGroup) -> gemmi.Structure:
    st, mod, ch, res = gemmi.Structure(), gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    st.cell, st.spacegroup_hm, res.name, res.seqid = cell, sg.xhm(), "LIG", gemmi.SeqId(1, " ")
    for a in atoms:
        at = gemmi.Atom()
        at.name, at.element = str(a["name"])[:4], gemmi.Element("D" if a["element"] == "D" else a["element"])
        at.pos, at.occ, at.b_iso = cell.orthogonalize(gemmi.Fractional(*a["frac"])), float(a["occ"]), float(a["b_iso"])
        res.add_atom(at)
    ch.add_residue(res); mod.add_chain(ch); st.add_model(mod)
    return st


def _site_factors(st, data):
    """Direct summation avoids grid interpolation error for sharp small-molecule sites."""
    st.setup_cell_images()
    calculator = {"neutron": gemmi.StructureFactorCalculatorN, "xray": gemmi.StructureFactorCalculatorX,
                  "electron": gemmi.StructureFactorCalculatorE}[data.radiation](st.cell)
    return np.asarray([calculator.calculate_sf_from_model(st[0], h) for h in data.hkl], dtype=np.complex64)


def _lsq_work_only(atoms: list[dict[str, Any]], data: OakData, n_steps: int, dev: torch.device) -> None:
    if n_steps <= 0 or not atoms:
        return
    w = data.work_mask & (data.fp > 0)
    hkl_t, fp_t = torch.tensor(data.hkl[w].astype(np.float32), device=dev), torch.tensor(data.fp[w].astype(np.float32), device=dev)
    sig_t = torch.tensor(np.maximum(data.sigfp[w], 0.05 * np.median(data.fp[w])).astype(np.float32), device=dev)
    s2_w, (rots, trans) = data.s2[w], _sym_arrays(data.sg)
    s2_t, rot_t, trn_t = torch.tensor(s2_w.astype(np.float32), device=dev), torch.tensor(rots.astype(np.float32), device=dev), torch.tensor(trans.astype(np.float32), device=dev)
    occ_t, frac0 = torch.tensor([float(a["occ"]) for a in atoms], dtype=torch.float32, device=dev), torch.tensor(np.array([a["frac"] for a in atoms], dtype=np.float32), device=dev)
    dfr = torch.zeros_like(frac0, requires_grad=True)
    b_p = torch.tensor([float(a["b_iso"]) for a in atoms], device=dev, requires_grad=True)
    factors = torch.tensor(np.stack([atomic_scattering_factor(a["element"], s2_w, data.radiation)
                                    for a in atoms], axis=1), dtype=torch.float32, device=dev)
    weights = 1 / (sig_t.square() + (.12 * fp_t).square())
    frac_mat = torch.tensor(data.cell.frac.mat.tolist(), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam([{"params":[dfr], "lr":.015}, {"params":[b_p], "lr":.08}])
    best_loss = torch.tensor(float("inf"), device=dev)
    best_xyz, best_b = frac0.clone(), b_p.detach().clone()
    for step in range(n_steps + 1):
        xyz = frac0 + dfr.clamp(-.22, .22) @ frac_mat.T
        b = b_p.clamp(.05, 45.)
        images = torch.einsum("sij,mj->smi", rot_t, xyz) + trn_t[:, None]
        ph = 2 * math.pi * torch.einsum("ni,smi->nsm", hkl_t, images)
        scattering = factors * occ_t * torch.exp(-s2_t[:, None] * b)
        amp = ((ph.cos().sum(1)*scattering).sum(1).square() +
               (ph.sin().sum(1)*scattering).sum(1).square() + 1e-8).sqrt()
        scale = (weights * fp_t * amp).sum() / (weights * amp.square()).sum().clamp_min(1e-10)
        loss = (weights * (fp_t - scale*amp).square()).mean()
        with torch.no_grad():
            take = loss < best_loss
            best_xyz = torch.where(take, xyz, best_xyz)
            best_b = torch.where(take, b, best_b)
            best_loss = torch.minimum(best_loss, loss)
        if step < n_steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    fr_f, b_f = (best_xyz % 1).cpu().numpy(), best_b.cpu().numpy()
    for i, a in enumerate(atoms):
        a["frac"], a["b_iso"] = fr_f[i].astype(np.float64), round(float(b_f[i]), 3)


def _repair_sites(atoms, data, dev, cycles, labels_only=False):
    """Profile a work-only amplitude scale for each proposed type swap or site move."""
    work = data.work_mask
    h, f, s2 = data.hkl[work], data.fp[work], data.s2[work]
    rotations, translations = _sym_arrays(data.sg)
    orth = np.array(data.cell.orth.mat.tolist())
    weights = 1 / np.maximum(data.sigfp[work]**2 + (.12*f)**2, (.07*np.median(f))**2)
    factors = {a["element"]: atomic_scattering_factor(a["element"], s2, data.radiation) for a in atoms}

    def basis(x):
        return np.exp(2j*np.pi * (h @ (rotations@x + translations).T)).sum(axis=1)

    def residual(fc):
        amp = np.abs(fc)
        scale = (weights*f*amp).sum(axis=-1) / (weights*amp**2).sum(axis=-1).clip(min=1e-10)
        return (weights*(f - scale[..., None]*amp)**2).sum(axis=-1)

    for _ in range(cycles):
        thermal = np.array([a["occ"]*np.exp(-a["b_iso"]*s2) for a in atoms])
        site = np.stack([basis(a["frac"]) for a in atoms])*thermal
        labels = [a["element"] for a in atoms]
        fc = sum(v*factors[e] for v, e in zip(site, labels))
        for _ in atoms:
            pairs = [(i,j) for i,e in enumerate(labels) for j in range(i)
                     if e != labels[j] and not {e,labels[j]} & {"H","D"}]
            best, swap = residual(fc), None
            for offset in range(0, len(pairs), 64):
                group = pairs[offset:offset+64]
                delta = np.stack([(factors[labels[j]]-factors[labels[i]])*(site[i]-site[j]) for i,j in group])
                cost = residual(fc + delta)
                k = int(cost.argmin())
                if cost[k] < best - 1e-6:
                    best, swap = cost[k], (*group[k], delta[k])
            if swap is None:
                break
            i,j,delta = swap
            labels[i],labels[j] = labels[j],labels[i]
            fc += delta
        for a, element in zip(atoms, labels):
            a["element"] = element
        if labels_only:
            break
        # The site-move pass runs on the heavy model before hydrogen picking.
        amp, phase, _ = _work_mfo_dfc(data, _site_factors(_atoms_to_st(atoms, data.cell, data.sg), data))
        peaks = _pick_extrema(_work_map(data, amp, phase, 3.8), data.cell, data.sg, 1.7, .8, 24)
        best, move = .995*residual(fc), None
        for i, a in enumerate(atoms):
            options = [q for q,_ in peaks if all(
                _min_sym_dist(orth, rotations, translations, q, other["frac"]) >= 1.05
                for j,other in enumerate(atoms) if j != i)]
            if not options:
                continue
            delta = (np.stack([basis(q) for q in options])*thermal[i] - site[i])*factors[a["element"]]
            cost = residual(fc + delta)
            k = int(cost.argmin())
            if cost[k] < best:
                best, move = cost[k], (i, options[k])
        if move is not None:
            atoms[move[0]]["frac"] = move[1]
        _lsq_work_only(atoms, data, 10, dev)
    counts = {}
    for a in atoms:
        e = a["element"]
        counts[e] = counts.get(e, 0) + 1
        a["name"] = f"{e}{counts[e]}"


def _write_ins(path: str, atoms: list[dict[str, Any]], cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, rad: str) -> None:
    els, ops, centro = list(dict.fromkeys(a["element"] for a in atoms)), list(sg.operations()), sg.is_centrosymmetric()
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"TITL oak-peak ({rad})\nCELL 1.0000 {cell.a:.4f} {cell.b:.4f} {cell.c:.4f} {cell.alpha:.3f} {cell.beta:.3f} {cell.gamma:.3f}\nZERR {len(ops)} 0.001 0.001 0.001 0.01 0.01 0.01\nLATT {1 if centro else -1}\n")
        for op in ops:
            if op.triplet() != "x,y,z" and (not centro or op.triplet() != "-x,-y,-z"):
                f.write(f"SYMM {op.triplet().upper()}\n")
        if rad == "neutron":
            for el in els:
                f.write(f"SFAC {el} 0 0 0 0 0 0 0 0 {NEUTRON_BC_FM.get(el, 6.0) * 0.1:.5f} 0 0 1.0 0.0 10.0\n")
        else:
            f.write("SFAC " + " ".join("H" if e == "D" else e for e in els) + "\n")
        f.write("UNIT " + " ".join(str(sum(1 for a in atoms if a["element"] == e) * len(ops)) for e in els) + "\n")
        for a in atoms:
            fr, u = a["frac"], float(a["b_iso"]) / (8.0 * math.pi * math.pi)
            f.write(f"{a['name']:<6s} {els.index(a['element']) + 1:2d} {fr[0]:9.5f} {fr[1]:9.5f} {fr[2]:9.5f} {10.0 + float(a['occ']):8.5f} {u:7.4f}\n")
        f.write("HKLF 4\nEND\n")


def _smallmol_mode(args: argparse.Namespace, data: OakData, rad: str, dev: torch.device) -> dict[str, Any]:
    phi_in, fom_in = _input_phases(data, args.hklin)
    if phi_in is None:
        raise SystemExit("oak-peak Mode A requires phased reflection input (run oak-dm / oak-sym first).")
    z_map = _work_map(data, data.fp * fom_in, phi_in, 3.8)
    orth, (rots, trans) = np.array(data.cell.orth.mat.tolist(), dtype=np.float64), _sym_arrays(data.sg)
    n_ops, s2_w, ins_f = len(rots), data.s2[data.work_mask], (parse_shelx_ins(args.ins).get("formula", {}) if args.ins else {})
    has_stoich = bool(args.formula or ins_f)
    if args.formula:
        fcnt = _parse_formula(args.formula)
        v_mol = sum((22.0 if k in ("S", "P", "Cl", "Br") else (5.0 if k in ("H", "D") else 13.5)) * v for k, v in fcnt.items())
        z_asu = max((float(args.z) if args.z > 0 else float(max(1, round(data.cell.volume / max(v_mol, 12.0))))) / n_ops, 0.25)
    elif ins_f:
        fcnt = {("D" if k == "D" else gemmi.Element(k).name): float(v) for k, v in ins_f.items()}
        z_asu = 1.0 / n_ops  # SHELX UNIT counts atoms in the full cell.
    else:
        fcnt, z_asu = {"C": max(round(data.cell.volume / (18.0 * n_ops)), 4.0)}, 1.0
    h_asu = {k: max(int(round(v * z_asu)), 0) for k, v in fcnt.items() if k not in ("H", "D")}
    n_heavy, n_h_asu, n_d_asu = max(sum(h_asu.values()), 1), int(round(fcnt.get("H", 0.0) * z_asu)), int(round(fcnt.get("D", 0.0) * z_asu))

    raw_p = _pick_extrema(z_map, data.cell, data.sg, 1.15, (0.80 if rad == "neutron" else 1.08), max(int((n_heavy + n_h_asu + n_d_asu) * 2.0), 40))
    heavy_p, d_sat = [], []
    for f, zv in raw_p:
        ds = [_min_sym_dist(orth, rots, trans, f, hf) for hf, _ in heavy_p]
        if not any(d < 0.78 for d in ds):
            (d_sat if (rad == "neutron" and any(0.78 <= d <= 1.18 for d in ds) and heavy_p) else heavy_p).append((f, zv))
    if len(heavy_p) > n_heavy:
        sc = sorted([(zi + (1.10 if any(1.12 <= _min_sym_dist(orth, rots, trans, fi, fj) <= 1.95 for j, (fj, _) in enumerate(heavy_p[: max(n_heavy + 4, 8)]) if i != j) else 0.0), fi, zi) for i, (fi, zi) in enumerate(heavy_p)], key=lambda t: -t[0])
        d_sat.extend([(t[1], t[2]) for t in sc[n_heavy:]]); heavy_p = [(t[1], t[2]) for t in sc[:n_heavy]]

    pool = sorted(([el for el, c in h_asu.items() for _ in range(c)] + ["C"] * len(heavy_p))[: len(heavy_p)], key=lambda e: -float(np.mean(atomic_scattering_factor(e, s2_w, rad))))
    ps = []
    for i, (fi, zi) in enumerate(heavy_p):
        bds = [b for j, (fj, _) in enumerate(heavy_p) if i != j and 1.14 <= (b := _min_sym_dist(orth, rots, trans, fi, fj)) <= 1.92]
        mbl = float(np.mean(bds)) if bds else 1.50
        s = zi + ((-0.35 if rad == "neutron" else 0.35) if (len(bds) == 1 and 1.18 <= mbl <= 1.32 and h_asu.get("O", 0) > 0) else 0.0)
        if bds and (mbl >= 1.70 or (len(bds) == 4 and 1.42 <= mbl <= 1.56)) and (h_asu.get("S", 0) + h_asu.get("P", 0) > 0):
            s += -2.0 if rad == "neutron" else 1.5
        ps.append(s)
    els_out = ["C"] * len(heavy_p)
    for rk, ai in enumerate(np.argsort(-np.array(ps))):
        els_out[int(ai)] = pool[rk]
    atoms, cnt = [], {}
    for (fi, zi), el in zip(heavy_p, els_out):
        cnt[el] = cnt.get(el, 0) + 1
        atoms.append({"name": f"{el}{cnt[el]}", "element": el, "frac": fi.copy(), "b_iso": min(6., 4.*data.d_min**2), "occ": _site_occ(orth, rots, trans, fi), "sigma": round(zi, 3)})

    _lsq_work_only(atoms, data, int(args.lsq), dev)
    if atoms and has_stoich and args.lsq >= 8 and args.repair_cycles:
        _repair_sites(atoms, data, dev, args.repair_cycles)
    d_amp, d_phi, rf_h = _work_mfo_dfc(data, _site_factors(_atoms_to_st(atoms, data.cell, data.sg), data))
    z_diff, heavy_only = _work_map(data, d_amp, d_phi, 3.8), list(atoms)
    if rad == "neutron" and heavy_only:
        h_cap = n_h_asu if has_stoich else len(heavy_only) * 2
        for tf, tz in _pick_extrema(0.55 * z_diff + 0.45 * z_map, data.cell, data.sg, float(args.sigma), 1.22, 2 * h_cap, troughs=True):
            if 0.78 <= min(_min_sym_dist(orth, rots, trans, tf, a["frac"]) for a in heavy_only) <= 1.26 and all(_min_sym_dist(orth, rots, trans, tf, a["frac"]) >= 0.76 for a in atoms):
                cnt["H"] = cnt.get("H", 0) + 1
                atoms.append({"name": f"H{cnt['H']}", "element": "H", "frac": tf, "b_iso": min(9., 7.*data.d_min**2), "occ": _site_occ(orth, rots, trans, tf), "sigma": round(tz, 3)})
                if cnt["H"] >= h_cap:
                    break
        if n_d_asu > 0 or not has_stoich:
            for df, dz in d_sat + _pick_extrema(z_diff, data.cell, data.sg, max(float(args.sigma) + 0.4, 2.4), 1.22, 24, troughs=False):
                if (n_d_asu > 0 or dz >= 4.0) and 0.80 <= min(_min_sym_dist(orth, rots, trans, df, a["frac"]) for a in heavy_only) <= 1.16 and all(_min_sym_dist(orth, rots, trans, df, a["frac"]) >= 0.76 for a in atoms):
                    cnt["D"] = cnt.get("D", 0) + 1
                    atoms.append({"name": f"D{cnt['D']}", "element": "D", "frac": df, "b_iso": 8.0, "occ": _site_occ(orth, rots, trans, df), "sigma": round(dz, 3)})
                    if n_d_asu > 0 and cnt["D"] >= n_d_asu:
                        break
    elif heavy_only and (n_h_asu > 0 or not has_stoich):
        for hf, hz in _pick_extrema(z_diff, data.cell, data.sg, float(args.sigma), 1.22, max(n_h_asu * 2, 24), troughs=False):
            if 0.80 <= min(_min_sym_dist(orth, rots, trans, hf, a["frac"]) for a in heavy_only) <= 1.18 and all(_min_sym_dist(orth, rots, trans, hf, a["frac"]) >= 0.78 for a in atoms):
                cnt["H"] = cnt.get("H", 0) + 1
                atoms.append({"name": f"H{cnt['H']}", "element": "H", "frac": hf, "b_iso": min(9., 7.*data.d_min**2), "occ": _site_occ(orth, rots, trans, hf), "sigma": round(hz, 3)})
                if n_h_asu > 0 and cnt["H"] >= n_h_asu:
                    break

    if int(args.lsq) >= 6:
        _lsq_work_only(atoms, data, max(int(args.lsq) // 3, 4), dev)
        if atoms and has_stoich and args.repair_cycles:
            _repair_sites(atoms, data, dev, 1, labels_only=True)
    st_out = _atoms_to_st(atoms, data.cell, data.sg)
    _, _, rf_fin = _work_mfo_dfc(data, _site_factors(st_out, data))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True); st_out.write_pdb(args.out)
    if args.cif_out:
        st_out.make_mmcif_document().write_file(args.cif_out)
    if args.ins_out:
        _write_ins(args.ins_out, atoms, data.cell, data.sg, rad)
    n1h, n2d = sum(1 for a in atoms if a["element"] == "H"), sum(1 for a in atoms if a["element"] == "D")
    print(f"[oak-peak smallmol] rad={rad} heavy={len(heavy_only)} H={n1h} D={n2d} R_work={rf_fin['r_work']} R_free={rf_fin['r_free']} -> {args.out}")
    return {"mode": "smallmol", "radiation": rad, "n_heavy": len(heavy_only), "n_H": n1h, "n_D": n2d, "rfactors_heavy": rf_h, "rfactors_final": rf_fin, "atoms": [{**a, "frac": [round(float(x), 5) for x in a["frac"]]} for a in atoms]}


def _omit_or_map_mode(args: argparse.Namespace, data: OakData, rad: str) -> dict[str, Any]:
    orth, (rots, trans) = np.array(data.cell.orth.mat.tolist(), dtype=np.float64), _sym_arrays(data.sg)
    rf_h, rf_full, parents, amides = {}, {}, [], []
    if args.pdb:
        st_in = gemmi.read_structure(args.pdb); st_in.cell, st_in.spacegroup_hm = data.cell, data.sg.xhm()
        if any(a.element.name in ("H", "D") for ch in st_in[0] for r in ch for a in r):
            _, _, rf_full = _work_mfo_dfc(data, calc_structure_factors(st_in, data, radiation=rad))
        st_h = st_in.clone(); st_h.remove_hydrogens()
        d_amp, d_phi, rf_h = _work_mfo_dfc(data, calc_structure_factors(st_h, data, radiation=rad))
        z_diff = _work_map(data, d_amp, d_phi, 3.5); fg = gemmi.FloatGrid(z_diff, data.cell, data.sg)
        for ch in st_h[0]:
            prot_r = [r for r in ch if r.name.strip() not in ("HOH", "DOD", "WAT")]
            for r in ch:
                for a in r:
                    f = data.cell.fractionalize(a.pos)
                    parents.append((ch.name, r.name.strip(), int(r.seqid.num or 0), a.name.strip(), np.array([f.x % 1.0, f.y % 1.0, f.z % 1.0])))
            if rad == "neutron":
                for ir in range(1, len(prot_r)):
                    r, rp = prot_r[ir], prot_r[ir - 1]
                    if r.name.strip() != "PRO" and r.find_atom("N", "\0") and r.find_atom("CA", "\0") and rp.find_atom("C", "\0"):
                        pn, pca, pc0 = np.array(list(r.find_atom("N", "\0").pos)), np.array(list(r.find_atom("CA", "\0").pos)), np.array(list(rp.find_atom("C", "\0").pos))
                        if float(np.linalg.norm(pn - pc0)) < 1.85:
                            u1, u2 = (pc0 - pn) / max(float(np.linalg.norm(pc0 - pn)), 1e-8), (pca - pn) / max(float(np.linalg.norm(pca - pn)), 1e-8)
                            zs = float(fg.interpolate_value(gemmi.Position(*(pn - 1.015 * (u1 + u2) / max(float(np.linalg.norm(u1 + u2)), 1e-8)))))
                            amides.append({"chain": ch.name, "resseq": int(r.seqid.num or ir + 1), "resname": r.name.strip(), "omit_sigma": round(zs, 3)})
    else:
        phi_in, fom_in = _input_phases(data, args.hklin)
        if phi_in is None:
            raise SystemExit("oak-peak requires either --pdb model.pdb or phased hklin reflections.")
        z_diff = _work_map(data, data.fp * fom_in, phi_in, 3.5)

    pos_pk = _pick_extrema(z_diff, data.cell, data.sg, float(args.sigma), 0.80, 350, troughs=False)
    neg_tr = _pick_extrema(z_diff, data.cell, data.sg, float(args.sigma), 0.80, 350, troughs=True) if rad == "neutron" else []
    st_pk, mod, ch_o, records = gemmi.Structure(), gemmi.Model("1"), gemmi.Chain("P"), []
    st_pk.cell, st_pk.spacegroup_hm = data.cell, data.sg.xhm()

    def _near(frac: np.ndarray) -> tuple[float, tuple[str, str, int, str] | None]:
        bd, bi = 999.0, None
        for chn, rn, rnum, an, pf in parents:
            if (d := _min_sym_dist(orth, rots, trans, frac, pf)) < bd:
                bd, bi = d, (chn, rn, rnum, an)
        return bd, bi

    def _emit(frac: np.ndarray, sig: float, el: str, kind: str, pi: tuple[str, str, int, str] | None, dp: float) -> None:
        pos, k = data.cell.orthogonalize(gemmi.Fractional(*frac)), len(records) + 1
        res, at = gemmi.Residue(), gemmi.Atom()
        res.name, res.seqid = ("UNX" if el not in ("H", "D") else ("DOD" if el == "D" else "HYD")), gemmi.SeqId(k, " ")
        at.name, at.element, at.pos, at.occ, at.b_iso = el[:2], gemmi.Element("D" if el == "D" else el), pos, 1.0, round(abs(sig), 2)
        res.add_atom(at); ch_o.add_residue(res)
        records.append({"id": k, "kind": kind, "element": el, "sigma": round(sig, 3), "x": round(pos.x, 3), "y": round(pos.y, 3), "z": round(pos.z, 3), "parent": (f"{pi[0]}:{pi[1]}{pi[2]}.{pi[3]}" if pi else ""), "dist_parent_A": (round(dp, 3) if pi else None)})

    for pf, pz in pos_pk:
        dp, pi = _near(pf)
        if not parents:
            _emit(pf, pz, ("O" if pz >= args.heavy_sigma else ("D" if rad == "neutron" else "C")), "map_peak", None, 0.0)
        elif pz >= float(args.heavy_sigma) and dp >= 1.35:
            _emit(pf, pz, ("O" if rad == "neutron" else "S"), "unmodeled_heavy_or_solvent", pi, dp)
        elif 0.78 <= dp <= 1.22 and pi is not None:
            rn, an = pi[1], pi[3]
            _emit(pf, pz, ("D" if rad == "neutron" else "H"), (("water_OD" if rn in ("HOH", "DOD", "WAT") else ("amide_ND" if an == "N" else "polar_OD_ND")) if rad == "neutron" else ("water_OH" if rn in ("HOH", "DOD", "WAT") else ("amide_NH" if an == "N" else ("ca_ha" if an == "CA" else ("polar_OH_NH" if an[:1] in ("O", "N") else "sidechain_CH"))))), pi, dp)
    for tf, tz in neg_tr:
        dp, pi = _near(tf)
        if (not parents) or (0.76 <= dp <= 1.26):
            _emit(tf, tz, "H", "nuclear_1H_trough", pi, dp)

    mod.add_chain(ch_o); st_pk.add_model(mod)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True); st_pk.write_pdb(args.out)
    cats: dict[str, int] = {}
    for r in records:
        cats[r["kind"]] = cats.get(r["kind"], 0) + 1
    print(f"[oak-peak {'omit' if args.pdb else 'map'}] rad={rad} total={len(records)} breakdown={cats} R_heavy={rf_h} -> {args.out}")
    return {"mode": ("omit" if args.pdb else "map"), "radiation": rad, "rfactors_heavy_only": rf_h, "rfactors_with_input_HD": rf_full, "counts_by_category": cats, "amide_hd_exchange": amides, "peaks": records}


def main(argv: list[str] | None = None) -> int:
    epilog = ("Examples:\n  oak-peak -e tyrosine_symm.mtz --formula 'C9 H11 N O3' --lsq 15 -o tyrosine.pdb --ins-out tyr.ins\n"
              "  oak-peak -d tgs_symm.mtz --formula 'C6 H17 N3 O10 S' --lsq 15 -o tgs_neutron.pdb\n"
              "  oak-peak -e crambin_9pis_0p85A.mtz --pdb refined_9pis.pdb --sigma 2.0 -o h_peaks.pdb --json-out h.json\n"
              "  oak-peak -d crambin_neutron_4fc1.mtz --pdb refined_4fc1.pdb --sigma 2.0 -o hd_peaks.pdb --json-out hd.json\n")
    p = argparse.ArgumentParser(prog="oak-peak", description="OAK radiation-aware small-molecule builder & H/^1H/D/heavy omit peak finder.", epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_io_args(p)
    for flg, kw in (("--formula", dict(type=str, default=None, help="Small-molecule formula (e.g. 'C9 H11 N O3'); activates Mode A.")),
                    ("--smallmol", dict(action="store_true", help="Force small-molecule ab initio model building (Mode A).")),
                    ("--z", dict(type=float, default=0.0, help="Formula units per unit cell Z (0 = auto from cell volume).")),
                    ("--lsq", dict(type=int, default=0, help="Work-only coordinate + B_iso LSQ cycles in Mode A (default: 0).")),
                    ("--pdb", dict(type=str, default=None, help="Macromolecular PDB/mmCIF for work-only H/D/heavy omit analysis (Mode B).")),
                    ("--sigma", dict(type=float, default=2.0, help="Sigma threshold for covalent H / ^1H trough / D peaks (default: 2.0).")),
                    ("--heavy-sigma", dict(type=float, default=5.0, help="Sigma threshold for unmodeled heavy/solvent peaks (default: 5.0).")),
                    ("--cif-out", dict(type=str, default=None, help="Optional output mmCIF path (Mode A).")),
                    ("--ins-out", dict(type=str, default=None, help="Optional output SHELX .ins path with SFAC/NEUT cards (Mode A).")),
                    ("--json-out", dict(type=str, default=None, help="Optional JSON summary & peak/atom table path.")),
                    ("--csv-out", dict(type=str, default=None, help="Optional CSV table path."))):
        p.add_argument(flg, **kw)
    p.add_argument("--repair-cycles", type=int, choices=range(7), default=3, help="Work-only type exchanges and difference-Fourier site repairs (0 disables)")
    p.add_argument("-o", "--out", type=str, default="peaks.pdb", help="Output PDB path (default: peaks.pdb).")
    args = p.parse_args(argv)
    rad, devs = get_radiation(args), select_devices(args.device)
    data = load_reflections(args.hklin, radiation=rad, dmin=args.dmin, cell_vals=args.cell, sg_str=args.sg, ins_path=args.ins, free_col=args.free_col, free_val=args.free_val, hklf3=args.hklf3)
    use_sm = bool(args.formula or args.smallmol or (args.ins and not args.pdb and parse_shelx_ins(args.ins).get("formula")))
    res = _smallmol_mode(args, data, rad, devs[0]) if use_sm else _omit_or_map_mode(args, data, rad)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fj:
            json.dump(res, fj, indent=2, allow_nan=False)
    if args.csv_out:
        rows = res.get("atoms") or res.get("peaks") or []
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_out)), exist_ok=True)
        with open(args.csv_out, "w", newline="", encoding="utf-8") as fc:
            if rows:
                w = csv.DictWriter(fc, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
