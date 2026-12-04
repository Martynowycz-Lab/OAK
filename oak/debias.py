#!/usr/bin/env python3
"""oak-debias: 32-Box Symmetry-Invariant Composite-OMIT + SOI + Prime-and-Switch Phase-Bias Eliminator."""

from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import gemmi, numpy as np, torch
from oak.core import OakData, add_common_io_args, atomic_scattering_factor, calc_structure_factors, fft_r2c, get_radiation
from oak.core import ifft_c2r, load_reflections, optimal_grid_shape, select_devices, write_ccp4_map, write_phased_mtz

EXAMPLES = """Examples:
  oak-debias -e prok_nysbc_1p70A.mtz --pdb prok_nysbc_placed_1CSE_5falseTrp.pdb -o debiased.mtz --prune-out pruned.pdb --pxrd-out
  oak-debias -d crambin_neutron_4fc1.mtz --pdb partial_trace.pdb -o debiased_4fc1.mtz --export-pos-skel --map-out debiased_4fc1.ccp4
  oak-debias -x phased_in.mtz --use-mtz-phases -o debiased_xray.mtz
"""

def _polar(mag: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    return torch.complex(mag * torch.cos(phi), mag * torch.sin(phi))

def _sync(dev: torch.device) -> None:
    if dev.type == "cuda": torch.cuda.synchronize(dev)
    elif dev.type == "mps": torch.mps.synchronize()

def _aniso_and_pxrd_amplitudes(data: OakData, rad: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, q = data.work_mask, (np.array(data.cell.frac.mat, dtype=np.float64).T @ data.hkl.astype(np.float64).T).T
    X = np.column_stack([np.ones(len(q)), q[:, 0] ** 2 - q[:, 2] ** 2, q[:, 1] ** 2 - q[:, 2] ** 2, q[:, 0] * q[:, 1], q[:, 0] * q[:, 2], q[:, 1] * q[:, 2]])
    eb = np.maximum(data.e_pxrd if rad == "electron" else data.e_obs, 0.08).astype(np.float64) / np.sqrt(np.maximum(data.eps, 1.0))
    coef, *_ = np.linalg.lstsq(X[w], np.log(np.clip(eb[w] ** 2, 0.05, 16.0)), rcond=None)
    ac = np.exp(-0.5 * np.clip(X[:, 1:] @ coef[1:], -1.30, 1.30)).astype(np.float32)
    if rad == "electron":
        s2, comp = data.s2.astype(np.float64), (("C", 0.625), ("N", 0.173), ("O", 0.192), ("S", 0.010))
        fe2 = sum(wt * np.asarray(atomic_scattering_factor(el, s2, "electron"), dtype=np.float64) ** 2 for el, wt in comp)
        fx2 = sum(wt * np.asarray(atomic_scattering_factor(el, s2, "xray"), dtype=np.float64) ** 2 for el, wt in comp)
        rat = np.sqrt(np.maximum(fx2, 1e-12) / np.maximum(fe2, 1e-12)).astype(np.float32)
    else:
        rat = np.ones(len(data.fp), dtype=np.float32)
    return np.where(w, data.fp * ac, 0.0).astype(np.float32), np.where(w, data.fp * rat * ac, 0.0).astype(np.float32), np.where(w, data.sigfp * rat * ac, 0.0).astype(np.float32)


class CompositeOmitDeBiasRunner:
    """Space-group-general GPU/CPU 32-Box Voronoi Composite-OMIT + Shell-SigmaA SOI / Bipolar-Neutron Engine."""

    def __init__(self, data: OakData, rad: str, gshape: tuple[int, int, int], solvent: float, dext: float, dev: torch.device):
        self.data, self.rad, self.dev, self.cell, self.sg, self.ops = data, rad, dev, data.cell, data.sg, data.sg.operations()
        self.nx, self.ny, self.nz = gshape
        self.nz_half, self.n_vox = self.nz // 2 + 1, self.nx * self.ny * self.nz
        self.n_prot = int(round((1.0 - float(np.clip(solvent, 0.10, 0.75))) * self.n_vox))
        self.n_obs, self.n_shells = len(data.hkl), min(16, max(4, int(data.train_mask.sum()) // 320))
        hkl_np, all_idx = data.hkl.astype(np.int64), np.arange(self.n_obs, dtype=np.int64)
        eps, is_cen, cen_phi0 = np.zeros(self.n_obs, dtype=np.float32), np.zeros(self.n_obs, dtype=bool), np.zeros(self.n_obs, dtype=np.float32)
        lin_p, idx_p, conj_p, rot_p = [], [], [], []
        for op in self.ops:
            sz = np.array(op.float_seitz(), dtype=np.float64)
            h1, ps = np.rint(hkl_np @ sz[:3, :3]).astype(np.int64), 2.0 * math.pi * (hkl_np @ sz[:3, 3])
            eps += np.all(h1 == hkl_np, axis=1).astype(np.float32)
            neg = (~is_cen) & np.all(h1 == -hkl_np, axis=1)
            if np.any(neg): is_cen[neg], cen_phi0[neg] = True, (-0.5 * ps[neg]).astype(np.float32)
            cps = np.cos(ps) + 1j * np.sin(ps)
            for hu, tc, rf in ((h1, True, np.conj(cps)), (-h1, False, cps)):
                v = (hu[:, 2] >= 0) & (hu[:, 2] < self.nz_half) & (np.abs(hu[:, 0]) < self.nx // 2) & (np.abs(hu[:, 1]) < self.ny // 2)
                if np.any(v):
                    hv = hu[v]
                    lin = ((hv[:, 0] % self.nx) * self.ny + (hv[:, 1] % self.ny)) * self.nz_half + hv[:, 2]
                    lin_p.append(lin); idx_p.append(all_idx[v]); conj_p.append(np.full(len(lin), tc, dtype=bool)); rot_p.append(rf[v].astype(np.complex64))
        all_lin = np.concatenate(lin_p); _, ui = np.unique(all_lin, return_index=True)
        self.scat_lin, self.scat_idx = torch.from_numpy(all_lin[ui]).to(dev), torch.from_numpy(np.concatenate(idx_p)[ui]).to(dev)
        self.scat_conj, self.scat_rot = torch.from_numpy(np.concatenate(conj_p)[ui]).to(dev), torch.from_numpy(np.concatenate(rot_p)[ui]).to(dev)
        pl = hkl_np[:, 2] >= 0
        gx, gy, gz = np.where(pl, hkl_np[:, 0] % self.nx, (-hkl_np[:, 0]) % self.nx), np.where(pl, hkl_np[:, 1] % self.ny, (-hkl_np[:, 1]) % self.ny), np.abs(hkl_np[:, 2])
        self.gath_lin, self.gath_conj = torch.from_numpy(((gx * self.ny + gy) * self.nz_half + gz).astype(np.int64)).to(dev), torch.from_numpy(pl).to(dev)
        self.eps_t, self.is_cen_t, self.cen_phi0_t = torch.from_numpy(np.maximum(eps, 1.0)).to(dev), torch.from_numpy(is_cen).to(dev), torch.from_numpy(cen_phi0).to(dev)
        self.work_t, self.train_t, self.wval_t, self.s2_t = torch.from_numpy(data.work_mask).to(dev), torch.from_numpy(data.train_mask).to(dev), torch.from_numpy(data.wval_mask).to(dev), torch.from_numpy(data.s2).to(dev)
        edges = np.quantile(data.s2[data.work_mask], np.linspace(0.0, 1.0, self.n_shells + 1)); edges[0], edges[-1] = -1.0, float(np.max(data.s2)) + 1.0
        sh_idx = np.clip(np.searchsorted(edges, data.s2, side="right") - 1, 0, self.n_shells - 1)
        self.shell_t, sh_mat = torch.from_numpy(sh_idx.astype(np.int64)).to(dev), np.zeros((self.n_obs, self.n_shells), dtype=np.float32)
        sh_mat[np.arange(self.n_obs), sh_idx] = data.train_mask.astype(np.float32)
        self.shell_mat_t, self.shell_den_t = torch.from_numpy(sh_mat).to(dev), torch.from_numpy(np.maximum(sh_mat.sum(axis=0), 1.0)).to(dev)
        hx, hy, hz = torch.fft.fftfreq(self.nx, d=1.0 / self.nx, device=dev), torch.fft.fftfreq(self.ny, d=1.0 / self.ny, device=dev), torch.arange(self.nz_half, device=dev, dtype=torch.float32)
        b_t = torch.tensor(np.array(self.cell.frac.mat, dtype=np.float32).T, device=dev)
        s_mag = torch.sqrt(torch.sum(torch.einsum("ab,bijk->aijk", b_t, torch.stack(torch.meshgrid(hx, hy, hz, indexing="ij"), dim=0)) ** 2, dim=0))
        s2_g = 0.25 * (s_mag ** 2)
        _j0 = lambda r_a, dp=0.5: torch.where((2.0 * math.pi * r_a) * s_mag < 1e-5, torch.ones_like(s_mag), torch.sin((2.0 * math.pi * r_a) * s_mag) / ((2.0 * math.pi * r_a) * s_mag).clamp_min(1e-5)) * torch.exp(-dp * s2_g)
        self.solv_kern, self.k142, self.k242 = torch.exp(-2.0 * (math.pi ** 2) * (2.85 ** 2) * (s_mag ** 2)), _j0(1.42), _j0(2.42)
        if rad == "neutron": self.k105, self.k045 = _j0(1.05, 0.25), _j0(0.45, 0.25)
        obs_orb = torch.zeros(self.nx * self.ny * self.nz_half, dtype=torch.bool, device=dev); obs_orb[self.scat_lin] = True
        unobs, d_grid = (~obs_orb.view(self.nx, self.ny, self.nz_half)) & (s_mag > 1e-5), 1.0 / s_mag.clamp_min(1e-5)
        self.wedge_g, self.fl_g = unobs & (d_grid >= data.d_min - 1e-5), unobs & (d_grid < data.d_min - 1e-5) & (d_grid >= dext)
        self.fl_damp_g = torch.exp(-1.5 * torch.clamp_min(s2_g - 1.0 / (4.0 * (data.d_min ** 2)), 0.0))
        z_u = torch.randn(max(self.n_vox, 65536), generator=torch.Generator().manual_seed(20261117))
        rp = z_u + float(np.clip(0.58 - 0.10 * (data.d_min - 1.20), 0.28, 0.68)) * (z_u ** 2 - 1.0)
        self.prot_q = torch.sort((rp - rp.mean()) / rp.std().clamp_min(1e-6))[0][torch.linspace(0, len(rp) - 1, self.n_prot).long()].to(dev)

    def gather_obs(self, g_spec: torch.Tensor) -> torch.Tensor:
        p = g_spec.reshape(g_spec.shape[0], -1)[:, self.gath_lin]
        return torch.where(self.gath_conj[None, :], torch.conj(p), p)

    def synth_map(self, f_obs_b: torch.Tensor, g_src: torch.Tensor | None = None, w_wedge: float = 0.0, w_fl: float = 0.0) -> torch.Tensor:
        bsz = f_obs_b.shape[0]
        if g_src is not None and (w_wedge > 0.0 or w_fl > 0.0):
            scale = (torch.abs(f_obs_b[:, self.train_t]).mean(dim=1).clamp_min(1e-6) / torch.abs(self.gather_obs(g_src)[:, self.train_t]).mean(dim=1).clamp_min(1e-6)).view(bsz, 1, 1, 1)
            gf = (g_src * scale * torch.where(self.wedge_g, w_wedge, torch.where(self.fl_g, w_fl * self.fl_damp_g, 0.0))[None, ...]).reshape(bsz, -1)
        else:
            gf = torch.zeros((bsz, self.nx * self.ny * self.nz_half), dtype=torch.complex64, device=self.dev)
        vals = f_obs_b[:, self.scat_idx]
        gf[:, self.scat_lin] = torch.where(self.scat_conj[None, :], torch.conj(vals), vals) * self.scat_rot[None, :]
        return ifft_c2r(gf.view(bsz, self.nx, self.ny, self.nz_half), (self.nx, self.ny, self.nz))

    def norm_ec(self, fc_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        i_n = (torch.abs(fc_b) ** 2) / self.eps_t[None, :]
        ec = torch.sqrt(i_n / ((i_n @ self.shell_mat_t) / self.shell_den_t[None, :]).clamp_min(1e-12)[:, self.shell_t]).clamp(0.0, 6.5)
        phi = torch.atan2(fc_b.imag, fc_b.real)
        pc = torch.where(torch.cos(phi - self.cen_phi0_t[None, :]) >= 0.0, self.cen_phi0_t[None, :], self.cen_phi0_t[None, :] + math.pi)
        return ec, torch.where(self.is_cen_t[None, :], torch.atan2(torch.sin(pc), torch.cos(pc)), phi)

    def corr(self, ec_b: torch.Tensor, mask: torch.Tensor, eo_t: torch.Tensor) -> torch.Tensor:
        x, y = eo_t[mask][None, :], ec_b[:, mask]
        vx, vy = x - x.mean(dim=1, keepdim=True), y - y.mean(dim=1, keepdim=True)
        return (vx * vy).sum(dim=1) / torch.sqrt((vx * vx).sum(dim=1) * (vy * vy).sum(dim=1) + 1e-12)

    def shell_sigma_a(self, ec_b: torch.Tensor, eo_t: torch.Tensor, lo: float = 0.08, hi: float = 0.90) -> torch.Tensor:
        eo2, ec2 = eo_t[None, :] ** 2, ec_b ** 2
        m_eo, m_ec = (eo2 @ self.shell_mat_t) / self.shell_den_t[None, :], (ec2 @ self.shell_mat_t) / self.shell_den_t[None, :]
        cov = ((eo2 * ec2) @ self.shell_mat_t) / self.shell_den_t[None, :] - m_eo * m_ec
        vo, vc = ((eo2 ** 2) @ self.shell_mat_t) / self.shell_den_t[None, :] - m_eo ** 2, ((ec2 ** 2) @ self.shell_mat_t) / self.shell_den_t[None, :] - m_ec ** 2
        sa = torch.sqrt((cov / torch.sqrt(vo.clamp_min(1e-8) * vc.clamp_min(1e-8))).clamp(lo ** 2, 0.85)).clamp(lo, hi)
        if self.n_shells >= 3:
            sa = torch.cat([0.7 * sa[:, :1] + 0.3 * sa[:, 1:2], 0.25 * sa[:, :-2] + 0.5 * sa[:, 1:-1] + 0.25 * sa[:, 2:], 0.3 * sa[:, -2:-1] + 0.7 * sa[:, -1:]], dim=1)
        g_sa = (0.18 + 0.85 * self.corr(ec_b, self.train_t, eo_t).clamp_min(0.0)).clamp(lo, hi)[:, None]
        return (0.72 * sa[:, self.shell_t] + 0.28 * g_sa).clamp(lo, hi)

    def sim_w(self, eo_t: torch.Tensor, ec_b: torch.Tensor, sa_ref: torch.Tensor) -> torch.Tensor:
        s = (sa_ref[:, None] if sa_ref.ndim == 1 else sa_ref).clamp(0.06, 0.93)
        ax = ((2.0 * s / (1.0 - s * s).clamp_min(1e-4)) * eo_t[None, :] * ec_b).clamp_min(0.0)
        wa = torch.where(ax < 6.0, ax * (ax * (ax + 4.5) + 8.0) / (ax * (ax * (ax + 5.0) + 12.0) + 16.0), 1.0 - 0.5 / ax.clamp_min(1.0))
        return torch.where(self.is_cen_t[None, :], torch.tanh(0.5 * ax), wa)

    def build_voronoi_masks(self, n_boxes: int, collar_A: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        orth_T = torch.tensor(np.array(self.cell.orth.mat, dtype=np.float32).T, device=self.dev)
        rot_t = torch.tensor(np.stack([np.array(op.float_seitz(), dtype=np.float32)[:3, :3] for op in self.ops]), device=self.dev)
        trn_t = torch.tensor(np.stack([np.array(op.float_seitz(), dtype=np.float32)[:3, 3] for op in self.ops]), device=self.dev)
        st = 2 if self.n_vox >= 350_000 else 1
        cc = torch.stack([t.reshape(-1) for t in torch.meshgrid(*[(torch.arange(0, n, st, device=self.dev, dtype=torch.float32) / float(n)) for n in (self.nx, self.ny, self.nz)], indexing="ij")], dim=-1)
        orb_c = torch.remainder(torch.einsum("gab,nb->gna", rot_t, cc) + trn_t[:, None, :], 1.0)
        _cd = lambda pt: torch.sqrt(torch.amin(torch.sum((((orb_c - pt[None, None, :]) - torch.round(orb_c - pt[None, None, :])) @ orth_T) ** 2, dim=-1), dim=0))
        ctrs = [cc[int(np.random.default_rng(20260702).integers(0, len(cc)))]]; md = _cd(ctrs[0])
        for _ in range(1, n_boxes): ctrs.append(cc[int(torch.argmax(md).item())]); md = torch.minimum(md, _cd(ctrs[-1]))
        ctrs_t = torch.stack(ctrs, dim=0)
        fc = torch.stack([t.reshape(-1) for t in torch.meshgrid(*[(torch.arange(n, device=self.dev, dtype=torch.float32) / float(n)) for n in (self.nx, self.ny, self.nz)], indexing="ij")], dim=-1)
        d_mat, step = torch.empty((n_boxes, len(fc)), dtype=torch.float32, device=self.dev), (65536 if self.dev.type == "cuda" else 24576)
        for s0 in range(0, len(fc), step):
            df = torch.remainder(torch.einsum("gab,nb->gna", rot_t, fc[s0 : s0 + step]) + trn_t[:, None, :], 1.0)[None, ...] - ctrs_t[:, None, None, :]
            d_mat[:, s0 : s0 + step] = torch.sqrt(torch.amin(torch.sum(((df - torch.round(df)) @ orth_T) ** 2, dim=-1), dim=1))
        t2v, t2i = torch.topk(d_mat, k=2, dim=0, largest=False, sorted=True)
        d_oth = torch.where(t2i[0:1, :] == torch.arange(n_boxes, device=self.dev)[:, None], t2v[1:2, :], t2v[0:1, :])
        s_in = 0.5 * (d_oth - d_mat)
        gc = float(min(collar_A, 0.34 * float(torch.median(d_oth[torch.arange(n_boxes, device=self.dev), torch.argmin(d_mat, dim=1)]).item()), max(0.9, -float(torch.quantile(s_in[0, ::8], 0.16).item()) + 1.8)))
        store = self.dev if (self.dev.type == "cuda" and n_boxes * self.n_vox * 4 <= 1_100_000_000) else torch.device("cpu")
        wr, shp = torch.sigmoid((s_in + 0.30) / 0.20), (n_boxes, self.nx, self.ny, self.nz)
        return torch.sigmoid(-(s_in + gc) / 0.25).view(shp).to(store), torch.sigmoid(-(s_in + gc + 1.20) / 0.35).view(shp).to(store), (wr / wr.sum(dim=0, keepdim=True).clamp_min(1e-12)).view(shp).to(store), gc

    def modify_density(self, rho_b: torch.Tensor, q_prot: torch.Tensor, cyc: int) -> torch.Tensor:
        bsz, shp = rho_b.shape[0], (self.nx, self.ny, self.nz)
        r0 = rho_b - rho_b.mean(dim=(-3, -2, -1), keepdim=True)
        sig = r0.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-7)
        if self.rad == "neutron":
            flat, cn = r0.reshape(bsz, -1), float(min(max((cyc // 6) + 2, 2), 5))
            rp = torch.clamp(torch.minimum(r0, torch.minimum(cn * 3.0 * sig, 0.82 * flat.max(dim=1).values.clamp_min(1e-5).view(bsz, 1, 1, 1))), min=0.0)
            rho_p, gp = rp * torch.tanh(0.145 * (rp / sig) * torch.sqrt(rp / sig + 1e-8)), fft_r2c(rp * torch.tanh(0.145 * (rp / sig) * torch.sqrt(rp / sig + 1e-8)))
            s1, s2 = ifft_c2r(gp * self.k142[None, ...], shp), ifft_c2r(gp * self.k242[None, ...], shp)
            sc = (0.62 * (s1 / s1.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6)) + 0.38 * (s2 / s2.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6))).clamp(0.0, 4.0)
            rn = torch.clamp(torch.minimum(-r0, torch.minimum(cn * 2.1 * sig, 0.68 * (-flat.min(dim=1).values).clamp_min(1e-5).view(bsz, 1, 1, 1))), min=0.0)
            rho_n, pf = -0.86 * rn * torch.tanh(0.150 * (rn / sig) * torch.sqrt(rn / sig + 1e-8)), fft_r2c(torch.clamp(r0 - 1.75 * sig, min=0.0) ** 2)
            s105, s045 = ifft_c2r(pf * self.k105[None, ...], shp).clamp_min(0.0), ifft_c2r(pf * self.k045[None, ...], shp).clamp_min(0.0)
            q90 = torch.quantile(s105.reshape(bsz, -1)[:, ::16], 0.90, dim=1).view(bsz, 1, 1, 1).clamp_min(1e-8)
            q97 = torch.quantile(s045.reshape(bsz, -1)[:, ::16], 0.97, dim=1).view(bsz, 1, 1, 1).clamp_min(1e-8)
            out = rho_p * (1.0 + 0.22 * torch.tanh(0.5 * sc)) + rho_n * torch.sigmoid(5.0 * (s105 / q90 - 0.30)) * (1.0 - torch.sigmoid(5.0 * (s045 / q97 - 0.85)))
            return out - out.mean(dim=(-3, -2, -1), keepdim=True)
        z, zk = r0 / sig, fft_r2c((r0 / sig).clamp_min(-0.25))
        s1, s2 = ifft_c2r(zk * self.k142[None, ...], shp), ifft_c2r(zk * self.k242[None, ...], shp)
        sc = 0.58 * (s1 / s1.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6)) + 0.42 * (s2 / s2.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6))
        ws, wh = float(np.clip(0.26 - 0.08 * max(0.0, self.data.d_min - 1.40), 0.14, 0.28)), float(np.clip(0.50 + 0.08 * max(0.0, self.data.d_min - 1.35), 0.45, 0.62))
        _, pidx = torch.topk(ifft_c2r(fft_r2c(z ** 2) * self.solv_kern[None, ...], shp).reshape(bsz, -1), self.n_prot, dim=1, largest=True, sorted=False)
        zf, zp = z.reshape(bsz, -1), torch.gather((z * ((1.0 - ws) + ws * torch.sigmoid(1.30 * (sc + 0.20)))).reshape(bsz, -1), 1, pidx)
        hm = torch.empty_like(zp); hm.scatter_(1, torch.argsort(zp, dim=1), q_prot[None, :].expand(bsz, -1))
        pm = torch.zeros((bsz, self.n_vox), dtype=torch.bool, device=self.dev); pm.scatter_(1, pidx, True)
        sf = (~pm).to(torch.float32)
        sm = ((zf * sf).sum(dim=1, keepdim=True) / sf.sum(dim=1, keepdim=True).clamp_min(1.0)).clamp(-0.55, -0.05)
        out = sm - (0.28 if cyc <= 5 else 0.12) * (zf - sm); out.scatter_(1, pidx, wh * hm + (1.0 - wh) * zp)
        return out.view(bsz, *shp)


def prune_model_on_omit(pdb_in: str, pdb_out: str, rho_omit: np.ndarray, rho_deb: np.ndarray, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, mc_min: float, sc_min: float, dist_min: float) -> dict[str, int]:
    go, gd = gemmi.FloatGrid(*rho_omit.shape), gemmi.FloatGrid(*rho_deb.shape)
    for g, arr in ((go, rho_omit), (gd, rho_deb)):
        g.set_unit_cell(cell); g.spacegroup = sg; np.copyto(np.array(g, copy=False), ((arr - arr.mean()) / max(float(arr.std()), 1e-8)).astype(np.float32))
    st, out, mod = gemmi.read_structure(pdb_in), gemmi.Structure(), gemmi.Model("1")
    out.cell, out.spacegroup_hm, prox = cell, sg.hm, {"N", "CA", "C", "O", "CB", "CG", "CG1", "CG2", "OG", "OG1", "SG"}
    n_in = n_kept = n_trim = 0
    for ch in st[0]:
        cn = gemmi.Chain(ch.name)
        for r in ch:
            if r.name in ("HOH", "DOD", "WAT"): continue
            mc = [0.65 * go.interpolate_value(r[a][0].pos) + 0.35 * gd.interpolate_value(r[a][0].pos) for a in ("N", "CA", "C") if a in r]
            if len(mc) < 3: continue
            n_in += 1
            if float(np.mean(mc)) < mc_min: continue
            rc = gemmi.Residue(); rc.name, rc.seqid, rc.het_flag = r.name, r.seqid, "A"
            sc_at = [a for a in r if a.element.name not in ("H", "D") and a.name not in ("N", "CA", "C", "O", "CB")]
            ds_at, sc_ok = [a for a in sc_at if a.name not in prox], True
            if sc_at:
                sz = float(np.mean([go.interpolate_value(a.pos) for a in sc_at]))
                if sz < sc_min or (ds_at and float(np.mean([go.interpolate_value(a.pos) for a in ds_at])) < dist_min):
                    sc_ok, rc.name = False, ("ALA" if "CB" in r else "GLY"); n_trim += 1
            for a in r:
                if a.element.name not in ("H", "D") and (sc_ok or a.name in ("N", "CA", "C", "O", "CB")): rc.add_atom(a.clone())
            cn.add_residue(rc); n_kept += 1
        if len(cn) > 0: mod.add_chain(cn)
    out.add_model(mod); Path(pdb_out).parent.mkdir(parents=True, exist_ok=True); out.write_minimal_pdb(str(pdb_out))
    return {"residues_in": n_in, "residues_kept": n_kept, "residues_excised": n_in - n_kept, "sidechains_pruned_to_ala": n_trim}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="oak-debias", description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_io_args(p)
    p.add_argument("-o", "--out", type=str, default="debiased.mtz", help="Output zero-leak phased MTZ path (default: debiased.mtz)")
    for flg, tp, df, hp in (
        ("--pdb", str, None, "Placed PDB/CIF model to de-bias (or omit to use phases in hklin)"),
        ("--boxes", int, 32, "Symmetry-orbit-invariant Voronoi omit boxes (default: 32)"),
        ("--collar", float, 2.8, "Guard collar width in A around each Voronoi box (default: 2.8)"),
        ("--solvent", float, 0.40, "Bulk solvent fraction in [0.10, 0.75] (default: 0.40)"),
        ("--cycles", int, 8, "Dual-space density-modification cycles per omit box (default: 8)"),
        ("--switch-cycles", int, 6, "Model-free Prime-and-Switch polish cycles (default: 6)"),
        ("--chunk-size", int, None, "Optional GPU batch chunk size across Voronoi boxes"),
        ("--map-out", str, None, "Optional output CCP4 density map path"),
        ("--prune-out", str, None, "Optional output PDB with phantom sidechains/loops pruned on rho_omit"),
        ("--mc-sigma", float, 0.45, "Mainchain omit sigma cutoff for --prune-out (default: 0.45)"),
        ("--sc-sigma", float, 0.55, "Sidechain omit sigma cutoff for --prune-out (default: 0.55)"),
        ("--distal-sigma", float, 1.10, "Distal sidechain omit sigma cutoff for --prune-out (default: 1.10)"),
        ("--json-out", str, None, "Optional JSON metrics summary path"),
    ):
        p.add_argument(flg, type=tp, default=df, help=hp)
    for flg, hp in (
        ("--use-mtz-phases", "Seed directly from PHIOUT/PHWT/PHIC in hklin instead of --pdb"),
        ("--no-free-lunch", "Disable adiabatic Free-Lunch extension beyond d_min"),
        ("--pxrd-out", "Add anisotropy-leveled FP_PXRD, SIGFP_PXRD columns in -e mode"),
        ("--export-pos-skel", "Add positive nuclear skeleton FP_POS, SIGFP_POS in -d mode"),
    ):
        p.add_argument(flg, action="store_true", help=hp)
    return p


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rad, dev, t0 = get_radiation(args), select_devices(args.device)[0], time.perf_counter()
    data = load_reflections(args.hklin, rad, dmin=args.dmin, cell_vals=args.cell, sg_str=args.sg, ins_path=args.ins, free_col=args.free_col, free_val=args.free_val, hklf3=args.hklf3)
    use_fl, dext = (not args.no_free_lunch), (max(0.80 * data.d_min, data.d_min - 0.20) if not args.no_free_lunch else data.d_min)
    gshape = tuple(min(int(x), 300) for x in optimal_grid_shape(data.cell, data.sg, data.d_min, grid_factor=3.8 if rad == "neutron" else 2.95))
    eng = CompositeOmitDeBiasRunner(data, rad, gshape, 0.22 if (rad == "neutron" and abs(args.solvent - 0.40) < 1e-6) else args.solvent, dext, dev)
    fp_iso, fp_px, sig_px = _aniso_and_pxrd_amplitudes(data, rad)
    eo_ref = torch.from_numpy(data.e_pxrd if rad == "electron" else data.e_obs).to(dev) / torch.sqrt(eng.eps_t)
    w_eval = eng.wval_t & (eo_ref > 0.25)
    if rad == "neutron": f_targ = eo_ref
    elif rad == "electron":
        lw, fn = torch.exp(-2.0 * eng.s2_t), torch.from_numpy(np.where(data.work_mask, data.fp / max(float(data.fp[data.work_mask].mean()), 1e-6), 0.0).astype(np.float32)).to(dev)
        f_targ = lw * fn + (1.0 - lw) * torch.from_numpy((fp_px / max(float(fp_px[data.work_mask].mean()), 1e-6)).astype(np.float32)).to(dev)
    else: f_targ = torch.from_numpy((fp_iso / max(float(fp_iso[data.work_mask].mean()), 1e-6)).astype(np.float32)).to(dev)
    sh_fscale = ((f_targ @ eng.shell_mat_t) / eng.shell_den_t)[eng.shell_t] if rad != "neutron" else torch.ones_like(f_targ)

    _sync(dev); t_gpu0 = time.perf_counter()
    if args.pdb and not args.use_mtz_phases:
        ec0, phi0_b = eng.norm_ec(torch.from_numpy(calc_structure_factors(args.pdb, data, radiation=rad).astype(np.complex64)).to(dev)[None, :])
        sa0_sh = eng.shell_sigma_a(ec0, eo_ref, lo=0.06, hi=0.90)
        fom0, phi0, cc_init = eng.sim_w(eo_ref, ec0, sa0_sh)[0], phi0_b[0], float(eng.corr(ec0, w_eval, eo_ref)[0].item())
        if float(sa0_sh.max().item()) < 0.12: print("[oak-debias] WARNING: Low-res shell SigmaA < 0.12 — ensure --pdb is placed in the crystal unit cell.")
    elif data.input_phases_deg is not None:
        phi0 = torch.from_numpy(np.deg2rad(data.input_phases_deg).astype(np.float32)).to(dev)
        fom0, cc_init = torch.from_numpy((data.input_fom if data.input_fom is not None else np.full(eng.n_obs, 0.65)).astype(np.float32)).to(dev).clamp(0.05, 0.98), 0.0
    else:
        raise SystemExit("oak-debias requires either --pdb <placed_model.pdb> or input phase columns in hklin (--use-mtz-phases).")
    f_seed = torch.zeros((1, eng.n_obs), dtype=torch.complex64, device=dev); f_seed[0, eng.train_t] = _polar((fom0 * f_targ)[eng.train_t], phi0[eng.train_t])
    rho_init = eng.synth_map(f_seed)[0]; rho_init = (rho_init - rho_init.mean()) / rho_init.std().clamp_min(1e-8)
    _, pi0 = torch.topk(ifft_c2r(fft_r2c(rho_init[None, ...] ** 2) * eng.solv_kern[None, ...], gshape).view(-1), eng.n_prot)
    pm0 = torch.zeros(eng.n_vox, dtype=torch.bool, device=dev); pm0[pi0] = True
    q_prot = float(rho_init.view(-1)[pm0].mean().item()) + float(rho_init.view(-1)[pm0].std().clamp_min(0.4).item()) * eng.prot_q
    if args.pdb is None or args.use_mtz_phases:
        cc_init = float(eng.corr(eng.norm_ec(eng.gather_obs(fft_r2c(eng.modify_density(rho_init[None, ...], q_prot, 1))))[0], w_eval, eo_ref)[0].item())
    s_bg = 0.0 if rad == "neutron" else float(rho_init.view(-1)[~pm0].mean().clamp(-0.45, -0.05).item())
    keep_s, far_s, stitch_s, gc_eff = eng.build_voronoi_masks(args.boxes, min(args.collar, 2.4) if rad == "neutron" else args.collar)
    pou_err = float(torch.max(torch.abs(stitch_s.sum(dim=0) - 1.0)).item())
    chunk = args.chunk_size or ((32 if eng.n_vox <= 2_200_000 else (16 if eng.n_vox <= 4_200_000 else 8)) if dev.type == "cuda" else 8)
    rho_omit, phasor_sum = torch.zeros(gshape, dtype=torch.float32, device=dev), torch.zeros(eng.n_obs, dtype=torch.complex64, device=dev)
    for sb in range(0, args.boxes, chunk):
        eb = min(args.boxes, sb + chunk)
        km, fm, sw = keep_s[sb:eb].to(dev), far_s[sb:eb].to(dev), stitch_s[sb:eb].to(dev)
        rb = km * rho_init[None, ...] + (1.0 - km) * s_bg
        for cyc in range(1, args.cycles + 1):
            gs = fft_r2c(eng.modify_density(rb, q_prot, cyc) if rad == "neutron" else rb)
            ec_b, phi_b = eng.norm_ec(eng.gather_obs(gs))
            sa_b = eng.shell_sigma_a(ec_b, eo_ref, lo=0.15, hi=0.90)
            mb = eng.sim_w(eo_ref, ec_b, sa_b)
            amp_o = torch.clamp_min(2.0 * mb * f_targ[None, :] - sa_b * (ec_b * sh_fscale[None, :]), 0.05 * mb * f_targ[None, :])
            fin = torch.zeros((eb - sb, eng.n_obs), dtype=torch.complex64, device=dev); fin[:, eng.train_t] = _polar(amp_o[:, eng.train_t], phi_b[:, eng.train_t])
            ww = 0.25 if (rad == "neutron" and cyc >= max(args.cycles - 2, 1)) else (0.45 if rad != "neutron" else 0.0)
            rr = eng.synth_map(fin, gs, w_wedge=ww, w_fl=0.20 if (use_fl and cyc >= 3 and float(sa_b.mean().item()) >= 0.28) else 0.0)
            rr = (rr - rr.mean(dim=(-3, -2, -1), keepdim=True)) / rr.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8)
            if cyc < args.cycles:
                lk = 0.50 if rad == "neutron" else 0.40
                rb = (1.0 - lk * fm) * rr + (lk * fm) * rho_init[None, :]
                if rad != "neutron": rb = eng.modify_density(rb, q_prot, cyc)
            else:
                rb = rr; _, pf = eng.norm_ec(eng.gather_obs(fft_r2c(eng.modify_density(rb, q_prot, cyc))))
                phasor_sum = phasor_sum + torch.sum(_polar(torch.ones_like(pf), pf), dim=0)
        rho_omit = rho_omit + torch.sum(sw * rb, dim=0)

    rho_omit = (rho_omit - rho_omit.mean()) / rho_omit.std().clamp_min(1e-8)
    ec_om, phi_om = eng.norm_ec(eng.gather_obs(fft_r2c(eng.modify_density(rho_omit[None, ...], q_prot, args.cycles))))
    m_cons = (torch.abs(phasor_sum) / float(args.boxes)).clamp(0.05, 0.99)
    sa_p = eng.shell_sigma_a(ec_om, eo_ref, lo=0.22, hi=0.88)
    x_om = ((2.0 * sa_p / (1.0 - sa_p ** 2).clamp_min(0.10)) * eo_ref[None, :] * ec_om * m_cons[None, :]).clamp(0.0, 14.0)
    hla_o, hlb_o = x_om * torch.cos(phi_om), x_om * torch.sin(phi_om)
    rb_ps, phic, fomc, xc = rho_omit[None, ...].clone(), phi_om.clone(), (m_cons[None, :] * 0.75).clamp(0.05, 0.95), x_om.clone()
    for cps in range(1, max(args.switch_cycles, 1) + 1):
        gs_ps = fft_r2c(eng.modify_density(rb_ps, q_prot, cps + 4))
        ec_d, phi_d = eng.norm_ec(eng.gather_obs(gs_ps))
        sa_d = eng.shell_sigma_a(ec_d, eo_ref, lo=0.20, hi=0.88)
        xd = ((2.0 * sa_d / (1.0 - sa_d ** 2).clamp_min(0.10)) * eo_ref[None, :] * ec_d).clamp(0.0, 12.0)
        ac, bc = hla_o + 0.60 * xd * torch.cos(phi_d), hlb_o + 0.60 * xd * torch.sin(phi_d)
        xc, phic = torch.sqrt(ac ** 2 + bc ** 2).clamp(0.0, 18.0), torch.atan2(bc, ac)
        pc = torch.where(torch.cos(phic - eng.cen_phi0_t[None, :]) >= 0.0, eng.cen_phi0_t[None, :], eng.cen_phi0_t[None, :] + math.pi)
        phic = torch.where(eng.is_cen_t[None, :], torch.atan2(torch.sin(pc), torch.cos(pc)), phic)
        fomc = torch.where(eng.is_cen_t[None, :], torch.tanh(0.5 * xc), xc * (xc * (xc + 4.5) + 8.0) / (xc * (xc * (xc + 5.0) + 12.0) + 16.0)).clamp(0.02, 0.98)
        amp_p = torch.clamp_min(1.65 * fomc * f_targ[None, :] - 0.65 * sa_d * (ec_d * sh_fscale[None, :]), 0.10 * fomc * f_targ[None, :])
        fin_p = torch.zeros((1, eng.n_obs), dtype=torch.complex64, device=dev); fin_p[:, eng.train_t] = _polar(amp_p[:, eng.train_t], phic[:, eng.train_t])
        rb_ps = eng.synth_map(fin_p, gs_ps, w_wedge=0.35 if rad == "neutron" else 0.45, w_fl=0.18 if use_fl else 0.0)
        rb_ps = (rb_ps - rb_ps.mean()) / rb_ps.std().clamp_min(1e-8)

    gs_fin = fft_r2c(eng.modify_density(rb_ps, q_prot, args.switch_cycles + 5))
    ec_fin, _ = eng.norm_ec(eng.gather_obs(gs_fin))
    wval_cc = float(eng.corr(ec_fin, w_eval, eo_ref)[0].item())
    fw_vec = torch.zeros((1, eng.n_obs), dtype=torch.complex64, device=dev); fw_vec[0, eng.work_t] = _polar((fomc[0] * f_targ)[eng.work_t], phic[0, eng.work_t])
    rho_deb = eng.synth_map(fw_vec, gs_fin, w_wedge=0.35 if rad == "neutron" else 0.45, w_fl=0.0)[0]
    rho_deb = (rho_deb - rho_deb.mean()) / rho_deb.std().clamp_min(1e-8)
    _sync(dev); gpu_s = time.perf_counter() - t_gpu0

    wm, phi_rad = data.work_mask, np.where(data.work_mask, phic[0].cpu().numpy(), 0.0)
    phi_deg, fom_np = np.where(wm, np.rad2deg(phi_rad) % 360.0, 0.0).astype(np.float32), np.where(wm, fomc[0].cpu().numpy(), 0.0).astype(np.float32)
    ec_np, fo_w = ec_fin[0].cpu().numpy(), np.where(wm, data.fp, 0.0)
    k_sc = float(np.sum(fo_w[wm] * ec_np[wm]) / max(float(np.sum(ec_np[wm] ** 2)), 1e-8))
    fc_amp, sa_fin = np.where(wm, k_sc * ec_np, 0.0), float(np.clip(0.32 + 0.75 * max(wval_cc, 0.05), 0.30, 0.90))
    raw_2mfo, raw_del = 2.0 * fom_np * fo_w - sa_fin * fc_amp, fom_np * fo_w - sa_fin * fc_amp
    phi_eff = np.where(wm, np.where(raw_2mfo >= 0.0, phi_deg, (phi_deg + 180.0) % 360.0), 0.0).astype(np.float32)
    fwt, delfwt = np.where(wm, np.abs(raw_2mfo), 0.0).astype(np.float32), np.where(wm, np.abs(raw_del), 0.0).astype(np.float32)
    phdelwt, xv = np.where(wm, np.where(raw_del >= 0.0, phi_deg, (phi_deg + 180.0) % 360.0), 0.0).astype(np.float32), np.where(wm, xc[0].cpu().numpy(), 0.0)
    extra: dict[str, tuple[str, np.ndarray]] = {"HLA": ("A", (xv * np.cos(phi_rad)).astype(np.float32)), "HLB": ("A", (xv * np.sin(phi_rad)).astype(np.float32)), "HLC": ("A", np.zeros(eng.n_obs, dtype=np.float32)), "HLD": ("A", np.zeros(eng.n_obs, dtype=np.float32))}
    if args.pxrd_out and rad == "electron": extra["FP_PXRD"], extra["SIGFP_PXRD"] = ("F", fp_px), ("Q", sig_px)
    if args.export_pos_skel and rad == "neutron":
        ec_pos, _ = eng.norm_ec(eng.gather_obs(fft_r2c(torch.clamp(rho_deb[None, ...], min=0.0))))
        fp_pos = np.where(wm, 0.55 * fo_w + 0.45 * k_sc * ec_pos[0].cpu().numpy(), 0.0).astype(np.float32)
        extra["FP_POS"], extra["SIGFP_POS"] = ("F", fp_pos), ("Q", np.where(wm, np.maximum(data.sigfp, 0.05 * fp_pos), 0.0).astype(np.float32))

    write_phased_mtz(args.out, data, phi_deg, fom_np, phwt=phi_eff, fwt=fwt, delfwt=delfwt, phdelwt=phdelwt, extra_cols=extra)
    rho_om_np, rho_db_np = rho_omit.cpu().numpy(), rho_deb.cpu().numpy()
    if args.map_out: write_ccp4_map(args.map_out, rho_db_np, data.cell, data.sg)
    prune_stats = prune_model_on_omit(args.pdb, args.prune_out, rho_om_np, rho_db_np, data.cell, data.sg, args.mc_sigma, args.sc_sigma, args.distal_sigma) if (args.prune_out and args.pdb) else None
    summary = {"radiation": rad, "device": str(dev), "grid": list(gshape), "boxes": args.boxes, "collar_eff_A": round(gc_eff, 3), "pou_max_err": round(pou_err, 8), "wval_cc_init": round(cc_init, 4), "wval_cc_debias": round(wval_cc, 4), "gpu_s": round(gpu_s, 3), "total_s": round(time.perf_counter() - t0, 3), "prune": prune_stats}
    if args.json_out: Path(args.json_out).parent.mkdir(parents=True, exist_ok=True); Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
    p_msg = f" | pruned_sc={prune_stats['sidechains_pruned_to_ala']}, kept={prune_stats['residues_kept']}/{prune_stats['residues_in']}" if prune_stats else ""
    print(f"[oak-debias] rad={rad} dev={dev} grid={gshape} boxes={args.boxes} collar={gc_eff:.2f}A | WVal_CC: {cc_init:.4f} -> {wval_cc:.4f} | gpu={gpu_s:.2f}s{p_msg} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
