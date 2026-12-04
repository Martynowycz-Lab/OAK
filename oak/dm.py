"""oak.dm — Audited, Quantile-Free Multi-Radiation DDM & 3-Fold Jackknife CV Engine."""
from __future__ import annotations

import argparse, json, math, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gemmi, numpy as np, torch

from oak.core import (
    OakData, _orbit_hash_u32, add_common_io_args, calc_structure_factors, fft_r2c,
    get_radiation, ifft_c2r, load_reflections, optimal_grid_shape, select_devices,
    write_ccp4_map, write_phased_mtz,
)

EXAMPLES = """Examples:
  oak-dm -e crambin_9pis.mtz --pdb seed.pdb -o phased.mtz
  oak-dm -e tyrosine_p1.mtz --random --trials 128 --smallmol -o tyr_phased.mtz
  oak-dm -d crambin_neutron_4fc1.mtz --pdb helix_seeds.pdb --export-pos-skel -o 4fc1_phased.mtz
  oak-dm -x crambin_1ejg_1p20A.mtz --pdb helix.pdb --device auto -o xray_phased.mtz
"""


def _sim_weight(x: torch.Tensor, is_cen: torch.Tensor) -> torch.Tensor:
    xc = x.clamp_min(0.0)
    w_ac = torch.where(xc < 6.0, xc * (xc * (xc + 4.5) + 8.0) / (xc * (xc * (xc + 5.0) + 12.0) + 16.0), 1.0 - 0.5 / xc.clamp_min(1.0))
    return torch.where(is_cen[None, :], torch.tanh(0.5 * xc), w_ac)


def _znorm(t: torch.Tensor) -> torch.Tensor:
    c = t - t.mean(dim=(-3, -2, -1), keepdim=True)
    return c / c.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8)


def _ddm_curve(u: torch.Tensor, sig: torch.Tensor, cap: torch.Tensor, a: float | torch.Tensor, p: float | torch.Tensor) -> torch.Tensor:
    uc = torch.minimum(u.clamp_min(0.0), cap)
    return uc * torch.tanh(a * torch.pow((uc / sig).clamp_min(1e-8), p))


def _j0(qg: np.ndarray, r: float) -> np.ndarray:
    x = 2.0 * math.pi * qg * r
    return np.where(x > 1e-6, np.sin(np.maximum(x, 1e-6)) / np.maximum(x, 1e-6), 1.0)


def _work_folds(data: OakData) -> np.ndarray:
    if data.work_fold is not None:
        return data.work_fold
    split_sg = gemmi.find_lattice_symmetry(data.cell, "P", 0.2) if data.sg.number == 1 else data.sg
    slot = (_orbit_hash_u32(split_sg, data.hkl) // 131) % 20
    return np.where(data.work_mask & (slot < 3), slot, -1).astype(np.int8)


def _expand_hkl(data: OakData, use_fl: bool) -> np.ndarray:
    if not (use_fl and data.completeness < 0.95):
        return data.hkl
    obs = {tuple(map(int, row)) for row in data.hkl}
    extra = [[int(h), int(k), int(l)] for h, k, l in gemmi.make_miller_array(data.cell, data.sg, max(0.60, data.d_min * 0.88)) if (int(h), int(k), int(l)) not in obs]
    hkl_fl = np.asarray(extra, dtype=np.int32).reshape(-1, 3)
    if len(hkl_fl) > int(1.2 * len(data.hkl)):
        hkl_fl = hkl_fl[np.argsort(-data.cell.calculate_d_array(hkl_fl), kind="stable")[: int(1.2 * len(data.hkl))]]
    return np.vstack([data.hkl, hkl_fl]) if len(hkl_fl) else data.hkl


def _sym_tables(hkl: np.ndarray, ops: gemmi.GroupOps, shape: tuple[int, int, int]) -> dict:
    nx, ny, nz = shape
    nz_h = nz // 2 + 1
    is_cen, cen_phi0 = np.zeros(len(hkl), dtype=bool), np.zeros(len(hkl), dtype=np.float32)
    rows, bins, shifts, signs = [], [], [], []
    for op in ops:
        hr = hkl @ (np.asarray(op.rot, dtype=np.int32) // op.DEN)
        shift = (-2.0 * math.pi / op.DEN) * (hkl @ np.asarray(op.tran))
        cen = np.all(hr == -hkl, axis=1) & ~is_cen
        cen_phi0[cen], is_cen = -0.5 * shift[cen], is_cen | cen
        for s in (1, -1):
            hx, ky, lz = (s * hr).T
            ii = np.flatnonzero((lz >= 0) & (2 * lz < nz))
            rows.append(ii)
            bins.append(((hx[ii] % nx) * ny + ky[ii] % ny) * nz_h + lz[ii])
            shifts.append(s * shift[ii])
            signs.append(np.full(len(ii), s, dtype=np.int8))
    asu_i, p1_lin, ph_sh, cj_s = map(np.concatenate, (rows, bins, shifts, signs))
    _, first = np.unique(p1_lin.astype(np.int64) * len(hkl) + asu_i, return_index=True)
    first.sort()
    asu_i, p1_lin, ph_sh, cj_s = (v[first] for v in (asu_i, p1_lin, ph_sh, cj_s))
    covered, rep = np.unique(asu_i, return_index=True)
    if len(covered) != len(hkl):
        raise ValueError("FFT grid does not cover the requested Miller indices")
    return {"asu_i": asu_i, "p1_lin": p1_lin, "ph_sh": ph_sh, "cj_s": cj_s, "rep_lin": p1_lin[rep], "rep_sh": ph_sh[rep], "rep_cj": cj_s[rep], "is_cen": is_cen, "cen_phi0": cen_phi0, "distinct": len(np.unique(p1_lin)) == len(p1_lin)}


class OakDMEngine:
    def __init__(self, data: OakData, shape: tuple[int, int, int], dev: torch.device, solvent: float, smallmol: bool, use_fl: bool, operator: str = "auto", positive_only: bool = False):
        self.data, self.shape, self.dev, self.rad, self.solvent, self.smallmol = data, shape, dev, data.radiation, float(solvent), bool(smallmol)
        self.operator = ("neighborhood" if smallmol or self.rad == "electron" else "atomic") if operator == "auto" else operator
        nx, ny, nz = shape
        self.nz_h = nz // 2 + 1
        self.hkl_lat = _expand_hkl(data, use_fl)
        self.n_obs, self.n_lat = len(data.hkl), len(self.hkl_lat)
        t = lambda a, dt=None: torch.tensor(a, dtype=dt, device=dev)

        ops = data.sg.operations()
        sym = _sym_tables(self.hkl_lat.astype(np.int32), ops, shape)
        self.distinct_bins = bool(sym["distinct"])
        self.p1_lin_t, self.asu_i_t, self.rep_lin_t = t(sym["p1_lin"], torch.long), t(sym["asu_i"], torch.long), t(sym["rep_lin"], torch.long)
        self.rot_scatter_t = torch.polar(torch.ones(len(sym["ph_sh"]), device=dev), t(sym["ph_sh"], torch.float32))
        self.rot_gather_t = torch.polar(torch.ones(self.n_lat, device=dev), t(-sym["rep_sh"] * sym["rep_cj"], torch.float32))
        self.cj_scatter_t, self.cj_gather_t = t(sym["cj_s"] < 0, torch.bool), t(sym["rep_cj"] < 0, torch.bool)
        self.is_cen_t, self.cen_phi0_t = t(sym["is_cen"], torch.bool), t(sym["cen_phi0"], torch.float32)

        self.inv_eps_t = (1.0 / t(ops.epsilon_factor_array(self.hkl_lat), torch.float32))[None, :]
        d_lat = data.cell.calculate_d_array(self.hkl_lat).astype(np.float32)
        s2_np = 1.0 / np.maximum(4.0 * d_lat * d_lat, 1e-12)
        self.s2_t = t(s2_np, torch.float32)
        self.n_sh = max(6, min(24, int(np.sum(data.work_mask)) // 180))
        edges = np.quantile(s2_np[:self.n_obs][data.work_mask], np.linspace(0.0, 1.0, self.n_sh + 1))
        edges[0], edges[-1] = -1.0, 99.0
        sh_lat = np.clip(np.searchsorted(edges, s2_np, side="right") - 1, 0, self.n_sh - 1)
        self.sh_t = t(sh_lat, torch.long)
        lat_mat = np.zeros((self.n_lat, self.n_sh), dtype=np.float32)
        lat_mat[np.arange(self.n_lat), sh_lat] = 1.0 / np.maximum(np.bincount(sh_lat, minlength=self.n_sh), 1.0)[sh_lat]
        self.lat_sh_mat = t(lat_mat, torch.float32)
        self.e_obs_t, self.e_pxrd_t = t(data.e_obs, torch.float32), t(data.e_pxrd, torch.float32)
        self.work_m_t, self.train_m_t, self.wval_m_t = t(data.work_mask), t(data.train_mask), t(data.wval_mask)

        g_hkl = np.stack(np.meshgrid(np.fft.fftfreq(nx, 1.0 / nx).astype(np.int32), np.fft.fftfreq(ny, 1.0 / ny).astype(np.int32), np.arange(self.nz_h, dtype=np.int32), indexing="ij"), -1).reshape(-1, 3)
        inv_d2 = data.cell.calculate_1_d2_array(g_hkl).reshape((nx, ny, self.nz_h))
        qg = np.sqrt(np.maximum(inv_d2, 0.0))
        to_k = lambda arr: t(np.where(np.arange(arr.size).reshape(arr.shape) == 0, 0.0, arr), torch.float32)[None]
        self.soi_k_t = to_k((0.65 * _j0(qg, 1.45) + 0.35 * _j0(qg, 2.42)) * np.exp(-0.60 * inv_d2))
        r_env = float(np.clip(2.0 + 0.85 * max(data.d_min - 0.75, 0.0), 2.0, 3.0))
        self.env_k_t = to_k(np.exp(-2.0 * (math.pi ** 2) * (r_env ** 2) * inv_d2))
        self.shell_k_t = to_k(_j0(qg, 1.05) * np.exp(-0.40 * inv_d2) - 0.55 * _j0(qg, 0.45) * np.exp(-0.35 * inv_d2)) if (self.rad == "neutron" and not positive_only) else None
        if self.n_lat > self.n_obs:
            s_max, s_u = float(np.max(s2_np[:self.n_obs][data.work_mask])), self.s2_t[self.n_obs:]
            self.fl_mw_t, self.fl_dec_t = (s_u <= s_max + 1e-6)[None], torch.exp(-5.0 * (s_u - s_max).clamp_min(0.0))[None]
        else:
            self.fl_mw_t = self.fl_dec_t = None

    @torch.no_grad()
    def lattice_to_map(self, f_cryst: torch.Tensor) -> torch.Tensor:
        vals = (torch.where(self.cj_scatter_t[None], f_cryst[:, self.asu_i_t].conj(), f_cryst[:, self.asu_i_t]) * self.rot_scatter_t[None]).conj()
        spec = torch.zeros((f_cryst.shape[0], self.shape[0] * self.shape[1] * self.nz_h), dtype=torch.complex64, device=self.dev)
        if self.distinct_bins:
            spec[:, self.p1_lin_t] = vals
        else:
            spec.index_add_(1, self.p1_lin_t, vals)
        return ifft_c2r(spec.view(f_cryst.shape[0], self.shape[0], self.shape[1], self.nz_h), self.shape)

    @torch.no_grad()
    def map_to_lattice(self, rho: torch.Tensor) -> torch.Tensor:
        g = fft_r2c(rho).reshape(rho.shape[0], -1)[:, self.rep_lin_t].conj()
        return torch.where(self.cj_gather_t[None], g.conj(), g) * self.rot_gather_t[None]

    @torch.no_grad()
    def norm_ec(self, fc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        i_n = (fc.real * fc.real + fc.imag * fc.imag) * self.inv_eps_t
        ec = torch.sqrt(i_n / (i_n @ self.lat_sh_mat).clamp_min(1e-12)[:, self.sh_t]).clamp_(0.0, 6.0)
        proj = (fc * torch.polar(torch.ones_like(self.cen_phi0_t), -self.cen_phi0_t)[None]).real
        ph_c = torch.where(proj >= 0.0, self.cen_phi0_t[None], self.cen_phi0_t[None] + math.pi)
        phase = torch.atan2(fc.imag, fc.real) if self.dev.type == "mps" else torch.angle(fc)
        return ec, torch.where(self.is_cen_t[None], torch.atan2(torch.sin(ph_c), torch.cos(ph_c)), phase)

    @staticmethod
    def _corr_masked(eo_v: torch.Tensor, ec_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x, y = eo_v[mask], ec_obs[:, mask]
        vx, vy = (x - x.mean())[None], y - y.mean(dim=1, keepdim=True)
        return (vx * vy).sum(dim=1) / torch.sqrt((vx * vx).sum() * (vy * vy).sum(dim=1) + 1e-12)

    @staticmethod
    def _row_corr(x_vec: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.float()
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        vx = (x_vec[None] - (x_vec[None] * mf).sum(dim=1, keepdim=True) / cnt) * mf
        vy = (y - (y * mf).sum(dim=1, keepdim=True) / cnt) * mf
        return (vx * vy).sum(dim=1) / torch.sqrt((vx * vx).sum(dim=1) * (vy * vy).sum(dim=1) + 1e-12)

    @torch.no_grad()
    def _modify_map(self, rho: torch.Tensor, cyc: int, cc_m: torch.Tensor, env_cache: torch.Tensor | None, cf_warmup: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        rho_c = rho - rho.mean(dim=(-3, -2, -1), keepdim=True)
        sig = rho_c.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8)
        z_raw = rho_c / sig
        if cf_warmup:
            return torch.where(z_raw >= 1.12, rho_c, -0.85 * rho_c), env_cache
        c_nct = float(min(max((cyc // 11) + 1 if self.smallmol else cyc, 1), 5))
        cap_pos = 3.0 * c_nct * sig
        if self.operator == "atomic":
            a, p = (0.135, 2.0) if (self.rad == "neutron" and not self.smallmol) else (0.20, 1.5)
            rmod = _ddm_curve(rho_c, sig, cap_pos, a, p)
        else:
            s_res = float(np.clip((self.data.d_min - 0.90) / 0.45, 0.0, 1.0))
            cap_pos = torch.minimum(cap_pos, 0.82 * rho_c.amax(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8))
            t_cc = ((cc_m - 0.12) / 0.10).clamp(0.0, 1.0).view(-1, 1, 1, 1)
            p_end = 1.50 + (0.70 if (self.rad == "electron" and not self.smallmol) else -0.20) * s_res
            rmod = _ddm_curve(rho_c, sig, cap_pos, 0.14 + 0.04 * s_res * t_cc, 1.50 + (p_end - 1.50) * t_cc)
            if cyc >= 6 and cyc % 2 == 1:
                f_ind = fft_r2c(z_raw.clamp(0.0, 4.5))
                z_soi = _znorm(ifft_c2r(f_ind * self.soi_k_t, self.shape))
                w_soi = (0.20 + 0.24 * s_res) * min(max(cyc - 5, 1) / 18.0, 1.0)
                if not self.smallmol:
                    w_soi = w_soi * ((cc_m - (0.12 - 0.05 * s_res)) / 0.07).clamp(0.0, 1.0).view(-1, 1, 1, 1)
                rmod = rmod * ((1.0 - w_soi) + w_soi * (1.75 * torch.sigmoid(1.25 * (z_soi - 0.10))))
                if self.solvent > 0.02 and cyc >= 26 and (env_cache is None or cyc % 6 == 3):
                    env = ifft_c2r(f_ind * self.env_k_t, self.shape)
                    q_s = torch.quantile(env.reshape(rho.shape[0], -1), self.solvent, dim=1).view(-1, 1, 1, 1)
                    env_cache = 0.35 + 0.65 * torch.sigmoid(2.4 * (env - q_s) / env.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8))
            if env_cache is not None and self.solvent > 0.02 and cyc >= 26:
                rmod = rmod * (1.0 - ((cc_m - 0.14) / 0.14).clamp(0.0, 1.0).view(-1, 1, 1, 1) * (1.0 - env_cache))
        if self.rad == "neutron" and self.shell_k_t is not None:
            z_sh = _znorm(ifft_c2r(fft_r2c((z_raw - 1.6).clamp_min(0.0).square()) * self.shell_k_t, self.shape))
            w_neg = 0.05 + 0.80 * math.exp(-(max(self.data.d_min - 1.25, 0.0) / 0.35) ** 2)
            cap_n = torch.minimum(2.1 * c_nct * sig, 0.68 * (-rho_c.amin(dim=(-3, -2, -1), keepdim=True)).clamp_min(1e-5))
            rmod = rmod - w_neg * _ddm_curve(-rho_c, sig, cap_n, 0.145, 1.5) * torch.sigmoid(3.5 * (z_sh - 0.45))
        return rmod - rmod.mean(dim=(-3, -2, -1), keepdim=True), env_cache

    @torch.no_grad()
    def supp_step(self, ec: torch.Tensor, ph: torch.Tensor, act_m: torch.Tensor, b_luz: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        eo_b = self.e_pxrd_t if self.rad == "electron" else self.e_obs_t
        m_s = ((eo_b >= 1.20) & act_m) if int(((eo_b >= 1.20) & act_m).sum().item()) >= 24 else ((eo_b >= 0.90) & act_m)
        ec_s = ec[:, :self.n_obs][:, m_s] * torch.exp(-b_luz * self.s2_t[:self.n_obs][m_s])[None]
        wt_s = _sim_weight(eo_b[m_s][None] * ec_s, self.is_cen_t[:self.n_obs][m_s])
        f_lat = torch.zeros((ec.shape[0], self.n_lat), dtype=torch.complex64, device=self.dev)
        f_lat[:, torch.nonzero(m_s, as_tuple=False).squeeze(-1)] = torch.polar(wt_s * (eo_b[m_s][None] ** 1.5) * ec_s, ph[:, :self.n_obs][:, m_s])
        rmod, _ = self._modify_map(self.lattice_to_map(f_lat), 1, torch.zeros(ec.shape[0], device=self.dev), None)
        return self.norm_ec(self.map_to_lattice(rmod))

    def _step_prep(self, act_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        act_f = act_m.float()
        sh_oh = torch.nn.functional.one_hot(self.sh_t[:self.n_obs], self.n_sh).float()
        sm = torch.eye(self.n_sh, dtype=torch.float32, device=self.dev) * 0.60
        for i in range(self.n_sh - 1):
            sm[i, i + 1] = sm[i + 1, i] = 0.20
        sm[0, 0] = sm[-1, -1] = 0.80
        return act_f, sh_oh, (act_f @ sh_oh).clamp_min(1.0), sm

    @torch.no_grad()
    def _step(self, ec: torch.Tensor, ph: torch.Tensor, cyc: int, cc_m: torch.Tensor, prep: tuple[torch.Tensor, ...], env_cache: torch.Tensor | None, cf_warm_n: int):
        act_f, sh_oh, row_cnt, sm = prep
        eo_nucl = self.e_pxrd_t if self.rad == "electron" else self.e_obs_t
        bsz, dm, ec_o, ph_o = ec.shape[0], self.data.d_min, ec[:, :self.n_obs], ph[:, :self.n_obs]
        if cyc <= cf_warm_n:
            amp = torch.where((act_f > 0.5) & (eo_nucl[None] >= 1.12), eo_nucl[None].expand(bsz, -1), torch.zeros_like(ec_o))
            f_lat = torch.nn.functional.pad(torch.polar(amp, ph_o), (0, self.n_lat - self.n_obs))
        else:
            sh_obs = self.sh_t[:self.n_obs]
            w_dual = torch.sigmoid(24.0 * (cc_m - 0.28))[:, None]
            eo_eff = (1.0 - w_dual) * eo_nucl[None] + w_dual * (0.55 * self.e_obs_t + 0.45 * eo_nucl)[None]
            eo_c = (eo_eff - torch.gather(((eo_eff * act_f) @ sh_oh) / row_cnt, 1, sh_obs[None].expand(bsz, -1))) * act_f
            ec_c = (ec_o - torch.gather(((ec_o * act_f) @ sh_oh) / row_cnt, 1, sh_obs[None].expand(bsz, -1))) * act_f
            sa_o = torch.gather(((eo_c * ec_c) @ sh_oh / torch.sqrt(((eo_c * eo_c) @ sh_oh) * ((ec_c * ec_c) @ sh_oh) + 1e-12)).clamp(0.08, 0.94) @ sm, 1, sh_obs[None].expand(bsz, -1))
            x0 = (eo_eff * ec_o).clamp_min(0.0)
            wt0, m_sa = _sim_weight(x0, self.is_cen_t[:self.n_obs]), _sim_weight(((2.0 * sa_o / (1.0 - sa_o * sa_o).clamp_min(1e-4)) * x0).clamp_min(0.0), self.is_cen_t[:self.n_obs])
            a0, a1, a2 = wt0 * eo_eff, (wt0 * (2.0 * eo_eff - ec_o)).clamp_min(0.0), (2.0 * m_sa * eo_eff - sa_o * ec_o).clamp_min(0.0)
            bg = min(float(max(cyc - cf_warm_n - 4, 0)) / 10.0, 1.0)
            wa1 = (bg * torch.sigmoid(55.0 * (cc_m - float(np.clip(0.116 - 0.095 * max(dm - 0.98, 0.0), 0.078, 0.116)))))[:, None]
            wa2 = (bg * torch.sigmoid(36.0 * (cc_m - float(np.clip(0.195 - 0.10 * max(dm - 0.95, 0.0), 0.145, 0.195)))))[:, None]
            amp = ((1.0 - wa2) * ((1.0 - wa1) * a0 + wa1 * a1) + wa2 * a2) * act_f
            e_cut, e_fl = (1.15, 0.80) if self.smallmol else (float(np.clip(1.20 - 0.36 * max(dm - 0.92, 0.0), 0.98, 1.20)), float(np.clip(0.96 - 0.28 * max(dm - 0.92, 0.0), 0.75, 0.96)))
            ext = torch.sigmoid(24.0 * (cc_m - 0.26))[:, None]
            amp = amp * torch.sigmoid((eo_nucl[None] - (e_cut * (1.0 - ext) + e_fl * ext)) / 0.035)
            if self.n_lat > self.n_obs and self.fl_mw_t is not None and self.fl_dec_t is not None and cyc >= cf_warm_n + 6:
                fl_mx = float(np.clip(0.35 + 0.45 * max(dm - 0.85, 0.0), 0.35, 0.72)) * min(float(cyc - cf_warm_n - 5) / 18.0, 1.0)
                a_mw, a_sr = fl_mx * torch.sigmoid(24.0 * (cc_m - 0.10))[:, None], fl_mx * torch.sigmoid(24.0 * (cc_m - 0.15))[:, None]
                f_lat = torch.cat([torch.polar(amp, ph_o), torch.polar(torch.where(self.fl_mw_t, a_mw, a_sr * self.fl_dec_t) * ec[:, self.n_obs:], ph[:, self.n_obs:])], dim=1)
            else:
                f_lat = torch.nn.functional.pad(torch.polar(amp, ph_o), (0, self.n_lat - self.n_obs))
        rmod, env_cache = self._modify_map(self.lattice_to_map(f_lat), cyc - cf_warm_n, cc_m, env_cache, cf_warmup=(cyc <= cf_warm_n))
        return (*self.norm_ec(self.map_to_lattice(rmod)), env_cache)

    @torch.no_grad()
    def run_batch(self, ec_init: torch.Tensor, ph_init: torch.Tensor, n_cycles: int, holdout_wval: bool = True, apply_supp: bool = False, is_random: bool = False, keep_state: bool = True) -> dict[str, torch.Tensor]:
        bsz, act_base = ec_init.shape[0], (self.train_m_t if holdout_wval else self.work_m_t)
        prep, eo_nucl = self._step_prep(act_base[None].expand(bsz, -1)), (self.e_pxrd_t if self.rad == "electron" else self.e_obs_t)
        med_m = ((eo_nucl > 0.15) & (eo_nucl < 1.20) & act_base) if int(((eo_nucl > 0.15) & (eo_nucl < 1.20) & act_base).sum()) >= 32 else act_base
        ec, ph = self.supp_step(ec_init, ph_init, act_base, 1.0) if (apply_supp and not self.smallmol) else (ec_init.clone(), ph_init.clone())
        cc_m = self._corr_masked(eo_nucl, ec[:, :self.n_obs], med_m)
        best_wv, best_cm, best_ec, best_ph, env_cache = torch.full((bsz,), -1.0, device=self.dev), torch.full((bsz,), -1.0, device=self.dev), ec, ph, None
        cf_warm_n = 18 if (is_random and self.smallmol) else 0
        burnin = min(n_cycles, max(cf_warm_n + 2, min(12, n_cycles // 8)))
        for cyc in range(1, n_cycles + 1):
            wv = self._corr_masked(self.e_obs_t, ec[:, :self.n_obs], self.wval_m_t)
            if cyc >= burnin:
                imp = (wv > best_wv) if holdout_wval else (cc_m > best_cm)
                best_wv, best_cm = torch.where(imp, wv, best_wv), torch.where(imp, cc_m, best_cm)
                if keep_state:
                    best_ec, best_ph = torch.where(imp[:, None], ec, best_ec), torch.where(imp[:, None], ph, best_ph)
            ec, ph, env_cache = self._step(ec, ph, cyc, cc_m, prep, env_cache, cf_warm_n)
            cc_m = self._corr_masked(eo_nucl, ec[:, :self.n_obs], med_m)
        return {"best_wval": best_wv, "best_cc_med": best_cm, "best_ec": best_ec, "best_ph": best_ph}

    @torch.no_grad()
    def run_jackknife4(self, ec_init: torch.Tensor, ph_init: torch.Tensor, folds_np: np.ndarray, n_cycles: int, apply_supp: bool = False) -> dict:
        folds_t = torch.tensor(folds_np, dtype=torch.long, device=self.dev)
        act_m = torch.stack([self.work_m_t & (folds_t != k) for k in range(3)] + [self.work_m_t], dim=0)
        prep, eo_nucl = self._step_prep(act_m), (self.e_pxrd_t if self.rad == "electron" else self.e_obs_t)
        ec, ph = ec_init.expand(4, -1).clone(), ph_init.expand(4, -1).clone()
        if apply_supp and not self.smallmol:
            ec, ph = map(lambda xs: torch.cat(xs, 0), zip(*[self.supp_step(ec[k:k+1], ph[k:k+1], act_m[k], 1.0) for k in range(4)]))
        med_m = torch.where(((eo_nucl > 0.15) & (eo_nucl < 1.20))[None] & act_m, True, act_m) if int(((eo_nucl > 0.15) & (eo_nucl < 1.20) & self.work_m_t).sum()) >= 32 else act_m
        cc_m, env_cache = self._row_corr(eo_nucl, ec[:, :self.n_obs], med_m), None
        val_idx = torch.nonzero(folds_t >= 0, as_tuple=False).squeeze(-1)
        eval_oof, val_folds = val_idx.numel() >= 20, folds_t[val_idx]
        if not eval_oof:
            val_idx = torch.nonzero(self.work_m_t, as_tuple=False).squeeze(-1)
        eo_v, w_idx = self.e_obs_t[val_idx], torch.nonzero(self.work_m_t, as_tuple=False).squeeze(-1)
        vx, burnin = eo_v - eo_v.mean(), min(n_cycles, max(4, min(28, n_cycles // 6)))
        best_cv, best_cyc, best_ec, best_ph = -2.0, n_cycles, ec.clone(), ph.clone()
        for cyc in range(1, n_cycles + 1):
            ec, ph, env_cache = self._step(ec, ph, cyc, cc_m, prep, env_cache, 0)
            cc_m = self._row_corr(eo_nucl, ec[:, :self.n_obs], med_m)
            if cyc >= burnin:
                vy = (ec[val_folds, val_idx] if eval_oof else ec[3, val_idx])
                vy = vy - vy.mean()
                cv_cc = float(((vx * vy).sum() / torch.sqrt((vx * vx).sum() * (vy * vy).sum() + 1e-12)).item())
                if cv_cc > best_cv:
                    best_cv, best_cyc, best_ec, best_ph = cv_cc, cyc, ec.clone(), ph.clone()
        r_fold = torch.abs(torch.polar(torch.ones_like(best_ph[:3, :self.n_obs]), best_ph[:3, :self.n_obs]).mean(dim=0))
        rf_mean = float(r_fold[w_idx].mean().item()) if w_idx.numel() else 0.0
        return {"best_ec": best_ec, "best_ph": best_ph, "ec_fin": best_ec[3, :self.n_obs], "ph_fin": best_ph[3, :self.n_obs],
                "r_fold": r_fold, "cv_cc": (float(best_cv) if eval_oof and math.isfinite(best_cv) else 0.0), "best_cyc": best_cyc,
                "best_cc_med": float(cc_m[3].item()), "r_fold_mean": (rf_mean if math.isfinite(rf_mean) else 0.0)}


def _free_amplitude_cc(data: OakData, predicted: np.ndarray) -> float | None:
    """Score the chosen map once. Remove shell and centricity baselines from both vectors."""
    free = ~data.work_mask
    if free.sum() < 30 or not np.isfinite(predicted[free]).all():
        return None
    bins = min(10, max(1, int(free.sum()) // 30))
    shell = np.searchsorted(np.quantile(data.s2[data.train_mask], np.arange(1, bins) / bins), data.s2)
    obs, x, y = data.fp.astype(np.float64) / np.sqrt(data.eps), [], []
    for g in np.unique(shell[free]):
        scale = np.sqrt(np.mean(obs[data.train_mask & (shell == g)] ** 2))
        for c in (False, True):
            rows = free & (shell == g) & (data.is_centric == c)
            if rows.sum() > 1:
                a, b = obs[rows] / scale, predicted[rows]
                x.extend(a - a.mean()); y.extend(b - b.mean())
    return None if (len(x) < 20 or np.std(x) == 0 or np.std(y) == 0) else float(np.corrcoef(x, y)[0, 1])


def _prepare_seed_fcs(args: argparse.Namespace, data: OakData) -> tuple[np.ndarray, int, bool]:
    rng, n_obs = np.random.default_rng(args.seed), len(data.hkl)
    rand_fc = lambda k: np.exp(1j * rng.uniform(-math.pi, math.pi, size=(k, n_obs)).astype(np.float32)).astype(np.complex64)
    if args.patterson or args.dual:
        from oak.patterson import minimum_seeds
        seeds = minimum_seeds(data, args.trials)
        fcs = np.concatenate((rand_fc(args.trials), seeds)) if args.dual else seeds
        return fcs, len(fcs), False
    if args.random:
        return rand_fc(int(args.trials)), int(args.trials), False
    if args.phase_from:
        prior = load_reflections(args.phase_from, data.radiation, free_val=args.free_val)
        if prior.sg.operations() != data.sg.operations() or not prior.cell.is_similar(data.cell, 1e-4, 0.01):
            raise ValueError("Phase extension requires the same cell and space-group setting")
        if prior.input_phases_deg is None:
            raise ValueError("The starting MTZ contains no phases")
        index = {tuple(h): i for i, h in enumerate(prior.hkl)}
        rows = np.array([index.get(tuple(h), -1) for h in data.hkl])
        if np.any((rows >= 0) & ~data.work_mask & prior.work_mask[rows]):
            raise ValueError("Outer reflections were used as work in the starting dataset")
        use = (rows >= 0) & data.work_mask & prior.work_mask[rows]
        if not use.any():
            raise ValueError("No common working phases")
        j, wt = rows[use], (prior.input_fom[rows[use]] if prior.input_fom is not None else 1.0)
        start = np.zeros(n_obs, dtype=np.complex64)
        start[use] = data.e_obs[use] * wt * np.exp(1j * np.deg2rad(prior.input_phases_deg[j]))
        return start[None], 1, False
    if args.use_mtz_phases:
        if data.input_phases_deg is None:
            raise ValueError("hklin contains no phase column for --use-mtz-phases.")
        wt = data.input_fom if data.input_fom is not None else np.ones(n_obs, dtype=np.float32)
        return (wt * data.e_obs * np.exp(1j * np.radians(data.input_phases_deg)))[None].astype(np.complex64), 1, False
    if args.seeds:
        npz = np.load(args.seeds)
        if "phases_deg" in npz:
            if "cell" in npz and (not data.cell.is_similar(gemmi.UnitCell(*npz["cell"]), 1e-4, 0.01) or str(npz["spacegroup"]) != data.sg.xhm() or str(npz["radiation"]) != data.radiation):
                raise ValueError("The phase bank requires the same cell, space group and radiation")
            if "hkl" in npz and not np.array_equal(npz["hkl"], data.hkl):
                raise ValueError("The phase bank and reflection input must have identical Miller indices")
            if "work_mask" in npz and np.any(npz["work_mask"] & ~data.work_mask):
                raise ValueError("Outer reflections were used as work in the phase bank")
            fcs = (data.e_obs[None] * np.exp(1j * np.radians(npz["phases_deg"].astype(np.float32)))).astype(np.complex64)
            return fcs, len(fcs), False
        coords = npz["frac_coords"]
        wts, el = (npz["weights"] if "weights" in npz else np.ones(coords.shape[:2], dtype=np.float32)), ("S" if coords.shape[1] <= 12 else "C")
        if "elements" in npz:
            els = npz["elements"].tolist()
            return np.stack([calc_structure_factors([(e, xyz, 1.0, 12.0, True) for e, xyz in zip(els, pose)], data) for pose in coords]), len(coords), (coords.shape[1] <= 3)
        return np.stack([calc_structure_factors([(el, xyz, float(w), 6.0, True) for xyz, w in zip(pose, ws)], data) for pose, ws in zip(coords, wts)]), len(coords), (coords.shape[1] <= 3)
    models, n_atoms = _pdb_trials(list(gemmi.read_structure(str(args.pdb))), data.cell)
    return np.stack([calc_structure_factors(m, data) for m in models]), len(models), n_atoms <= 3


def _pdb_trials(models, cell):
    n_atoms = sum(not a.is_hydrogen() for ch in models[0] for r in ch for a in r)
    if len(models) != 1 or n_atoms > 8:
        return models, n_atoms
    trials = []
    for sx in (-1.0, 0.0, 1.0):
        for sz in (-1.0, 0.0, 1.0):
            m, shift = models[0].clone(), cell.orthogonalize(gemmi.Fractional(sx * 0.055 / cell.a, 0.0, sz * 0.055 / cell.c))
            for ch in m:
                for res in ch:
                    for atom in res:
                        atom.pos = gemmi.Position(atom.pos.x + shift.x, atom.pos.y + shift.y, atom.pos.z + shift.z)
            trials.append(m)
    return trials, n_atoms


def build_parser(*, require_seed=True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="oak-dm", description="GPU density modification from placed fragments, input phases, or model-free starts.", epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_io_args(p)
    sg = p.add_mutually_exclusive_group(required=require_seed)
    sg.add_argument("--pdb", type=str, help="Seed .pdb/.cif (single model or MODEL 1..K ensemble from oak-seed)")
    sg.add_argument("--seeds", type=str, help="Seed pose bank .npz from oak-seed")
    sg.add_argument("--phase-from", metavar="MTZ", help="Extend working phases from a lower-resolution MTZ of the same dataset")
    sg.add_argument("--use-mtz-phases", action="store_true", help="Start from phases/FOM present in hklin")
    sg.add_argument("--dual", action="store_true", help="Screen random and Patterson P1 starts, with --trials per source")
    sg.add_argument("--patterson", action="store_true", help="Cold P1 start from experimental Patterson-vector triplets")
    sg.add_argument("--random", action="store_true", help="Cold ab initio random starting phases")
    p.add_argument("-o", "--out", type=str, required=True, help="Output zero-leak phased .mtz path")
    p.add_argument("--trials", type=int, default=64, help="Number of random trials for --random (default: 64)")
    p.add_argument("--cycles", type=int, default=180, help="Number of dual-space DM cycles (default: 180)")
    p.add_argument("--solvent", type=float, default=None, help="Solvent fraction (default: 0.37 macromolecule, 0.0 --smallmol)")
    p.add_argument("--smallmol", action="store_true", help="Small-molecule charge-flipping +-B5 mode (zero bulk solvent)")
    p.add_argument("--operator", choices=("auto", "atomic", "neighborhood"), default="auto", help="Clipped atomic DDM or neighbor-weighted DDM")
    p.add_argument("--positive-only", action="store_true", help="Ablate negative-density retention in neutron DM")
    p.add_argument("--no-free-lunch", action="store_true", help="Disable adiabatic missing-wedge Free-Lunch extrapolation")
    p.add_argument("--export-pos-skel", action="store_true", help="Export FP_POS, SIGFP_POS positive nuclear skeleton amplitudes (-d mode)")
    p.add_argument("--map-out", type=str, default=None, help="Optional output normalized CCP4 map (.ccp4/.map)")
    p.add_argument("--json-out", type=str, default=None, help="Optional JSON metrics summary path")
    p.add_argument("--seed", type=int, default=20261117, help="Deterministic RNG seed")
    return p


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


def run(args: argparse.Namespace, data: OakData | None = None, *, seed_phases: np.ndarray | None = None) -> dict:
    t0, _ = time.time(), torch.manual_seed(args.seed)
    if args.cycles < 3 or args.trials < 1:
        raise ValueError("Use at least three cycles and one trial")
    rad, devs = get_radiation(args), select_devices(args.device)
    if data is None:
        data = load_reflections(args.hklin, radiation=rad, dmin=args.dmin, cell_vals=args.cell, sg_str=("P 1" if args.patterson or args.dual else args.sg), ins_path=args.ins, free_col=args.free_col, free_val=args.free_val, hklf3=args.hklf3)
    smallmol = bool(args.smallmol or args.patterson or args.dual or (args.random and data.cell.volume < 3600.0 and args.solvent is None))
    solvent = 0.0 if smallmol else float(0.37 if args.solvent is None else args.solvent)
    shape = optimal_grid_shape(data.cell, data.sg, data.d_min, grid_factor=3.3 if smallmol else (3.1 if data.d_min <= 0.95 else 3.0))
    fcs_obs, n_sig, do_supp = _prepare_seed_fcs(args, data) if seed_phases is None else ((data.e_obs * np.exp(1j * np.deg2rad(seed_phases))).astype(np.complex64), len(seed_phases), False)
    n_random = args.trials if (args.random or args.dual) else 0
    folds, eng0 = _work_folds(data), OakDMEngine(data, shape, devs[0], solvent, smallmol, not args.no_free_lunch, args.operator, args.positive_only)
    pad, t_gpu = (0, eng0.n_lat - eng0.n_obs), time.time()

    if n_sig == 1:
        eng_s = OakDMEngine(data, shape, devs[0], solvent, smallmol, False, args.operator, args.positive_only)
        ec_sel, ph_sel = eng_s.norm_ec(torch.from_numpy(fcs_obs).to(devs[0]))
        wv0 = float(eng_s._corr_masked(eng_s.e_obs_t, ec_sel, eng_s.wval_m_t)[0]) if int(eng_s.wval_m_t.sum()) > 1 else 0.0
        best_wval, best_idx, pol_cyc, scr_cyc = (wv0 if math.isfinite(wv0) else 0.0), 0, min(240, 2 * int(args.cycles)), 0
        pol = eng0.run_jackknife4(torch.nn.functional.pad(ec_sel, pad), torch.nn.functional.pad(ph_sel, pad), folds, pol_cyc, apply_supp=do_supp)
    else:
        chunks = [p for p in np.array_split(np.arange(n_sig), len(devs)) if len(p)]
        def screen(pair):
            dev_i, ids = pair
            eng_i, bs, win = OakDMEngine(data, shape, dev_i, solvent, smallmol, False, args.operator, args.positive_only), (32 if smallmol else 16), None
            for is_r, grp in ((True, ids[ids < n_random]), (False, ids[ids >= n_random])):
                for off in range(0, len(grp), bs):
                    sub = grp[off:off + bs]
                    res = eng_i.run_batch(*eng_i.norm_ec(torch.from_numpy(fcs_obs[sub]).to(dev_i)), args.cycles, apply_supp=do_supp, is_random=is_r)
                    idx = int(res["best_wval"].argmax()); val = float(res["best_wval"][idx])
                    if win is None or val > win[0]:
                        win = (val, int(sub[idx]), res["best_ec"][idx:idx + 1].cpu().clone(), res["best_ph"][idx:idx + 1].cpu().clone())
            return win
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            best_wval, best_idx, ec_sel, ph_sel = max(ex.map(screen, zip(devs, chunks)), key=lambda v: (v[0], -v[1]))
        pol_cyc, scr_cyc = (max(45, int(args.cycles) // 3) if (args.random or args.patterson or args.dual) else int(args.cycles)), int(args.cycles)
        pol = eng0.run_jackknife4(torch.nn.functional.pad(ec_sel.to(devs[0]), pad), torch.nn.functional.pad(ph_sel.to(devs[0]), pad), folds, pol_cyc, apply_supp=False)
    gpu_s = max(time.time() - t_gpu, 1e-4)

    ec_fin, ph_fin = pol["ec_fin"], pol["ph_fin"]
    cc_med_fin, cv_cc, best_cyc, r_fold_mean = float(pol["best_cc_med"]), float(pol["cv_cc"]), int(pol["best_cyc"]), float(pol["r_fold_mean"])
    free_cc = _free_amplitude_cc(data, ec_fin.cpu().numpy())
    status = "INSUFFICIENT FREE DATA" if free_cc is None else ("SUPPORTED AMPLITUDES" if free_cc >= 0.50 else "NO SOLUTION FOUND")
    fom_np = (_sim_weight((eng0.e_obs_t * ec_fin)[None], eng0.is_cen_t[:eng0.n_obs])[0] * (0.5 + 0.5 * pol["r_fold"]) * eng0.work_m_t.float()).cpu().numpy()
    phi_deg_np, fwt_np = (np.degrees(ph_fin.cpu().numpy()) % 360.0), (fom_np * data.fp).astype(np.float32)

    extra_cols = {"E_OBS": ("E", data.e_obs)}
    if args.map_out or args.export_pos_skel:
        mask_lat = torch.cat([eng0.work_m_t.float(), torch.ones(eng0.n_lat - eng0.n_obs, device=devs[0])])[None]
        rho_best = eng0.lattice_to_map(torch.polar(pol["best_ec"][3:4] * mask_lat, pol["best_ph"][3:4]))[0]
    if args.export_pos_skel:
        fc_pos, wm = eng0.map_to_lattice(rho_best.clamp_min(0.0)[None])[0, :eng0.n_obs].cpu().numpy(), data.work_mask
        scale_p = float(np.sqrt(np.mean(data.fp[wm] ** 2) / max(np.mean(np.abs(fc_pos[wm]) ** 2), 1e-12)))
        extra_cols.update({"FP_POS": ("F", np.where(wm, np.abs(fc_pos) * scale_p, 0.0).astype(np.float32)), "SIGFP_POS": ("Q", np.where(wm, data.sigfp, 0.0)), "PHIPOS": ("P", np.degrees(np.angle(fc_pos)) % 360.0)})
    write_phased_mtz(args.out, data, phi_deg_np, fom_np, fwt=fwt_np, extra_cols=extra_cols)
    if args.map_out:
        write_ccp4_map(args.map_out, rho_best.cpu().numpy(), data.cell, data.sg)

    cyc_per_s = round(((len(fcs_obs) * scr_cyc) + 4 * pol_cyc) / gpu_s, 1)
    mode_s = "smallmol_charge_flip_b5" if smallmol else ("neutron_bipolar_covalent_b5" if rad == "neutron" else "sliding_scale_soi_b5_v3")
    start_lbl = "random" if best_idx < n_random else ("patterson" if args.dual or args.patterson else "supplied")
    metrics = {
        "winner_start": start_lbl, "input": str(args.hklin), "output_mtz": str(args.out), "radiation": rad,
        "mode": mode_s, "operator": eng0.operator, "signed_density": rad == "neutron" and not args.positive_only,
        "devices": [str(d) for d in devs], "grid_shape": list(shape), "n_candidates_screened": int(n_sig),
        "winner_index": best_idx, "best_wval_cc": round(best_wval, 5), "cv_3fold_cc": round(cv_cc, 5),
        "cv_best_cycle": best_cyc, "mean_fold_phase_cons": round(r_fold_mean, 4),
        "free_amplitude_cc": free_cc, "n_free": int((~data.work_mask).sum()), "status": status,
        "work_cc_med": round(cc_med_fin, 5), "mean_fom_work": round(float(np.mean(fom_np[data.work_mask])), 4),
        "cycles_per_sec": cyc_per_s, "elapsed_s": round(time.time() - t0, 3),
    }
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True); Path(args.json_out).write_text(json.dumps(metrics, indent=2, allow_nan=False))
    free_disp = "unavailable" if free_cc is None else f"{free_cc:.4f}"
    amp_msg = "BELOW AMPLITUDE SUPPORT THRESHOLD" if status == "NO SOLUTION FOUND" else status
    print(f"=== OAK-DM ({rad.upper()} | {mode_s}) ===\n  Devices & Grid     : {[str(d) for d in devs]} | grid={shape} | {cyc_per_s:.1f} cyc/s\n  Candidates         : {n_sig} screened -> winner #{best_idx + 1} | selection CC = {best_wval:.4f}\n  {amp_msg} | outer free CC = {free_disp} | 3-fold CV CC = {cv_cc:.4f} (R={r_fold_mean:.3f})\n  Work E-CC / <FOM>  : {cc_med_fin:.4f} / {metrics['mean_fom_work']:.4f}  (FreeR=={data.free_val} strictly zeroed)\n  Output MTZ         : {args.out}  ({metrics['elapsed_s']:.2f} s)")
    return metrics


if __name__ == "__main__":
    main()
