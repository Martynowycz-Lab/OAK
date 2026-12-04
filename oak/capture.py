"""Density modification from single disulfides with a full trajectory per sampled pose."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from oak.core import ifft_c2r, optimal_grid_shape
from oak.dm import OakDMEngine, _sim_weight


def _shell_e(data):
    """Interpolate Wilson mean intensities using measured working amplitudes only."""
    w = data.work_mask
    s2 = data.s2[w]
    intensity = data.fp[w] ** 2 / data.eps[w]
    shells = np.array_split(np.argsort(s2), max(1, min(48, len(s2) // 100)))
    centers = [s2[g].mean() for g in shells]
    scale = np.interp(s2, centers, [intensity[g].mean() for g in shells])
    e = np.zeros(len(w), dtype=np.float32)
    e[w] = np.sqrt(intensity / np.maximum(scale, 1e-12)).clip(0, 6)
    return e


def _screen_indices(data, poses, devices, cycles, n_out, phase_probes=None):
    e = _shell_e(data)
    shape = optimal_grid_shape(data.cell, data.sg, data.d_min, 2.4)
    if np.count_nonzero(e >= 1.2) < 2 or np.count_nonzero((e > .15) & (e < 1.2)) < 2:
        raise ValueError("Too few strong or medium working reflections for a deep S–S search")

    @torch.no_grad()
    def worker(device, indices):
        eng = OakDMEngine(data, shape, device, 0., False, False)
        eo = torch.as_tensor(e, device=device)
        strong, medium = eo >= 1.2, (eo > .15) & (eo < 1.2)
        active = torch.nonzero(strong).flatten()
        use = strong[eng.asu_i_t]
        src = torch.searchsorted(active, eng.asu_i_t[use])
        dest = eng.p1_lin_t[use]
        conjugate, rotation = eng.cj_scatter_t[use], eng.rot_scatter_t[use]
        grid_shape = (*shape[:2], eng.nz_h)
        E, centric = eo[strong], eng.is_cen_t[strong]
        validation = medium & eng.wval_m_t
        h = torch.as_tensor(data.hkl, dtype=torch.float32, device=device)
        if phase_probes is not None:
            noise, trial = phase_probes
            kicks = torch.as_tensor(noise, device=device) * (~eng.is_cen_t)

        def project(values, cycle):
            mates = (torch.where(conjugate, values[:,src].conj(), values[:,src]) * rotation).conj()
            grid = values.new_zeros((len(values), int(np.prod(grid_shape))))
            if eng.distinct_bins:
                grid[:, dest] = mates
            else:
                grid.index_add_(1, dest, mates)
            rho = ifft_c2r(grid.view(-1, *grid_shape), shape)
            sig = rho.square().mean((-3,-2,-1), keepdim=True).sqrt().clamp_min(1e-12)
            cap = torch.minimum(3*min(cycle,5)*sig, .8*rho.amax((-3,-2,-1), keepdim=True))
            pos = torch.minimum(rho.clamp_min(0), cap)
            if data.radiation == "xray":
                pos = pos - 2*sig*torch.tanh(pos/(2*sig))
            else:
                pos = pos * torch.tanh(.135*(pos/sig).pow(1.5))
            return eng.norm_ec(eng.map_to_lattice(pos))

        winners = []
        for offset in range(0, len(indices), 32):
            ids = indices[offset:offset+32]
            xyz = torch.as_tensor(poses[ids], device=device)
            fc = 0
            for op in data.sg.operations():
                r = h.new_tensor(op.rot) / op.DEN
                t = h.new_tensor(op.tran) / op.DEN
                phase = 2*torch.pi*((xyz @ r.T + t) @ h.T)
                fc = fc + torch.polar(torch.ones_like(phase), phase).sum(1)
            ec, ph = eng.norm_ec(fc)
            if phase_probes is not None:
                ph = ph + kicks[trial[ids]]
            es = ec[:,strong]
            ec, ph = project(torch.polar(_sim_weight(E*es, centric)*E.pow(1.5)*es, ph[:,strong]), 1)
            best = torch.full((len(ids),), -2., device=device)
            best_ph = ph.clone()
            best_val = torch.zeros_like(best)
            for cycle in range(1, cycles+1):
                cc = eng._corr_masked(eo, ec, medium)[:,None]
                sa = eng._corr_masked(eo, ec, strong).clamp(.1,.92)[:,None]
                es = ec[:,strong]
                wt = _sim_weight(E*es, centric)
                ws = _sim_weight(2*sa/(1-sa.square())*E*es, centric)
                amp = torch.where(cc < .12, wt*E, torch.where(cc < .20, wt*(2*E-es), 2*ws*E-sa*es))
                ec, ph = project(torch.polar(amp.clamp_min(0), ph[:,strong]), cycle)
                score = eng._corr_masked(eo, ec, medium)
                improved = score > best
                best_ph = torch.where(improved[:,None], ph, best_ph)
                best_val = torch.where(improved, eng._corr_masked(eo, ec, validation), best_val)
                best = torch.maximum(best, score)
            values = best.cpu().numpy()
            for j in np.argsort(-values)[:n_out]:
                if len(winners) == n_out and values[j] <= winners[-1][0]:
                    break
                winners.append((float(values[j]), int(ids[j]), best_ph[j].rad2deg().cpu().numpy(), float(best_val[j])))
                winners.sort(key=lambda x: (-x[0], x[1]))
                del winners[n_out:]
        return winners

    parts = [g for g in np.array_split(np.arange(len(poses)), len(devices)) if len(g)]
    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        batches = pool.map(worker, devices[:len(parts)], parts)
        winners = sorted((v for batch in batches for v in batch), key=lambda x: (-x[0],x[1]))[:n_out]
    scores, indices, phases, validation = zip(*winners)
    phase_bank = np.stack(phases)
    phase_bank[:, ~data.work_mask] = 0.0
    return np.asarray(indices), np.array(scores), np.array(validation), phase_bank


def screen_pairs(data, poses, devices, cycles, n_out):
    ids, scores, validation, phases = _screen_indices(data, poses, devices, cycles, n_out)
    return poses[ids], scores, validation, phases
