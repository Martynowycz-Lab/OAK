"""Polish phases from a nearly complete model using sparse, signed residual density."""
import argparse
from pathlib import Path
import time

import gemmi
import numpy as np
import torch

from oak.core import (add_common_io_args, atomic_scattering_factor, calc_structure_factors,
                      get_radiation, load_reflections, optimal_grid_shape, select_devices, write_phased_mtz)
from oak.dm import OakDMEngine


@torch.no_grad()
def polish(data, model, device):
    """Return predicted and starting complex F, and a working-reflection H matched filter."""
    w, s2 = data.work_mask, data.s2
    atoms = [a for ch in model[0] for r in ch for a in r if not a.is_hydrogen() and a.occ > 0]
    if not atoms or w.sum() < 32:
        raise ValueError("Polishing needs a heavy-atom model and at least 32 measured working reflections")
    fc = calc_structure_factors(model, data)
    amp = abs(fc)
    groups = np.array_split(np.flatnonzero(w)[np.argsort(s2[w])], min(32, max(1, w.sum() // 200)))
    centers = [s2[g].mean() for g in groups]
    scale = np.interp(s2, centers, [amp[g] @ data.fp[g] / max(amp[g] @ amp[g], 1e-12) for g in groups])
    base = scale * fc
    variance = np.interp(s2, centers, [np.mean((data.fp[g] - abs(base[g]))**2) for g in groups]).clip(1e-12)
    precision = 1 / np.sqrt(variance)
    reliability = np.zeros(len(fc))
    reliability[w] = 1 / (1 + data.sigfp[w]**2 / variance[w])

    # The radial signal of one H site at the median heavy-atom B. Neutron sign stays in the map.
    b_iso = max(0., np.median([a.b_iso for a in atoms]))
    signal = scale * abs(atomic_scattering_factor("H", s2, data.radiation)) * np.exp(-b_iso * s2)
    transfer = signal * precision
    shape = optimal_grid_shape(data.cell, data.sg, data.d_min)
    mask = gemmi.FloatGrid(*shape)
    mask.spacegroup = data.sg
    mask.set_unit_cell(data.cell)
    for atom in atoms:
        mask.set_points_around(atom.pos, .65, 1.)
    mask.symmetrize_max()
    eng = OakDMEngine(data, shape, device, 0., False, False)
    tensor = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    outside = tensor(1 - np.asarray(mask))
    gain = tensor(transfer / max(transfer[w].max(), 1e-12))
    # Limit the shell RMS of the correction to the expected scattering of one H per occupied heavy atom.
    shell = np.searchsorted((np.array(centers[1:]) + centers[:-1]) / 2, s2)
    avg = np.zeros((len(fc), len(groups)), dtype=np.float32)
    rows = np.flatnonzero(w)
    avg[rows, shell[w]] = 1 / np.bincount(shell[w], minlength=len(groups))[shell[w]]
    average = tensor(avg)
    bins = torch.as_tensor(shell, dtype=torch.long, device=device)
    budget = tensor(transfer * np.sqrt(sum(a.occ for a in atoms)))
    eps, wt = tensor(data.eps), tensor(reliability)
    obs = tensor(np.where(w, data.fp * precision, 0.))
    start = torch.as_tensor((base * precision).astype('complex64')[None], device=device)
    pred, density = start, 0.
    for i in range(16):
        gradient = eng.lattice_to_map(gain * wt * (obs - pred.abs()) * torch.sgn(pred))
        if i == 0:
            threshold = 2 * gradient.std()
        trial = density + gradient
        density = torch.sign(trial) * torch.relu(trial.abs() - threshold) * outside
        correction = gain * eng.map_to_lattice(density)
        rms = ((correction.abs().square() / eps) @ average).clamp_min(1e-16).sqrt()
        pred = start + correction * (budget / rms[:, bins]).clamp(max=1.)
    polished = base + (pred - start)[0].cpu().numpy() / precision
    matched = signal * reliability / variance
    if not (np.isfinite(polished).all() and np.isfinite(matched).all()):
        raise ValueError("Nonfinite polished coefficients; check data and model scales")
    return polished.astype('complex64'), base.astype('complex64'), matched


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_io_args(parser)
    parser.add_argument("--pdb", required=True, help="Single near-complete model in the observation frame")
    parser.add_argument("--omit-h", action="store_true", help="Remove all model H and D before calculating any phases")
    parser.add_argument("-o", "--out", required=True, help="MTZ containing E_OBS/PHIOUT, DELFWT/PHDELWT and HDELWT/PHDELWT")
    a = parser.parse_args(argv)
    if Path(a.out).resolve() in (Path(a.hklin).resolve(), Path(a.pdb).resolve()):
        parser.error("Choose an output path distinct from the inputs")
    t0 = time.perf_counter()
    data = load_reflections(a.hklin, get_radiation(a), dmin=a.dmin, cell_vals=a.cell, sg_str=a.sg,
                            ins_path=a.ins, free_col=a.free_col, free_val=a.free_val, hklf3=a.hklf3)
    st = gemmi.read_structure(a.pdb)
    if len(st) != 1 or (st.cell.is_crystal() and not st.cell.is_similar(data.cell, .002, .1)):
        parser.error("Supply one model in the observation unit cell")
    if st.find_spacegroup() and st.find_spacegroup().operations() != data.sg.operations():
        parser.error("Supply the model in the observation space-group setting")
    if a.omit_h:
        st.remove_hydrogens()
    pred, base, filt = polish(data, st, select_devices(a.device)[0])
    phase = np.angle(pred)
    difference = np.where(data.work_mask, data.fp * np.exp(1j * phase) - base, 0.)
    write_phased_mtz(a.out, data, np.degrees(phase), data.work_mask.astype(float), fwt=data.fp,
                     delfwt=abs(difference), phdelwt=np.angle(difference, deg=True),
                     extra_cols={"E_OBS": ("E", data.e_obs), "HDELWT": ("F", filt * abs(difference))})
    print(f"{a.out} | {data.radiation} | {int(data.work_mask.sum())} working reflections | {time.perf_counter()-t0:.2f} s")


if __name__ == "__main__":
    main()
