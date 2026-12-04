"""Electron DDM from single atomic sites in P21 or small-molecule P212121."""
import argparse
from pathlib import Path

import gemmi
import numpy as np

from oak import dm
from oak.capture import _screen_indices
from oak.core import load_reflections, select_devices


def phase_probes(hkl, seeds, widths):
    # The same HKL receives the same perturbation regardless of row order or GPU count.
    order = np.lexsort(hkl.T[::-1])
    shifts = np.empty((len(seeds), len(order)), dtype=np.float32)
    for row, seed, width in zip(shifts, seeds, widths):
        row[order] = np.random.default_rng(seed).normal(0, width, len(order))
    return shifts


def single_sites(cell):
    """Cover inequivalent P21 x,z positions at 0.15 Å spacing; y is a free origin."""
    nx, nz = np.ceil([.25*cell.a/.15, .5*cell.c/.15]).astype(int)
    x, z = np.meshgrid((np.arange(nx)+.5)*.25/nx, (np.arange(nz)+.5)*.5/nz, indexing="ij")
    sites = np.column_stack((x.ravel(), np.full(x.size, .25), z.ravel()))
    return sites[np.random.default_rng(100639).permutation(len(sites))].astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="oak-one", description=__doc__)
    parser.add_argument("observations")
    parser.add_argument("site", nargs="?", help="Optional one-atom PDB in the observation cell")
    parser.add_argument("--dmin", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("-o", "--out", required=True)
    args = parser.parse_args(argv)
    if any(Path(args.out).resolve() == Path(f).resolve() for f in (args.observations, args.site) if f):
        parser.error("Use a separate output path")
    data = load_reflections(args.observations, "electron", dmin=args.dmin)
    orthorhombic = data.sg.number == 19 and data.sg.is_reference_setting()
    if not orthorhombic and data.sg.xhm() != "P 1 21 1":
        parser.error("Supply standard P21 or P212121 electron diffraction data")
    devices = select_devices(args.device)
    options = dm.build_parser(require_seed=False).parse_args(["-e", args.observations, "--device", str(devices[0]), "-o", args.out])
    if args.site:
        st = gemmi.read_structure(args.site)
        atoms = [a for model in st for chain in model for residue in chain for a in residue]
        if len(atoms) != 1 or (st.cell.is_crystal() and not st.cell.is_similar(data.cell, .001, .05)):
            parser.error("Supply exactly one atom in the observation cell")
        sites = np.array([list(data.cell.fractionalize(atoms[0].pos))], dtype=np.float32)
    if orthorhombic:
        if not args.site:
            # Half-cell origin shifts, 222 rotations and inversion cover the other octants.
            axis = np.array([1, 3], dtype=np.float32) / 16
            sites = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        idx, _, _, phases = _screen_indices(data, sites[:, None], devices, 60, min(8, len(sites)))
        options.smallmol = True
        result = dm.run(options, data, seed_phases=phases)
        print("Selected starting site (fractional)", *sites[idx[result["winner_index"]]])
        return
    if args.site:
        sites[:, 1] = .25
        trials = np.arange(96)
        probes = phase_probes(data.hkl, 718031+trials, np.where(trials % 2 == 0, .03, .01))
    else:
        sites = single_sites(data.cell)
        trials = np.arange(4)
        probes = phase_probes(data.hkl, 90313+trials, np.full(4, .03))
    best = None
    for start in range(0, len(sites), 512):
        block = sites[start:start+512, None, :]
        xyz, ids = np.repeat(block, len(trials), axis=0), np.tile(trials, len(block))
        if not args.site:
            selected, *_ = _screen_indices(data, xyz, devices, 60, min(96, len(xyz)), (probes, ids))
            xyz, ids = xyz[selected], ids[selected]
        idx, cc, _, phases = _screen_indices(data, xyz, devices, 160, min(8, len(xyz)), (probes, ids))
        print(f"Single sites {start+len(block)}/{len(sites)}, best medium E correlation {cc[0]:.4f}", flush=True)
        if best is None or cc[0] > best[0]:
            best = cc[0], xyz[idx, 0], phases
        if cc[0] > .28:
            break
    result = dm.run(options, data, seed_phases=best[2])
    print("Selected starting site (fractional)", *best[1][result["winner_index"]])


if __name__ == "__main__":
    main()
