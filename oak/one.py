"""Single-atom phasing in any space group via Gemmi Cheshire sampling."""
import argparse
from pathlib import Path

import gemmi
import numpy as np

from oak import dm
from oak.capture import _screen_indices
from oak.core import add_common_io_args, get_radiation, load_reflections, select_devices


def phase_probes(hkl, seeds, widths):
    # The same HKL receives the same perturbation regardless of row order or GPU count.
    order = np.lexsort(hkl.T[::-1])
    shifts = np.empty((len(seeds), len(order)), dtype=np.float32)
    for row, seed, width in zip(shifts, seeds, widths):
        row[order] = np.random.default_rng(seed).normal(0, width, len(order))
    return shifts


def asu_sites(cell, sg, step=0.15, smallmol=False):
    """Cover inequivalent origin-fixed positions in the Gemmi asymmetric brick for any space group."""
    delta = np.rint([np.array(op.rot, float) / op.DEN - np.eye(3) for op in sg.operations()]).astype(int)
    brick = gemmi.find_asu_brick(sg)
    n_free = sum(delta[:, :, j].any() for j in range(3))
    axes = []
    for j, length in enumerate((cell.a, cell.b, cell.c)):
        col = delta[:, :, j]
        if not col.any():
            axes.append(np.array([0.25], dtype=np.float32))
            continue
        span = min(brick.size[j] / gemmi.Op.DEN, 0.5 if np.all(col % 2 == 0) else 1.0)
        n = 2 if (smallmol and span <= 0.5) else (4 if smallmol else max(8, min(20 if n_free == 3 else 48, round(length * span / step))))
        axes.append(((np.arange(n, dtype=np.float32) + 0.5) * (span / n)).astype(np.float32))
    sites = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    return sites[np.random.default_rng(100639).permutation(len(sites))]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="oak-one", description=__doc__)
    add_common_io_args(parser)
    parser.add_argument("site", nargs="?", help="Optional one-atom PDB in the observation cell")
    parser.add_argument("--smallmol", action="store_true", help="Use coarse Cheshire sampling and small-molecule DM")
    parser.add_argument("--step", type=float, default=0.15, help="Macromolecular grid step in Angstroms (default: 0.15)")
    parser.add_argument("-o", "--out", required=True)
    args = parser.parse_args(argv)
    if any(Path(args.out).resolve() == Path(f).resolve() for f in (args.hklin, args.site) if f):
        parser.error("Use a separate output path")
    rad = get_radiation(args)
    data = load_reflections(args.hklin, rad, dmin=args.dmin, cell_vals=args.cell, sg_str=args.sg,
                            ins_path=args.ins, free_col=args.free_col, free_val=args.free_val, hklf3=args.hklf3)
    devices = select_devices(args.device)
    smallmol = args.smallmol or data.cell.volume < 4000.0
    flag = {"xray": "-x", "neutron": "-d", "electron": "-e"}[rad]
    options = dm.build_parser(require_seed=False).parse_args([flag, args.hklin, "--device", str(devices[0]), "-o", args.out])
    options.smallmol = smallmol
    if args.site:
        st = gemmi.read_structure(args.site)
        atoms = [a for model in st for chain in model for residue in chain for a in residue]
        if len(atoms) != 1 or (st.cell.is_crystal() and not st.cell.is_similar(data.cell, .001, .05)):
            parser.error("Supply exactly one atom in the observation cell")
        sites = np.array([list(data.cell.fractionalize(atoms[0].pos))], dtype=np.float32)
        trials = np.arange(96)
        probes = phase_probes(data.hkl, 718031 + trials, np.where(trials % 2 == 0, .03, .01))
    else:
        sites = asu_sites(data.cell, data.sg, args.step, smallmol=smallmol)
        n_tr = 8 if len(sites) == 1 else (1 if smallmol else 4)
        trials = np.arange(n_tr)
        probes = phase_probes(data.hkl, 90313 + trials, np.full(n_tr, .03)) if n_tr > 1 else None
    best = None
    pack = (probes, None) if probes is not None else None
    for start in range(0, len(sites), 512):
        block = sites[start:start + 512, None, :]
        xyz = np.repeat(block, len(trials), axis=0)
        ids = np.tile(trials, len(block))
        if pack is not None and not args.site and len(xyz) > 96:
            sel, *_ = _screen_indices(data, xyz, devices, 60, 96, (probes, ids))
            xyz, ids = xyz[sel], ids[sel]
        idx, cc, _, phases = _screen_indices(data, xyz, devices, 160 if not smallmol else 60, min(8, len(xyz)), (probes, ids) if probes is not None else None)
        if best is None or cc[0] > best[0]:
            best = cc[0], xyz[idx, 0], phases
        if cc[0] > .28:
            break
    result = dm.run(options, data, seed_phases=best[2])
    print("Selected starting site (fractional)", *best[1][result["winner_index"]])


if __name__ == "__main__":
    main()
