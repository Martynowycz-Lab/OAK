"""OAK (Oscillating Atomic Kernel) — Multi-Radiation Crystallographic Phasing CLI Suite."""

from __future__ import annotations

import importlib
import sys

__version__ = "1.0.0"

SUBCOMMANDS = {
    "solve": ("oak.solve", "Cold P1 phasing, symmetry discovery and small-molecule site picking"),
    "prep": ("oak.prep", "Inspect, normalize, anisotropy-level, or P1-expand reflection files (.mtz/.hkl/XDS/.cif)"),
    "seed": ("oak.seed", "Generate ab initio heavy-atom / disulfide / secondary-structure fragment seeds"),
    "one": ("oak.one", "Single-atom phasing of P21 electron diffraction data"),
    "dm": ("oak.dm", "Atomic or neighborhood-weighted density modification with signed neutron density"),
    "polish": ("oak.polish", "Model-assisted phase polishing and signed residual maps"),
    "debias": ("oak.debias", "32-box symmetry-invariant Composite-OMIT + SOI phase-bias erasure & decoy pruning"),
    "sym": ("oak.sym", "Post-P1 space-group & origin discovery or pre-phasing intensity symmetry check"),
    "peak": ("oak.peak", "Radiation-aware small-molecule model builder & macromolecular H/D/heavy omit peak finder"),
}


def _print_help() -> None:
    print(f"OAK v{__version__} — Oscillating Atomic Kernel (-x X-ray | -d Neutron | -e Electron)\n")
    print("Usage: oak <command> [options]  (or invoke oak-<command> directly)\n")
    print("Commands:")
    for cmd, (_, desc) in SUBCOMMANDS.items():
        print(f"  oak-{cmd:<8} {desc}")
    print("\nExamples:")
    print("  oak-prep   -e crambin.mtz -o prepped.mtz")
    print("  oak-seed   -e crambin.mtz --mode ss -o seed.pdb")
    print("  oak-dm     -e crambin.mtz --pdb seed.pdb -o phased.mtz")
    print("  oak-debias -e prok.mtz --pdb mr_template.pdb -o debiased.mtz --prune-out pruned.pdb")
    print("  oak-sym    -d tgs_p1_phased.mtz -o tgs_symm.mtz")
    print("  oak-peak   -d 4fc1.mtz --pdb model.pdb -o hd_peaks.pdb")


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        _print_help()
        return
    if args[0] in ("-V", "--version", "version"):
        print(f"oak {__version__}")
        return
    sub = args[0].removeprefix("oak-")
    if sub not in SUBCOMMANDS:
        sys.stderr.write(f"error: unknown oak subcommand '{args[0]}'. Run 'oak --help' for usage.\n")
        sys.exit(2)
    mod_name, _ = SUBCOMMANDS[sub]
    mod = importlib.import_module(mod_name)
    sys.argv = [f"oak-{sub}", *args[1:]]
    mod.main()
