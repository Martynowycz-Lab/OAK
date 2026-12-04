"""Phase small-molecule observations in P1, identify symmetry and locate atoms."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oak import dm, peak, sym
from oak.core import add_common_io_args, load_reflections


def main(argv=None):
    parser = argparse.ArgumentParser(prog="oak-solve", description=__doc__)
    add_common_io_args(parser)
    parser.add_argument("-o", "--out", default="oak_solution", help="Output directory")
    parser.add_argument("--start", choices=("dual", "random", "patterson"), default="dual")
    parser.add_argument("--trials", type=int, default=64, help="Number of starts per source")
    parser.add_argument("--cycles", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--formula", help="Chemical formula for site picking")
    parser.add_argument("--z", type=float, default=0, help="Formula units per cell with --formula")
    a = parser.parse_args(argv)
    if not a.ins and Path(a.hklin).suffix.lower() == ".hkl":
        sibling = Path(a.hklin).with_suffix(".ins")
        if sibling.is_file():
            a.ins = str(sibling)
    out = Path(a.out)
    names = ("p1.mtz", "phased.mtz", "atoms.pdb", "atoms.cif", "dm.json", "sym.json", "sites.json", "result.json")
    inputs = {Path(v).resolve() for v in (a.hklin, a.ins) if v}
    if any((out / name).resolve() in inputs for name in names):
        parser.error("Choose an output directory separate from the input files")
    out.mkdir(parents=True, exist_ok=True)
    flags = [{"xray": "-x", "neutron": "-d", "electron": "-e"}[a.radiation],
             "--free-val", str(a.free_val), "--device", a.device]
    data = load_reflections(a.hklin, a.radiation, a.dmin, a.cell, "P 1", a.ins,
                            a.free_col, a.free_val, hklf3=a.hklf3)
    composition = ["--formula", a.formula, "--z", str(a.z)] if a.formula else []
    if a.ins and not a.formula:
        composition = ["--ins", a.ins]
    override = ["--sg-override", a.sg] if a.sg else []
    with TemporaryDirectory(dir=out) as stage:
        files = {name: str(Path(stage) / name) for name in names}
        opts = dm.build_parser().parse_args([a.hklin, *flags, "--" + a.start, "--smallmol",
            "--trials", str(a.trials), "--cycles", str(a.cycles), "--seed", str(a.seed), "-o", files["p1.mtz"]])
        metrics = dm.run(opts, data)
        metrics["output_mtz"] = str(out / "p1.mtz")
        Path(files["dm.json"]).write_text(json.dumps(metrics, indent=2, allow_nan=False))
        sym.main([files["p1.mtz"], *flags, *override, "-o", files["phased.mtz"], "--json-out", files["sym.json"]])
        peak.main([files["phased.mtz"], *flags, "--smallmol", *composition, "--lsq", "15",
                   "-o", files["atoms.pdb"], "--cif-out", files["atoms.cif"], "--json-out", files["sites.json"]])
        group = json.loads(Path(files["sym.json"]).read_text())
        model = json.loads(Path(files["sites.json"]).read_text())
        summary = dict(input=a.hklin, amplitude_status=metrics["status"], free_amplitude_cc=metrics["free_amplitude_cc"],
                       selected_start=metrics["winner_start"], space_group=group["selected_spacegroup"],
                       symmetry_evidence=group["evidence"], sites=len(model["atoms"]), heavy_sites=model["n_heavy"],
                       model_residuals=model["rfactors_final"])
        Path(files["result.json"]).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name in names:
            Path(files[name]).replace(out / name)
    print(f"{metrics['status']} | {summary['space_group']} | {summary['heavy_sites']} heavy sites | {out}")


if __name__ == "__main__":
    main()
