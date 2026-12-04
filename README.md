# OAK (Oscillating Atomic Kernel)

**OAK** is a GPU- and Apple-Metal-accelerated crystallographic direct-phasing and signed dynamic density modification (DDM) suite built in PyTorch, Gemmi, and NumPy. Inspired by ACORN, it supports **X-ray (`-x`)**, **Neutron (`-d`)**, and **Electron (`-e`)** diffraction across CUDA GPUs, Apple Silicon Metal (`mps`), and CPU.

For atomic-resolution neutron macromolecular crystallography, OAK implements a smooth real-space density modification curve paired with a radial covalent X–¹H shell mask and internal three-fold cross-validation to preserve physically negative ¹H nuclear scattering peaks during *ab initio* phase extension.

## Installation

```bash
git clone https://github.com/Martynowycz-Lab/OAK.git
cd OAK
python -m pip install -e .
```

**Dependencies:** `python >= 3.10`, `numpy >= 1.24`, `gemmi >= 0.6.5`, `torch >= 2.0`.

## Command-Line Suite

Every subcommand accepts `--help` and can be run directly (`oak-<cmd>`) or via `oak <cmd>`:

| Command | Purpose |
| :--- | :--- |
| `oak-dm` | Signed/unsigned GPU DDM phase extension with 3-fold working cross-validation |
| `oak-seed` | *Ab initio* secondary-structure, disulfide, and heavy-atom fragment placement |
| `oak-prep` | Reflection inspection, normalization, anisotropy correction, and P1 expansion |
| `oak-solve` | Cold P1 phasing, symmetry discovery, and small-molecule site picking |
| `oak-one` | Single-atom phasing for P2₁ and P2₁2₁2₁ electron diffraction |
| `oak-polish` | Model-assisted residual phase polishing (`-x` / `-d` / `-e`) |
| `oak-debias` | Symmetry-invariant Composite-OMIT + SOI phase-bias erasure and decoy pruning |
| `oak-sym` | Post-P1 space-group and origin discovery |
| `oak-peak` | Small-molecule peak building and macromolecular H/D/heavy omit peak finding |

## Quick Start

Run signed neutron DDM starting from placed heavy-atom fragment coordinates:

```bash
oak-dm -d work.mtz --pdb seed_fragments.pdb -o oak_signed.mtz --json-out metrics.json
```

Run *ab initio* fragment placement + phase extension on deposited crambin neutron data:

```bash
oak-seed -d examples_data/4fc1-sf.cif --mode helix --copies 2 --exhaustive -o helices.pdb --phased-out crambin_phased.mtz
```

Run the test suite:

```bash
pytest tests -v
```

See [`USER_MANUAL.md`](USER_MANUAL.md) for full CLI flags and workflow documentation, and [`LICENSE`](LICENSE) (MIT License) for licensing terms.
