# OAK (Oscillating Atomic Kernel)

**OAK** is a set of GPU accelerated crystallographic phasing and dynamic density modification (DDM) scripts built in PyTorch, Gemmi, and NumPy. Inspired by ACORN, it supports **X-ray (`-x`)**, **Neutron (`-d`)**, and **Electron (`-e`)** diffraction. PyTorch natively supports CUDA GPUs, Apple Silicon Metal (`mps`), and CPU. Your installation will dictate how it works. 

## Installation

```bash
git clone https://github.com/Martynowycz-Lab/OAK.git
cd OAK
python -m pip install -e .
```

**Dependencies:** `python >= 3.10`, `numpy >= 1.24`, `gemmi >= 0.6.5`, `torch >= 2.0`.

## Try this before you run anything

```bash
python -c "import torch; print('cuda:', torch.cuda.is_available(), '| mps (Metal):', torch.backends.mps.is_available())"
```

On metal, you should see: 

cuda: False | mps (Metal): True

## Command-Line use

Every subcommand accepts `--help` and can be run by (`oak-<cmd>`) or via `oak <cmd>`:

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

Experimental all-in-one small molecule solver for ED data: 

```bash
oak-solve -e XDS_ASCII.HKL --formula "C18 H20 N2 O4" --z 4 -o sol_default
```

Same thing as above from SHELX style HKL INS

```bash
oak-solve -e data.hkl --ins data.ins -o sol_default
```

You can add '--sg "P 21 21 21" etc before '-o ....' if the space group is known. 

[`LICENSE`](LICENSE) (MIT License)
