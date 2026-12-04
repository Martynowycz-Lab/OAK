# OAK

OAK searches measured diffraction data for small fragments, extends phases by dynamic density modification (DDM), and solves small molecules from P1 starts. It uses NumPy, Gemmi and PyTorch. External programs performed the protein tracing and refinement reported in the benchmarks.

## Install and run

Install with `python -m pip install -e .` in the Python environment you use for crystallography. The standalone launcher wrappers live under `bin/`. They use `python3` on PATH or the interpreter in `OAK_PYTHON`. Select electron scattering with `-e`, neutron with `-d`, and X-ray with `-x`. CUDA and Apple Metal selection is automatic. Use `--device cpu` or `--device cuda:0` to choose explicitly.

Each line below is a complete calculation. The fragment searches use the input cell and space group. The small-molecule command starts in P1. Give each run its own output names or directory.

```bash
oak-seed -e examples_data/9pis-sf.cif --deep --top-patterson 4096 -o ss.pdb --phased-out ed.mtz
oak-seed -e careless_0.mtz --dmin .72 --deep -o ss.pdb --phased-out serial.mtz
oak-seed -d examples_data/4fc1-sf.cif --mode helix --copies 2 --exhaustive -o helices.pdb --phased-out neutron.mtz
oak-seed -d observed.mtz --mode strand --length 4 --exhaustive -o sheet.pdb --phased-out sheet.mtz
oak-dm -d observed.mtz --pdb placed.pdb -o extended.mtz
oak-solve -d examples_data/neutron_tgs_p1.hkl -o tgs
oak-solve -e XDS_ASCII.HKL --formula 'C9 H11 N O3' --z 4 -o tyrosine
oak-solve -x examples_data/xray_tmp_hydrate_p1.hkl -o hydrate
```

## Fragment search

`oak-one careless_0.mtz --dmin .72 -o phased.mtz` searches the native P2₁ SerialED observations with one atom per trial. To start at a supplied site, insert its single-atom PDB after the MTZ filename. The blind search samples a 0.15 Å grid in x,z, fixes the free b-axis origin, and tests four small acentric phase perturbations per position. It reports the selected fractional site and writes `E_OBS/PHIOUT` for viewing the map.

`oak-one observations.mtz -o phases.mtz` also phases small-molecule electron data in standard P2₁2₁2₁. It tries eight inequivalent single sites, runs density modification on each and writes phases from the selected run. Use `--device cpu` to request the CPU.

`oak-seed` defaults to one ideal disulfide of length 2.04 Å. It ranks candidate centers and 56 unoriented bond directions using the working Patterson map, screens the best 2,400 with short GPU DDM, refines survivors and writes a multi-model seed PDB. Add `--exhaustive` to run the initial short DDM stage on every sampled pair. In the 9PIS P21 cell this means 68,544 poses. Later stages retain a shortlist. The fragment supplies neither cysteine identity nor the hand of the protein.

Use `--deep` to give each selected disulfide 120 strong-reflection DDM cycles and carry its best phases into the final extension. This screen ranks poses by their prediction of medium working amplitudes. It uses 16,384 Patterson poses by default. On Toronto SerialED the 4,096-pose shortcut failed in the native cell. It succeeded on deposited 9PIS. Use `--exhaustive --deep` to cover every sampled pair. The seed PDB records the pose bank. Add `--best-out bridge.pdb` alongside `--phased-out` to export the single starting fragment selected by DDM for ACORN or another external program. This file is written for the highest-ranked attempt at any outer score. To reproduce the phased trajectory use `--phased-out`, or save `--bank-out seeds.npz` and pass the bank to `oak-dm --seeds` with the same observations, cutoff and split.

For `--mode helix`, `--mode strand` and `--mode pdb --frag fragment.pdb`, OAK evaluates sampled rotations and symmetry-dependent FFT translation scores, scores and refines rigid poses, and branches for subsequent copies. In P1 the first fragment fixes the origin. `--exhaustive` runs translations for every sampled rotation (48,000 by default). `--n-rot` sets the count. Shortlisting uses the oriented atom positions. The later-copy beam and the translation grid are finite.

`--mode helix --copies 2` uses Ala12 and Ala7. `--lengths 10,8` sets both lengths. `--mode strand --length 4` generates two antiparallel four-residue strands. `--parallel` changes the direction, and `--n-strands 1` gives a single strand. Neutron templates include Cβ and Hα. Real β-sheet twist and register can depart substantially from the ideal template. `--mode atom --element Zn` searches a single atomic site. `--phased-out` screens the resulting poses with full DDM and polishes the selected one. `--json-out run.json` records the selected index (zero-based), search counts, scores and timing.

## Density modification

`oak-dm` accepts one source of starting phases, supplied by `--pdb`, `--seeds` (OAK NPZ bank), `--use-mtz-phases`, `--random`, `--patterson` or `--dual`. Use `--phase-from coarse.mtz` to extend common working phases to a higher-resolution file in the same crystallographic setting. The default protein operator uses clipped positive atomic density weighted by a tanh function on X-ray and neutron data. Neutron mode also retains negative density near positive nuclei. Electron data use the neighborhood-weighted operator. Small-molecule random starts include a charge-flipping stage. Reciprocal-space updates regenerate phases using measured normalized amplitudes and carry the selected trajectory into polishing.

Use `--operator atomic` or `--operator neighborhood` to compare the real-space operators, `--positive-only` to ablate negative neutron density, and `--no-free-lunch` to disable missing-reflection extrapolation. `--cycles` and `--trials` control the search budget. `--map-out` writes a CCP4 map. `--export-pos-skel` writes positive-density tracing coefficients in neutron mode. A reported figure of merit is an algorithmic weight.

Display `E_OBS/PHIOUT` for the normalized map straight out of DDM. The default neutron protein curve weights clipped positive density by `tanh(0.135 z²)`, where `z` is density in map standard deviations. The electron protein operator increases its late exponent as resolution becomes coarser. The X-ray deep disulfide screen uses `z − 2 tanh(z/2)` before the ordinary phase extension.

## Maps from a nearly finished model

`oak-polish` takes one placed model in the observation frame. It keeps the calculated heavy-atom scattering as an anchor and uses 16 signed residual-density updates to adjust phases. To look for hydrogen or deuterium, omit both isotopes from the starting calculation in the same command. This works with X-ray, electron and neutron observations.

```bash
oak-polish -d neutron.mtz --pdb finished.pdb --omit-h -o nuclear.mtz
oak-polish -e microed.mtz --pdb finished.pdb --omit-h -o potential.mtz
oak-polish -x xray.mtz --pdb finished.pdb --omit-h -o electron_density.mtz
```

For an overall normalized map, display `E_OBS/PHIOUT`. For weak-site inspection, display `HDELWT/PHDELWT`, and compare with the ordinary `DELFWT/PHDELWT` difference map. For neutron data, inspect negative contours for H and positive contours for D. The signed difference is the complex measured amplitude at the polished phase minus the shell-scaled starting model. The H weighting emphasizes spatial frequencies where a light atom can be distinguished from the measured residual variance. Its map scale is arbitrary. Normalize maps before comparing contour levels.

The program uses the supplied H/D coordinates when `--omit-h` is absent. Apparent density at such a site includes model information. Omitting the atoms leaves the refinement history of their parent atoms intact. Outer map coefficients are zero. `WTOUT` is a unit work weight in this mode. A substantially incomplete or misplaced structure calls for the fragment-phasing workflow.

## Neutron maps for external building

OAK ends at phased observations and map coefficients. Buccaneer, Phenix, ARP/wARP and ModelCraft can consume appropriately prepared maps. The 4FC1 sequence has Leu25.

To inspect hydrogen, use the signed map. The positive map used by the tracer removes negative neutron density. Current `oak-dm` and `oak-seed --phased-out` outputs contain normalized working `E_OBS` and `PHIOUT`. A normalized atomic map can be written in one command.

```bash
gemmi sf2map -f E_OBS -p PHIOUT --normalize phases.mtz signed_E.map
```

## Small molecules and symmetry

`oak-solve` performs cold P1 phasing, symmetry and origin search, site picking and work-only coordinate/element refinement. The default screens up to 64 random-phase starts and 64 starts derived from three-image Patterson superpositions. Both sources compete on the same selection reflections. Use `--start random` or `--start patterson` to run one source alone. The Patterson uses training observations. Composition enters at site picking. Supply `--formula` with `--z` when known, or `--ins FILE` for SHELX full-cell UNIT and SFAC. A neighboring `.ins` file with the same basename as an HKL is read automatically. `--sg` explicitly overrides space-group selection in this command.

The output directory contains `p1.mtz`, symmetry-averaged `phased.mtz`, `atoms.pdb`, `atoms.cif`, and JSON summaries of each stage. `result.json` reports amplitude support and the source of the symmetry assignment. Small-molecule difference maps and reported residuals use direct atomic structure factors. Site candidates are written even when the search fails. On weak maps they can be chemically wrong. Distinguish the number of peaks produced from the number of independently matched and correctly typed sites.

`oak-sym` tests compatible space-group operations by map correlation over origin shifts, intensity consistency and systematic absences. Use `--from-intensities` for an intensity-only candidate, or `--sg-override` for a known group. A P1 file made by expanding previously merged data already contains the previous intensity symmetry. Use independently integrated observations, scaled in P1 where possible, to test discovery of hidden symmetry. Enantiomorphic alternatives and absolute configuration can require additional evidence.

## Observations, scores and maps

The reader accepts measured F/σ(F) or I/σ(I) pairs from one MTZ dataset or reflection-CIF block. It prints the selected pair. Calculated and map coefficients cannot serve as measured amplitudes. Positive F and sigma and eligible CIF status are required. XDS and SHELX intensity records with finite values and positive sigma are inverse-variance merged before conversion, including negative intensities. The weak-intensity conversion is a smooth positive approximation. `--hklf3` selects amplitude input for SHELX. `--dmin` sets an explicit resolution cutoff.

Training reflections determine the default shell and anisotropy normalization. The deep disulfide screen estimates its isotropic Wilson scale from all working reflections. Its medium-reflection correlations, including the internal selection subset, are search scores. WVal is reused to rank candidates and cycles. Its maximum is a selection score. The program reports the selected solution’s separate shell- and centricity-adjusted outer amplitude CC. The threshold is 0.50. At least 30 usable outer reflections are required. The console distinguishes supported amplitudes, a below-threshold correlation, and insufficient free data. The JSON retains its historical `NO SOLUTION FOUND` value for a below-threshold correlation. These labels describe an amplitude test. Geometry, trace, sequence and element assignments need independent checks. Correct partial maps can fall below the threshold.

`FreeR_flag == 0` is the default outer set. Use `--free-col` and `--free-val` for other conventions. Generated flags use symmetry orbits and, for P1, a 0.2° metric-symmetry tolerance. Supplied flags retain their assignments. A pre-existing split can have a different history. Measured FP/SIGFP remain in exported MTZs for refinement. Candidate phases, weights and map coefficients are zero on free rows. PHIOUT is the phase estimate, WTOUT its weight. PHWT is the phase paired with the nonnegative map magnitude FWT, including any sign flip. Physically omit outer rows from tracer inputs. Positive-density tracing coefficients are derived maps.

## Other single-command tools

```bash
oak-prep -e XDS_ASCII.HKL -o inspected.mtz
oak-sym -e p1_phased.mtz -o symmetrized.mtz
oak-peak -x phased.mtz --formula 'C9 H23 N O2' --z 4 --lsq 15 -o sites.pdb
oak-debias -d observed.mtz --pdb placed.pdb -o omit.mtz
oak-peak -d omit.mtz --pdb placed.pdb -o peaks.pdb --json-out sites.json
```

`oak-prep --p1` explicitly expands the input symmetry. `oak-debias` builds composite-omit maps. `oak-peak` reports backbone amide omit-map z scores. Neutron H/D occupancy refinement requires an explicit scattering/occupancy model. Peak height alone gives no calibrated occupancy. Each program has `--help` and an equivalent `oak <subcommand>`.

## Validation summary

Measured 9PIS MicroED data support phasing from one S–S pair and a complete external sequence trace. On 290 K neutron 4FC1, OAK placed two ideal helices and extended their phases. With the entry-specific sequence and a positive E-map builder, tracing recovered all 46 Cα sites in sequence without manual building (separately refined held-out Rfree 0.350). The deposited neutron file contains merged amplitudes and sigmas; 3U7T contributes room-temperature X-ray data, and 1EJG supplies a cryogenic X-ray comparison.

On 1.10 Å neutron lysozyme, ideal Ala12 and Ala7 followed by OAK DDM and external building produced a 129/129 in-register trace (Cα RMSD 0.138 Å). On the unmodified SerialED 9PIS merge, OAK located Cys16–Cys26 from an ideal pair at 0.72 Å with 0.152 Å sulfur RMSD, 25.0° mean phase error and outer amplitude CC 0.552 (matched 16,384-pose shuffle CC 0.010).
