"""Regression checks for hidden symmetry, free-set isolation, and GPU search geometry."""
from pathlib import Path
import tempfile
import unittest

import gemmi
import numpy as np
import torch

from oak.capture import _screen_indices, screen_pairs
from oak.core import _orbit_hash_u32, fft_r2c, ifft_c2r, load_reflections, optimal_grid_shape
from oak.dm import OakDMEngine, _prepare_seed_fcs, build_parser
from oak.one import phase_probes
from oak.patterson import minimum_seeds
from oak.peak import _atoms_to_st, _site_factors
from oak.seed import _cheshire_axes, _pose_rmsd
from oak.sym import _best_origin_for_sg, _compute_rot_cc_maps, _laue_residual, _work_absences


class ColdPhasing(unittest.TestCase):
    def test_unmeasured_screw_absences_supply_no_evidence(self):
        h = np.array([[1, 1, 2], [2, 3, 1], [0, 2, 0]], dtype="i")
        for group in ("P 2", "P 21"):
            self.assertEqual(_work_absences(h, np.ones(3), gemmi.SpaceGroup(group).operations()), (0, 0., 0))
        self.assertEqual(_work_absences(np.array([[0, 1, 0]], dtype="i"), np.zeros(1),
                                        gemmi.SpaceGroup("P 21").operations()), (0, 0., 1))

    def test_origin_search_recovers_shifted_screw_density(self):
        for group in ("P 21 21 21", "P 31"):
            sg = gemmi.SpaceGroup(group)
            rho = np.zeros((36, 36, 36))
            rotations = [tuple(map(tuple, np.array(op.rot) // op.DEN)) for op in sg.operations()]
            for op in sg.operations():
                for j, x in enumerate(([2, 5, 11], [3, 7, 4], [8, 1, 14]), 1):
                    xyz = np.array(op.apply_to_xyz(np.array(x) / 36))
                    rho[tuple(np.rint(36 * xyz).astype(int) % 36)] += j
            maps = _compute_rot_cc_maps(np.roll(rho, (5, 9, 7), (0, 1, 2)), "electron", rotations)
            _, _, weakest = _best_origin_for_sg(sg, maps, rho.shape)
            self.assertGreater(weakest, .97)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Metal")
    def test_metal_fft_preserves_asymmetric_density(self):
        for nz in (15, 16):
            rho = torch.zeros(2, 12, 10, nz)
            rho[0, 2, 3, 4], rho[1, 6, 5, 7] = 1., -2.
            spec = torch.fft.rfftn(rho, dim=(-3, -2, -1))
            torch.testing.assert_close(fft_r2c(rho.to("mps")).cpu(), spec, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ifft_c2r(spec.to("mps"), rho.shape[-3:]).cpu(), rho, atol=1e-5, rtol=1e-5)

    def test_single_atom_phase_probes_are_order_independent_and_free_safe(self):
        path = Path(__file__).resolve().parents[1] / "examples_data/crambin_9pis_0p85A.mtz"
        data = load_reflections(path, "electron", dmin=3.)
        probes = phase_probes(data.hkl, [17, 29], [.03, .01])
        np.testing.assert_array_equal(probes[:, ::-1], phase_probes(data.hkl[::-1], [17, 29], [.03, .01]))
        sites = np.full((2, 1, 3), .17, dtype=np.float32)
        args = (data, sites, [torch.device("cpu")], 4, 2, (probes, np.arange(2)))
        first = _screen_indices(*args)
        self.assertFalse(np.array_equal(first[3][0], first[3][1]))
        data.fp[~data.work_mask] = 1e6
        for before, after in zip(first, _screen_indices(*args)):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(first[3][:, ~data.work_mask], 0.)

    def test_hidden_symmetry_cannot_split_a_metric_orbit(self):
        cell = gemmi.UnitCell(12, 10, 8, 90, 90, 90)
        metric = gemmi.find_lattice_symmetry(cell, "P", .2)
        h = np.array([[2, 5, 3], [-2, 5, 3], [2, -5, 3], [2, 5, -3]], dtype="i")
        keys = _orbit_hash_u32(metric, h)
        np.testing.assert_equal(keys, keys[0])
        sg = gemmi.SpaceGroup("P 21 21 21")
        unique = gemmi.make_miller_array(cell, sg, 1.6)
        self.assertEqual(_laue_residual(unique, np.ones(len(unique)), sg), (0., 0))

    def test_observations_not_expanded_by_header(self):
        cell = gemmi.UnitCell(12, 10, 8, 90, 90, 90)
        m = gemmi.Mtz(with_base=True)
        m.spacegroup = gemmi.SpaceGroup("P 21 21 21")
        m.set_cell_for_all(cell)
        m.add_dataset("observed")
        m.add_column("FP", "F")
        m.add_column("SIGFP", "Q")
        m.set_data(np.array([[2, 5, 3, 90, 1], [-2, 5, 3, 150, 1]] +
                            [[i, 1, 2, 30+i, 1] for i in range(1, 16)], dtype="f"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "measured.mtz")
            m.write_to_file(str(path))
            d = load_reflections(path, sg_str="P 1")
            np.testing.assert_equal(d.fp[:2], [90, 150])
            self.assertEqual(d.train_mask[0], d.train_mask[1])
            self.assertEqual(d.free_flag[0], d.free_flag[1])

    def test_patterson_uses_training_rows_only(self):
        example = Path(__file__).resolve().parents[1] / "examples_data/tyrosine_p1.mtz"
        data = load_reflections(example)
        before = minimum_seeds(data, 4)
        data.e_pxrd[~data.train_mask] = 1e6
        np.testing.assert_array_equal(minimum_seeds(data, 4), before)

    def test_deep_search_quarantines_outer_amplitudes(self):
        example = Path(__file__).resolve().parents[1] / "examples_data/crambin_9pis_0p85A.mtz"
        data = load_reflections(example, "electron", dmin=3.)
        poses = np.array([[[.08,.22,.05],[.13,.28,.07]], [[.2,.2,.3],[.25,.25,.3]]], dtype="f")
        def screen():
            return screen_pairs(data, poses, [torch.device("cpu")], 3, 2)
        first = screen()
        data.fp[~data.work_mask] = 1e8
        for a, b in zip(first, screen()):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(first[3][:, ~data.work_mask], 0.)
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp, "bank.npz")
            fields = dict(phases_deg=first[3], hkl=data.hkl, cell=data.cell.parameters,
                          spacegroup=data.sg.xhm(), radiation=data.radiation, work_mask=data.work_mask)
            np.savez(bank, **fields)
            args = build_parser().parse_args([str(example), "-e", "--seeds", str(bank), "-o", "unused.mtz"])
            fc, n, _ = _prepare_seed_fcs(args, data)
            self.assertEqual(n, 2)
            np.testing.assert_array_equal(fc[:, ~data.work_mask], 0.)
            fields["radiation"] = "neutron"
            np.savez(bank, **fields)
            with self.assertRaisesRegex(ValueError, "radiation"):
                _prepare_seed_fcs(args, data)

    def test_fourier_roundtrip_and_neutron_gate(self):
        path = Path(__file__).resolve().parents[1] / "examples_data/crambin_neutron_4fc1.mtz"
        d = load_reflections(path, "neutron", dmin=3.)
        shape = optimal_grid_shape(d.cell, d.sg, d.d_min)
        engines = [OakDMEngine(d, shape, torch.device("cpu"), .37, False, False,
                               "atomic", positive_only=flag) for flag in (False, True)]
        engine = engines[0]
        rng = torch.Generator().manual_seed(53)
        fc = torch.randn(1, len(d.fp), generator=rng, dtype=torch.complex64)
        amp, phi = engine.norm_ec(fc)
        fc = torch.polar(amp, phi)
        rho = engine.lattice_to_map(fc)
        torch.testing.assert_close(engine.map_to_lattice(rho), fc, atol=3e-5, rtol=1e-4)
        signed, positive = [e._modify_map(rho, 12, torch.tensor([.2]), None)[0] for e in engines]
        self.assertLess(float(signed.min()), 0)
        low = rho < rho.mean()
        self.assertEqual(float(positive[low].max() - positive[low].min()), 0.0)
        self.assertGreater(float(signed[low].std()), 0.0)

    def test_distinct_fragment_rotations_and_trigonal_search_range(self):
        one = np.array([[.1, .2, .3], [.2, .2, .3], [.3, .2, .3]])
        other = one[:, [1,0,2]]
        self.assertGreater(_pose_rmsd(one, other, np.eye(3)[None], np.zeros((1,3)), 20*np.eye(3)), 2.)
        cell = gemmi.UnitCell(30, 30, 40, 90, 90, 120)
        x,y,z = _cheshire_axes(cell, gemmi.SpaceGroup("P 31"))
        self.assertGreater(min(x.max(), y.max()), .9)
        self.assertEqual(len(z), 1)

    def test_sharp_neutron_site_uses_direct_structure_factors(self):
        path = Path(__file__).resolve().parents[1] / "examples_data/crambin_neutron_4fc1.mtz"
        d = load_reflections(path, "neutron", dmin=1.5)
        xyz = [.123, .298, .439]
        atoms = [dict(name="N1", element="N", frac=xyz, b_iso=.08, occ=1.)]
        fc = _site_factors(_atoms_to_st(atoms, d.cell, d.sg), d)
        images = np.array([op.apply_to_xyz(xyz) for op in d.sg.operations()])
        scattering = gemmi.Element("N").neutron92.calculate_sf(0.)
        expected = scattering * np.exp(-.08*d.s2) * np.exp(2j*np.pi*(d.hkl@images.T)).sum(1)
        np.testing.assert_allclose(fc, expected, rtol=2e-5, atol=2e-5)

    def test_touching_shelx_fields_preserve_negative_intensities(self):
        args = dict(cell_vals=[16,15,14,90,90,90], sg_str="P 1")
        with tempfile.TemporaryDirectory() as tmp:
            fixed = Path(tmp, "reflections.hkl")
            fixed.write_text(f'{2:4}{-3:4}{1:4}{-2.0:8.2f}{12345.67:8.2f}\n   0   0   0\n')
            result = load_reflections(fixed, **args)
            fixed.write_text("2 -3 1 -2.00 12345.67\n0 0 0 0 0\n")
            compare = load_reflections(fixed, **args)
            np.testing.assert_equal(result.fp, compare.fp)
            np.testing.assert_equal(result.sigfp, compare.sigfp)
            fixed.write_text("2 -3 1 wrong 12345.67\n")
            with self.assertRaisesRegex(ValueError, "Malformed SHELX"):
                load_reflections(fixed, **args)
