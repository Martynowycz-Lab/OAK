"""Regression tests for 3-fold working-reflection CV, outer FreeR invariance, and neutron signed DM."""
import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np

from oak import dm
from oak.core import load_reflections


class ThreeFoldCVAndNeutronTests(unittest.TestCase):
    def test_work_fold_is_disjoint_free_isolated_and_metric_orbit_invariant(self):
        path = Path(__file__).resolve().parents[1] / "examples_data/crambin_neutron_4fc1.mtz"
        data = load_reflections(path, "neutron", dmin=2.0)
        folds = data.work_fold
        self.assertIsNotNone(folds)
        self.assertEqual(len(folds), len(data.hkl))
        # Outer FreeR reflections are never assigned to any working fold.
        self.assertTrue(np.all(folds[~data.work_mask] == -1))
        # Working folds 0, 1, 2 partition ~15% of working reflections (~5% each), disjointly.
        for k in (0, 1, 2):
            frac_k = float(np.sum(folds == k)) / float(np.sum(data.work_mask))
            self.assertGreater(frac_k, 0.03)
            self.assertLess(frac_k, 0.07)
        # Hidden P1 lattice symmetry cannot split metric equivalents across folds.
        m = gemmi.Mtz(with_base=True)
        m.spacegroup = gemmi.SpaceGroup("P 1")
        m.set_cell_for_all(gemmi.UnitCell(12, 10, 8, 90, 90, 90))
        m.add_dataset("obs")
        m.add_column("FP", "F")
        m.add_column("SIGFP", "Q")
        rows = [[2, 5, 3, 90, 1], [-2, 5, 3, 150, 1]] + [[i, 1, 2, 30 + i, 1] for i in range(1, 30)]
        m.set_data(np.array(rows, dtype="f"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "p1_sym.mtz")
            m.write_to_file(str(p))
            d_p1 = load_reflections(p, sg_str="P 1")
            self.assertEqual(int(d_p1.work_fold[0]), int(d_p1.work_fold[1]))

    def test_outer_free_amplitudes_do_not_affect_cv_or_phased_output(self):
        src = Path(__file__).resolve().parents[1] / "examples_data/crambin_neutron_4fc1.mtz"
        d_clean = load_reflections(src, "neutron", dmin=2.6)
        with tempfile.TemporaryDirectory() as tmp:
            pert_mtz = Path(tmp, "perturbed_free.mtz")
            m = gemmi.read_mtz_file(str(src))
            free = m.column_with_label("FreeR_flag").array == 0
            m.column_with_label("FP").array[free] *= 1e6
            m.write_to_file(str(pert_mtz))
            out_a, out_b = Path(tmp, "a.mtz"), Path(tmp, "b.mtz")
            args_a = dm.build_parser().parse_args([str(src), "-d", "--dmin", "2.6", "--random", "--trials", "1", "--cycles", "6", "--device", "cpu", "-o", str(out_a)])
            args_b = dm.build_parser().parse_args([str(pert_mtz), "-d", "--dmin", "2.6", "--random", "--trials", "1", "--cycles", "6", "--device", "cpu", "-o", str(out_b)])
            res_a, res_b = dm.run(args_a), dm.run(args_b)
            self.assertAlmostEqual(res_a["cv_3fold_cc"], res_b["cv_3fold_cc"], places=6)
            self.assertAlmostEqual(res_a["mean_fold_phase_cons"], res_b["mean_fold_phase_cons"], places=6)
            ma, mb = gemmi.read_mtz_file(str(out_a)), gemmi.read_mtz_file(str(out_b))
            for col in ("PHIOUT", "WTOUT", "FWT", "E_OBS"):
                np.testing.assert_array_equal(ma.column_with_label(col).array, mb.column_with_label(col).array)
            np.testing.assert_array_equal(ma.column_with_label("PHIOUT").array[~d_clean.work_mask], 0.0)
            np.testing.assert_array_equal(ma.column_with_label("WTOUT").array[~d_clean.work_mask], 0.0)

    def test_single_start_shuffled_noise_has_low_cv_and_no_solution(self):
        src = Path(__file__).resolve().parents[1] / "examples_data/tyrosine_p1.mtz"
        with tempfile.TemporaryDirectory() as tmp:
            shuf_mtz = Path(tmp, "tyr_shuf.mtz")
            m = gemmi.read_mtz_file(str(src))
            rng = np.random.default_rng(1234)
            for lbl in ("FP", "SIGFP"):
                arr = m.column_with_label(lbl).array
                m.column_with_label(lbl).array[:] = arr[rng.permutation(len(arr))]
            m.write_to_file(str(shuf_mtz))
            out_mtz = Path(tmp, "out.mtz")
            args = dm.build_parser().parse_args([str(shuf_mtz), "-e", "--random", "--trials", "2", "--cycles", "24", "--smallmol", "--device", "cpu", "-o", str(out_mtz)])
            res = dm.run(args)
            self.assertEqual(res["status"], "NO SOLUTION FOUND")
            self.assertLess(res["cv_3fold_cc"], 0.25)

    def test_map_out_and_positive_only_ablation(self):
        src = Path(__file__).resolve().parents[1] / "examples_data/crambin_neutron_4fc1.mtz"
        with tempfile.TemporaryDirectory() as tmp:
            out_s, out_p = Path(tmp, "s.mtz"), Path(tmp, "p.mtz")
            map_s = Path(tmp, "s.ccp4")
            res_s = dm.run(dm.build_parser().parse_args([str(src), "-d", "--dmin", "2.8", "--random", "--trials", "1", "--cycles", "5", "--export-pos-skel", "--map-out", str(map_s), "--device", "cpu", "-o", str(out_s)]))
            res_p = dm.run(dm.build_parser().parse_args([str(src), "-d", "--dmin", "2.8", "--random", "--trials", "1", "--cycles", "5", "--positive-only", "--device", "cpu", "-o", str(out_p)]))
            self.assertTrue(res_s["signed_density"])
            self.assertFalse(res_p["signed_density"])
            self.assertTrue(map_s.is_file())
            self.assertGreater(map_s.stat().st_size, 1024)
            self.assertIn("cv_3fold_cc", res_s)
            self.assertIn("mean_fold_phase_cons", res_s)
