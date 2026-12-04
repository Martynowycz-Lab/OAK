"""Regression checks for observation selection, held-out rows, and signed map phases."""
import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np

from oak.core import load_reflections, write_phased_mtz
from oak.dm import _free_amplitude_cc


class PhasingIO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data.mtz"

    def test_measured_i_uses_paired_sigma(self):
        m = gemmi.Mtz(with_base=True)
        m.spacegroup = gemmi.SpaceGroup("P 1")
        m.set_cell_for_all(gemmi.UnitCell(40, 40, 40, 90, 90, 90))
        m.add_dataset("test")
        for label, kind in [("FC_MODEL", "F"), ("SIGMODEL", "Q"), ("IMEAN", "J"), ("SIGIMEAN", "Q")]:
            m.add_column(label, kind)
        m.set_data(np.array([[i, 1, 0, 333, 90, 100 if i else -2, 2] for i in range(40)], dtype="f"))
        m.write_to_file(str(self.path))
        d = load_reflections(self.path)
        self.assertEqual(len(d.fp), 40)
        np.testing.assert_allclose(d.fp[1:], 10)
        np.testing.assert_allclose(d.sigfp[1:], .1)
        m.remove_column(5)
        m.write_to_file(str(self.path))
        with self.assertRaisesRegex(ValueError, "measured"):
            load_reflections(self.path)

    def test_cif_free_and_asu_expansion(self):
        cif = self.path.with_suffix(".cif")
        cif.write_text("""data_test
_cell.length_a 40
_cell.length_b 30
_cell.length_c 25
_cell.angle_alpha 90
_cell.angle_beta 94
_cell.angle_gamma 90
_symmetry.space_group_name_H-M 'P 1 21 1'
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_refln.F_meas_au
_refln.F_meas_sigma_au
_refln.status
-1 -1 -1 3 1 f
-2 -1 -1 6 1 o
-3 -1 -1 8 1 o
-4 -1 -1 9 1 x
""")
        d = load_reflections(cif, force_p1=True)
        self.assertEqual(d.sg.number, 1)
        self.assertEqual(len(d.fp), 6)
        np.testing.assert_equal(d.fp[~d.work_mask], [3, 3])
        self.assertEqual(_free_amplitude_cc(d, d.fp), None)

    def test_selection_scaling_and_phase_columns(self):
        example = Path(__file__).resolve().parents[1] / "examples_data/crambin_neutron_4fc1.mtz"
        data = load_reflections(example, "neutron")
        m = gemmi.read_mtz_file(str(example))
        m.column_with_label("FP").array[~data.train_mask] *= 10
        m.write_to_file(str(self.path))
        perturbed = load_reflections(self.path, "neutron")
        np.testing.assert_array_equal(data.e_obs[data.train_mask], perturbed.e_obs[data.train_mask])
        phi = np.full(len(data.fp), 30)
        write_phased_mtz(self.path, data, phi, np.ones_like(phi), fwt=data.fp, phwt=phi+180)
        m = gemmi.read_mtz_file(str(self.path))
        for label, expected in [("PHIOUT", 30), ("PHWT", 210)]:
            np.testing.assert_equal(m.column_with_label(label).array, np.where(data.work_mask, expected, 0))
