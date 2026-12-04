import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np

from oak import dm
from oak.core import load_reflections


class NeutronMaps(unittest.TestCase):
    def test_e_map_excludes_outer_reflections(self):
        src = Path(__file__).resolve().parents[1] / "examples_data/4fc1-sf.cif"
        d = load_reflections(src, "neutron", dmin=3.)
        with tempfile.TemporaryDirectory() as tmp:
            phased = Path(tmp, "phased.mtz")
            dm.main([str(src), "-d", "--dmin","3","--random","--trials","1","--cycles","3",
                     "--export-pos-skel","--device","cpu","-o",str(phased)])
            out = gemmi.read_mtz_file(str(phased))
            e = out.column_with_label("E_OBS").array
            np.testing.assert_array_equal(e[~d.work_mask], 0.)
            np.testing.assert_allclose(e[d.work_mask], d.e_obs[d.work_mask])
            self.assertIn("FP_POS", out.column_labels())
            options = dm.build_parser().parse_args([str(src), "-d", "--phase-from", str(phased), "-o", "unused.mtz"])
            extended, n, _ = dm._prepare_seed_fcs(options, d)
            self.assertEqual(n, 1)
            np.testing.assert_array_equal(extended[0, ~d.work_mask], 0.)
            j = np.flatnonzero(~d.work_mask)[0]
            out.column_with_label("FreeR_flag").array[j] = 1
            out.write_to_file(str(phased))
            with self.assertRaisesRegex(ValueError, "used as work"):
                dm._prepare_seed_fcs(options, d)
