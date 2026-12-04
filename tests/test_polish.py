import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np
import torch

from oak.core import calc_structure_factors, load_reflections
from oak.polish import main, polish

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples_data'


def model(data):
    st = gemmi.Structure()
    st.cell, st.spacegroup_hm = data.cell, data.sg.xhm()
    chain, residue = gemmi.Chain('A'), gemmi.Residue()
    residue.name, residue.seqid = 'ASN', gemmi.SeqId(1, ' ')
    for name, element, xyz, b in [('N','N',(2.,3.,4.),8.43), ('CA','C',(3.4,3.,4.),1.43),
                                  ('H','H',(1.2,3.,4.),8.), ('D','D',(2.,3.9,4.),8.)]:
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos, atom.b_iso = name, gemmi.Element(element), gemmi.Position(*xyz), b
        residue.add_atom(atom)
    chain.add_residue(residue)
    m = gemmi.Model('1')
    m.add_chain(chain)
    st.add_model(m)
    st.setup_cell_images()
    return st


class FinishedMaps(unittest.TestCase):
    def test_blur_unblur_agrees_with_direct_sum(self):
        data = load_reflections(EXAMPLES/'crambin_xray_1ejg_0p85A.mtz', 'xray')
        st = model(data)
        # Deposited 1EJG Arg10 NH2 tensor. A negative principal value breaks an unblurred real-space kernel.
        st[0][0][0][0].aniso = gemmi.SMat33f(.1708,.0931,.0562,-.0265,.0514,-.1062)
        x = calc_structure_factors(st, data)
        idx = np.arange(0,len(x),151)
        calc = gemmi.StructureFactorCalculatorX(st.cell)
        direct = np.array([calc.calculate_sf_from_model(st[0], h) for h in data.hkl[idx]])
        self.assertTrue(np.isfinite(x).all())
        self.assertLess(np.linalg.norm(x[idx]-direct)/np.linalg.norm(direct), .001)

    def test_omit_is_deterministic_and_free_rows_do_not_change_maps(self):
        source = EXAMPLES/'crambin_neutron_4fc1.mtz'
        data = load_reflections(source, 'neutron', dmin=3.)
        st = model(data)
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            st.write_pdb(str(work/'full.pdb'))
            st.remove_hydrogens()
            st.write_pdb(str(work/'omit.pdb'))
            args = ['-d',str(source),'--dmin','3','--device','cpu']
            main(args+['--pdb',str(work/'full.pdb'),'--omit-h','-o',str(work/'a.mtz')])
            main(args+['--pdb',str(work/'omit.pdb'),'-o',str(work/'b.mtz')])
            a,b = [gemmi.read_mtz_file(str(work/n)) for n in ('a.mtz','b.mtz')]
            np.testing.assert_array_equal(a.array,b.array)
            for label in ('PHIOUT','E_OBS','WTOUT','FWT','DELFWT','PHDELWT','HDELWT'):
                np.testing.assert_array_equal(a.column_with_label(label).array[~data.work_mask],0.)
        calculated = polish(data, st, torch.device('cpu'))
        data.fp[~data.work_mask] *= 1000
        data.sigfp[~data.work_mask] *= 100
        for old,new in zip(calculated,polish(data,st,torch.device('cpu'))):
            np.testing.assert_array_equal(old,new)
