#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
import numpy
from pyscf import gto, scf, dft
from pyscf.prop.polarizability import uhf, uks


def _hyper_vs_finite_field(testcase, mol, xc, h=5e-4):
    '''Analytic beta[:,:,z] and the central-difference d(alpha)/dF_z'''
    mf = dft.UKS(mol)
    mf.xc = xc
    mf.grids.atom_grid = (50, 194)
    mf.grids.prune = None
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    testcase.assertTrue(mf.converged)
    dm0 = mf.make_rdm1()
    hcore = mf.get_hcore()

    def polar():
        p = uks.Polarizability(mf)
        p.conv_tol = 1e-11
        return p

    beta = polar().hyper_polarizability()[:,:,2]

    charges = mol.atom_charges()
    coords = mol.atom_coords()
    charge_center = charges.dot(coords) / charges.sum()
    with mol.with_common_orig(charge_center):
        rz = mol.intor_symmetric('int1e_r', comp=3)[2]
    alpha = []
    for sign in (1, -1):
        mf.get_hcore = lambda *args, sign=sign: hcore + sign * h * rz
        mf.kernel(dm0=dm0)
        testcase.assertTrue(mf.converged)
        alpha.append(polar().polarizability())
    return beta, (alpha[0] - alpha[1]) / (2 * h)


class KnowValues(unittest.TestCase):
    # issue pyscf/properties#18: missing third-order XC kernel contribution
    def test_hyper_polarizability_lda_vs_finite_field(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                    basis='sto-3g', verbose=0)
        beta, ref = _hyper_vs_finite_field(self, mol, 'LDA,VWN')
        # without the kxc term, beta_zzz is off by ~0.0955
        self.assertAlmostEqual(abs(beta - ref).max(), 0, delta=2e-5)

    def test_hyper_polarizability_gga_open_shell_vs_finite_field(self):
        mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g',
                    charge=1, spin=1, verbose=0)
        beta, ref = _hyper_vs_finite_field(self, mol, 'PBE')
        self.assertAlmostEqual(beta[2,2], ref[2,2], delta=2e-5)

    def test_hyper_polarizability_mgga_vs_finite_field(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                    basis='sto-3g', verbose=0)
        beta, ref = _hyper_vs_finite_field(self, mol, 'TPSS')
        self.assertAlmostEqual(abs(beta - ref).max(), 0, delta=5e-5)

    def test_xc_kernel3_vanishes_for_hf(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                    basis='sto-3g', charge=1, spin=1, verbose=0)
        mf_hf = scf.UHF(mol)
        mf_hf.conv_tol = 1e-12
        mf_hf.kernel()
        self.assertTrue(mf_hf.converged)
        mf_ks = dft.UKS(mol)
        mf_ks.xc = 'HF'
        mf_ks.conv_tol = 1e-12
        mf_ks.kernel()
        self.assertTrue(mf_ks.converged)

        nao = mol.nao
        dm1 = numpy.random.RandomState(1).rand(3, nao, nao)
        dm1 = dm1 + dm1.transpose(0,2,1)
        for mf in (mf_hf, mf_ks):
            e3 = uhf._xc_kernel3_contraction(mf, dm1, dm1)
            self.assertEqual(abs(e3).max(), 0)

        beta_hf = uhf.Polarizability(mf_hf).hyper_polarizability()
        beta_ks = uks.Polarizability(mf_ks).hyper_polarizability()
        self.assertAlmostEqual(abs(beta_hf - beta_ks).max(), 0, delta=1e-5)

    def test_hyper_polarizability_nlc_not_implemented(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                    basis='sto-3g', verbose=0)
        nao = mol.nao
        dm1 = numpy.zeros((3, nao, nao))
        for xc in ('HF', 'PBE'):
            mf = dft.UKS(mol)
            mf.xc = xc
            mf.nlc = 'vv10'
            self.assertTrue(mf.do_nlc())
            with self.assertRaises(NotImplementedError):
                uhf._xc_kernel3_contraction(mf, dm1, dm1)

    def test_hyper_polarizability_unsupported_deriv_order(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                    basis='sto-3g', verbose=0)
        mf = dft.UKS(mol)
        mf.xc = 'r2SCAN'
        if mf._numint.libxc.max_deriv_order(mf.xc) >= 3:
            self.skipTest('libxc provides third derivatives for r2SCAN')
        nao = mol.nao
        dm1 = numpy.zeros((3, nao, nao))
        with self.assertRaisesRegex(NotImplementedError, 'r2SCAN'):
            uhf._xc_kernel3_contraction(mf, dm1, dm1)


if __name__ == "__main__":
    print("Full Tests for UKS polarizability")
    unittest.main()
