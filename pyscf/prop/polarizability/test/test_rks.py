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
from pyscf.dft import gen_grid
from pyscf.prop.polarizability import rhf, rks


def _water(**kwargs):
    return gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                 basis='sto-3g', verbose=0, **kwargs)


def _run_rks(testcase, mol, xc):
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.atom_grid = (50, 194)
    mf.grids.prune = None
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    testcase.assertTrue(mf.converged)
    return mf


def _hyper_vs_finite_field(testcase, mol, xc, h=5e-4):
    '''Analytic beta[:,:,z] and the central-difference d(alpha)/dF_z'''
    mf = _run_rks(testcase, mol, xc)
    dm0 = mf.make_rdm1()
    hcore = mf.get_hcore()

    def polar():
        p = rks.Polarizability(mf)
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


def _random_dm1(nao, seed=1):
    dm1 = numpy.random.RandomState(seed).rand(3, nao, nao) - .5
    return dm1 + dm1.transpose(0,2,1)


class KnowValues(unittest.TestCase):
    # RKS counterpart of issue pyscf/properties#18: missing third-order XC
    # kernel contribution in the static hyperpolarizability
    def test_hyper_polarizability_lda_vs_finite_field(self):
        beta, ref = _hyper_vs_finite_field(self, _water(), 'LDA,VWN')
        # without the kxc term, beta_zzz is off by ~0.0955
        self.assertAlmostEqual(abs(beta - ref).max(), 0, delta=2e-5)

    def test_hyper_polarizability_gga_vs_finite_field(self):
        beta, ref = _hyper_vs_finite_field(self, _water(), 'PBE')
        # without the kxc term, beta_zzz is off by ~0.109
        self.assertAlmostEqual(abs(beta - ref).max(), 0, delta=2e-5)

    def test_hyper_polarizability_mgga_vs_finite_field(self):
        beta, ref = _hyper_vs_finite_field(self, _water(), 'TPSS')
        # without the kxc term, beta_zzz is off by ~0.162
        self.assertAlmostEqual(abs(beta - ref).max(), 0, delta=2e-5)

    def test_xc_kernel3_vanishes_for_hf(self):
        mol = _water()
        mf_hf = scf.RHF(mol)
        mf_hf.conv_tol = 1e-12
        mf_hf.kernel()
        self.assertTrue(mf_hf.converged)
        mf_ks = dft.RKS(mol)
        mf_ks.xc = 'HF'
        mf_ks.conv_tol = 1e-12
        mf_ks.kernel()
        self.assertTrue(mf_ks.converged)

        dm1 = _random_dm1(mol.nao)
        for mf in (mf_hf, mf_ks):
            e3 = rhf._xc_kernel3_contraction(mf, dm1)
            self.assertEqual(abs(e3).max(), 0)

        beta_hf = rhf.Polarizability(mf_hf).hyper_polarizability()
        beta_ks = rks.Polarizability(mf_ks).hyper_polarizability()
        self.assertAlmostEqual(abs(beta_hf - beta_ks).max(), 0, delta=1e-5)

    def test_xc_kernel3_honors_second_grids_and_blksize(self):
        mol = _water()
        mf = _run_rks(self, mol, 'PBE')
        dm1 = _random_dm1(mol.nao)
        ref = rhf._xc_kernel3_contraction(mf, dm1)
        self.assertTrue(abs(ref).max() > 1e-2)

        # e3 is symmetric in the three field indices
        for perm in ((1,2,0), (2,0,1), (0,2,1), (1,0,2), (2,1,0)):
            self.assertAlmostEqual(abs(ref - ref.transpose(perm)).max(), 0, 12)

        # A tiny memory budget forces the minimal block size
        mf.max_memory = 1
        self.assertAlmostEqual(
            abs(rhf._xc_kernel3_contraction(mf, dm1) - ref).max(), 0, 12)
        mf.max_memory = 4000

        # second_grids (unbuilt) takes precedence over mf.grids
        coarse = gen_grid.Grids(mol)
        coarse.atom_grid = (20, 50)
        mf.second_grids = coarse
        e3_second = rhf._xc_kernel3_contraction(mf, dm1)
        self.assertIsNotNone(coarse.coords)
        mf_coarse = mf.copy()
        mf_coarse.second_grids = None
        mf_coarse.grids = coarse
        e3_coarse = rhf._xc_kernel3_contraction(mf_coarse, dm1)
        self.assertAlmostEqual(abs(e3_second - e3_coarse).max(), 0, 12)
        self.assertTrue(abs(e3_second - ref).max() > 1e-8)

    def test_hyper_polarizability_nlc_not_implemented(self):
        mol = _water()
        dm1 = numpy.zeros((3, mol.nao, mol.nao))
        for xc in ('HF', 'PBE'):
            mf = dft.RKS(mol)
            mf.xc = xc
            mf.nlc = 'vv10'
            self.assertTrue(mf.do_nlc())
            with self.assertRaisesRegex(NotImplementedError, 'NLC'):
                rhf._xc_kernel3_contraction(mf, dm1)

    def test_hyper_polarizability_unsupported_deriv_order(self):
        mol = _water()
        mf = dft.RKS(mol)
        mf.xc = 'r2SCAN'
        if mf._numint.libxc.max_deriv_order(mf.xc) >= 3:
            self.skipTest('libxc provides third derivatives for r2SCAN')
        dm1 = numpy.zeros((3, mol.nao, mol.nao))
        with self.assertRaisesRegex(NotImplementedError, 'r2SCAN'):
            rhf._xc_kernel3_contraction(mf, dm1)

    def test_hyper_polarizability_define_xc_overrides_mf_xc(self):
        # define_xc_ replaces the functional actually evaluated, so the
        # max_deriv_order(mf.xc) pre-check must not reject mf.xc='r2SCAN'
        mol = _water()
        ref = rks.Polarizability(_run_rks(self, mol, 'LDA,VWN')).hyper_polarizability()

        mf = dft.RKS(mol)
        mf.xc = 'r2SCAN'
        mf.define_xc_('LDA,VWN')
        mf.grids.atom_grid = (50, 194)
        mf.grids.prune = None
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-9
        mf.kernel()
        self.assertTrue(mf.converged)
        beta = rks.Polarizability(mf).hyper_polarizability()
        self.assertAlmostEqual(abs(beta - ref).max(), 0, delta=1e-6)


if __name__ == "__main__":
    print("Full Tests for RKS polarizability")
    unittest.main()
