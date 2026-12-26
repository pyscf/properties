#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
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
from unittest import mock

import numpy
from pyscf import dft, gto, scf
from pyscf.prop.ssc import rhf, rks, uhf


class CPHFConvergenceStatus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        cls.mf = scf.RHF(mol)
        cls.mf.conv_tol = 1e-12
        cls.mf.run()

        cls.mf_rks = dft.RKS(mol, xc='b3lyp')
        cls.mf_rks.conv_tol = 1e-12
        cls.mf_rks.run()

        cls.mf_uhf = scf.UHF(mol)
        cls.mf_uhf.conv_tol = 1e-12
        cls.mf_uhf.run()

    def test_converged_rhf_and_fcsd_kernel(self):
        for with_fcsd in (False, True):
            with self.subTest(with_fcsd=with_fcsd):
                ssc = rhf.SpinSpinCoupling(self.mf)
                ssc.verbose = 0
                ssc.with_fcsd = with_fcsd
                ssc.kernel()
                self.assertTrue(ssc.pso_cphf_converged)
                self.assertTrue(ssc.fc_cphf_converged)
                self.assertTrue(ssc.converged)
                self.assertLessEqual(ssc.pso_cphf_residual, ssc.conv_tol)
                self.assertLessEqual(ssc.fc_cphf_residual, ssc.conv_tol)

    def test_converged_rks_kernel(self):
        ssc = rks.SpinSpinCoupling(self.mf_rks)
        ssc.verbose = 0
        ssc.kernel()
        self.assertTrue(ssc.pso_cphf_converged)
        self.assertTrue(ssc.fc_cphf_converged)
        self.assertTrue(ssc.converged)

    def test_exact_fc_residual_and_perturbation(self):
        ssc = rhf.SpinSpinCoupling(self.mf)
        ssc.verbose = 0
        h1 = rhf.make_h1_fc(self.mf.mol, self.mf.mo_coeff, self.mf.mo_occ, [0])

        captured = {}
        def exact_solve(vind, rhs, **kw):
            n = rhs.size
            eye = numpy.eye(n)
            mat = numpy.column_stack([vind(eye[:, j]) + eye[:, j] for j in range(n)])
            x = numpy.linalg.solve(mat, rhs)
            captured['mat'] = mat
            captured['x'] = x
            return x

        with mock.patch.object(rhf.lib, 'krylov', side_effect=exact_solve):
            rhf.solve_mo1_fc(ssc, h1)
        self.assertTrue(ssc.fc_cphf_converged)
        self.assertTrue(ssc.converged)
        self.assertLess(ssc.fc_cphf_residual, 1e-12)

        delta = numpy.full_like(captured['x'], 1e-3)
        expected_res = float(numpy.linalg.norm(captured['mat'] @ delta))
        with mock.patch.object(rhf.lib, 'krylov', return_value=captured['x'] + delta):
            rhf.solve_mo1_fc(ssc, h1)
        self.assertFalse(ssc.fc_cphf_converged)
        self.assertFalse(ssc.converged)
        self.assertAlmostEqual(ssc.fc_cphf_residual, expected_res, places=10)

    def test_unconverged_pso_flags_false(self):
        ssc = rhf.SpinSpinCoupling(self.mf)
        ssc.verbose = 0
        ssc.conv_tol = 1e-4
        with mock.patch.object(
            rhf.cphf, 'solve',
            side_effect=lambda vind, mo_e, mo_occ, h1, *a, **kw: (numpy.ones_like(h1), None),
        ):
            ssc.kernel()
        self.assertFalse(ssc.pso_cphf_converged)
        self.assertTrue(ssc.fc_cphf_converged)
        self.assertFalse(ssc.converged)
        self.assertGreater(ssc.pso_cphf_residual, ssc.conv_tol)

    def test_solver_exception_sets_converged_false_and_propagates(self):
        ssc = rhf.SpinSpinCoupling(self.mf)
        ssc.verbose = 0
        h1_fc = rhf.make_h1_fc(self.mf.mol, self.mf.mo_coeff, self.mf.mo_occ, [0])
        with mock.patch.object(rhf.lib, 'krylov', side_effect=RuntimeError('boom')):
            with self.assertRaises(RuntimeError):
                rhf.solve_mo1_fc(ssc, h1_fc)
        self.assertFalse(ssc.fc_cphf_converged)
        self.assertIsNone(ssc.fc_cphf_residual)
        self.assertFalse(ssc.converged)

        ssc2 = rhf.SpinSpinCoupling(self.mf)
        ssc2.verbose = 0
        with mock.patch.object(rhf.cphf, 'solve', side_effect=RuntimeError('boom')):
            with self.assertRaises(RuntimeError):
                ssc2.solve_mo1()
        self.assertFalse(ssc2.pso_cphf_converged)
        self.assertIsNone(ssc2.pso_cphf_residual)
        self.assertFalse(ssc2.converged)

    def test_precomputed_mo1_preserves_pso_status_and_direct_disable_resets(self):
        ssc = rhf.SpinSpinCoupling(self.mf)
        ssc.verbose = 0
        ssc.conv_tol = 1e-4
        mo1, _ = ssc.solve_mo1()
        self.assertTrue(ssc.pso_cphf_converged)
        ssc.kernel(mo1=mo1)
        self.assertTrue(ssc.pso_cphf_converged)
        self.assertTrue(ssc.fc_cphf_converged)
        self.assertTrue(ssc.converged)

        ssc.solve_mo1(with_cphf=False)
        self.assertIsNone(ssc.pso_cphf_converged)
        self.assertIsNone(ssc.pso_cphf_residual)

    def test_cphf_disabled_and_uhf_leave_status_none(self):
        ssc = rhf.SpinSpinCoupling(self.mf)
        ssc.verbose = 0
        ssc.cphf = False
        ssc.kernel()
        self.assertIsNone(ssc.pso_cphf_converged)
        self.assertIsNone(ssc.pso_cphf_residual)
        self.assertIsNone(ssc.fc_cphf_converged)
        self.assertIsNone(ssc.fc_cphf_residual)
        self.assertIsNone(ssc.converged)

        ssc_u = uhf.SpinSpinCoupling(self.mf_uhf)
        ssc_u.verbose = 0
        ssc_u.kernel()
        self.assertIsNone(ssc_u.pso_cphf_converged)
        self.assertIsNone(ssc_u.fc_cphf_converged)
        self.assertIsNone(ssc_u.converged)


if __name__ == '__main__':
    unittest.main()
