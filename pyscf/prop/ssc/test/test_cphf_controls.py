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

import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy
from pyscf.prop.ssc import rhf


class CPHFControls(unittest.TestCase):
    def setUp(self):
        mf = SimpleNamespace(mol=SimpleNamespace(natm=2, verbose=0, stdout=None),
                             chkfile=None, mo_energy=numpy.array([-1., 1.]),
                             mo_occ=numpy.array([2., 0.]), mo_coeff=numpy.eye(2),
                             gen_response=mock.Mock())
        self.ssc = rhf.SpinSpinCoupling(mf)
        self.ssc.max_cycle_cphf = 37
        self.ssc.conv_tol = 2e-10

    def test_fc_lindep_default(self):
        default = inspect.signature(rhf.lib.krylov).parameters['lindep'].default
        self.assertEqual(self.ssc.fc_cphf_lindep, default)

    def test_fc_and_fcsd_overrides(self):
        self.ssc.fc_cphf_lindep = 3e-16
        for make, integrals, nset in ((self.ssc.make_fc, 'make_h1_fc', 1),
                                      (self.ssc.make_fcsd, 'make_h1_fcsd', 9)):
            with self.subTest(integrals=integrals):
                h1 = numpy.ones((nset, 1, 1))
                with mock.patch.object(rhf, integrals, return_value=h1), \
                     mock.patch.object(rhf.lib, 'krylov', return_value=h1.ravel()) as solve:
                    make([(1, 0)])
                solve.assert_called_once_with(mock.ANY, mock.ANY, max_cycle=37,
                                              tol=2e-10, lindep=3e-16, verbose=mock.ANY)

    def test_pso_controls(self):
        self.ssc.fc_cphf_lindep = 3e-16
        h1 = numpy.ones((3, 1, 1))
        vind = mock.Mock()
        with mock.patch.object(rhf.cphf, 'solve', autospec=True,
                               return_value=(h1, None)) as solve:
            self.ssc.solve_mo1(h1=h1, with_cphf=vind)
        solve.assert_called_once_with(vind, self.ssc._scf.mo_energy, self.ssc._scf.mo_occ,
                                      h1, None, max_cycle=37, tol=2e-10, verbose=mock.ANY)


if __name__ == '__main__':
    unittest.main()
