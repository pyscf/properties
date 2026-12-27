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
from pyscf import dft, gto, scf, solvent
from pyscf.data import nist
from pyscf.prop.ssc import rhf as rhf_ssc


def _couplings_hz(mf, pairs):
    tensors = mf.SSC().set(nuc_pair=pairs, with_fcsd=True).kernel()
    gyro = rhf_ssc._atom_gyro_list(mf.mol)
    gyro_a, gyro_b = gyro[numpy.asarray(pairs).T]
    nuc_magneton = .5 * nist.E_MASS / nist.PROTON_MASS
    unit = nist.HARTREE2J / nist.PLANCK * nuc_magneton**2
    return numpy.trace(tensors, axis1=1, axis2=2) / 3 * unit * gyro_a * gyro_b


class KnownValues(unittest.TestCase):
    def test_restricted_cpcm_reciprocity(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .79 .60',
                    basis='sto-3g', verbose=0)
        pairs = [(0, 1), (0, 2)]
        reverse_pairs = [(b, a) for a, b in pairs]
        for mf in (scf.RHF(mol), dft.RKS(mol, xc='b3lyp')):
            with self.subTest(method=type(mf).__name__):
                pcm_mf = solvent.PCM(mf)
                pcm_mf.with_solvent.set(method='C-PCM', eps=78.3553, lebedev_order=7,
                                        equilibrium_solvation=True)
                pcm_mf.run(conv_tol=1e-11)
                self.assertTrue(pcm_mf.converged)
                with mock.patch.object(pcm_mf.with_solvent, '_B_dot_x') as pcm_response:
                    j_ab = _couplings_hz(pcm_mf, pairs)
                    j_ba = _couplings_hz(pcm_mf, reverse_pairs)
                pcm_response.assert_not_called()
                numpy.testing.assert_allclose(j_ab, j_ba, rtol=0, atol=1e-3)

                # Verify directly that including PCM response does not change SSC
                with mock.patch.object(rhf_ssc, '_gen_magnetic_response',
                                       side_effect=lambda m, **kw: m.gen_response(**kw)):
                    j_full_pcm = _couplings_hz(pcm_mf, pairs)
                numpy.testing.assert_allclose(j_ab, j_full_pcm, rtol=0, atol=1e-5)

                mf.run(conv_tol=1e-11)
                self.assertTrue(mf.converged)
                j_vac = _couplings_hz(mf, pairs)
                self.assertGreater(numpy.max(abs(j_ab - j_vac)), .10)

    def test_rohf_roks_pcm_rejected(self):
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .79 .60',
                    basis='sto-3g', charge=1, spin=1, verbose=0)
        for mf in (scf.ROHF(mol), dft.ROKS(mol, xc='b3lyp')):
            with self.subTest(method=type(mf).__name__):
                pcm_mf = solvent.PCM(mf)
                pcm_mf.with_solvent.set(method='C-PCM', eps=78.3553, lebedev_order=7)
                pcm_mf.run(conv_tol=1e-9)
                with self.assertRaises(NotImplementedError):
                    rhf_ssc.SSC(pcm_mf).set(nuc_pair=[(0, 1)]).kernel()
                with self.assertRaises(NotImplementedError):
                    rhf_ssc._gen_magnetic_response(pcm_mf, singlet=False, hermi=1)


if __name__ == '__main__':
    unittest.main()
