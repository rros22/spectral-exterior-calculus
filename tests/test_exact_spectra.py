"""Spectrum of the 1-Laplacian computed from exact eigenfunctions.

On a closed oriented surface every nonzero eigenvalue of the Laplacian on functions
appears twice in that of the 1-Laplacian, once for d(phi) and once for *d(phi).
"""

import numpy as np
import pytest
from analytic import circle_basis, flat_torus_basis, sphere_basis

from spectral_exterior_calculus import SpectralExteriorCalculus

both_frames = pytest.mark.parametrize("antisymmetric", [True, False])


@both_frames
def test_circle(antisymmetric):
    """Section 7.1: f d(theta) has the same eigenvalue as f, i.e. 0, 1, 1, 4, 4, ..."""
    basis, points = circle_basis(degree=8)
    calculus = SpectralExteriorCalculus(basis, n_frame=9)
    spectrum = calculus.one_laplacian(antisymmetric, tolerance=1e-10)
    np.testing.assert_allclose(spectrum.eigenvalues[:9], [0, 1, 1, 4, 4, 9, 9, 16, 16], atol=1e-8)

    # The harmonic form is d(theta): unit arrows along the circle.
    arrows = calculus.pushforward(spectrum.eigenforms[0], points)
    unit_tangent = np.column_stack([-points[:, 1], points[:, 0]])
    sign = np.sign(np.sum(arrows * unit_tangent))
    np.testing.assert_allclose(sign * arrows, unit_tangent, atol=1e-7)


@both_frames
def test_flat_torus(antisymmetric):
    """Section 7.1: the spectrum of functions with twice its multiplicity."""
    basis, _ = flat_torus_basis(degree=2)
    calculus = SpectralExteriorCalculus(basis, n_frame=9)
    spectrum = calculus.one_laplacian(antisymmetric, tolerance=1e-10)
    np.testing.assert_allclose(
        spectrum.eigenvalues[:18], np.repeat(basis.eigenvalues[:9], 2), atol=1e-8
    )


@both_frames
def test_sphere(antisymmetric):
    """l(l + 1) with multiplicity 2(2l + 1), and no harmonic form."""
    basis, points = sphere_basis(degree=6)
    calculus = SpectralExteriorCalculus(basis, n_frame=16)
    spectrum = calculus.one_laplacian(antisymmetric, tolerance=1e-10)
    np.testing.assert_allclose(spectrum.eigenvalues[:6], 2, atol=1e-8)
    np.testing.assert_allclose(spectrum.eigenvalues[6:16], 6, atol=1e-8)
    np.testing.assert_allclose(spectrum.eigenvalues[16:30], 12, atol=1e-7)

    # The arrows must be tangent to the sphere.
    arrows = calculus.pushforward(spectrum.eigenforms[0], points)
    np.testing.assert_allclose(np.sum(arrows * points, axis=1), 0, atol=1e-7)


def test_eigenforms_are_orthonormal():
    calculus = SpectralExteriorCalculus(sphere_basis(degree=6)[0], n_frame=16)
    spectrum = calculus.one_laplacian(tolerance=1e-10)
    w = spectrum.eigenforms[:20]
    gram = np.einsum("aij,ijkl,bkl->ab", w, calculus.grammian, w, optimize=True)
    energy = np.einsum("aij,ijkl,bkl->ab", w, calculus.energy, w, optimize=True)
    np.testing.assert_allclose(gram, np.eye(20), atol=1e-8)
    np.testing.assert_allclose(energy, np.diag(spectrum.eigenvalues[:20]), atol=1e-7)
