"""The numerical examples of Section 7 of the paper, from point clouds.

Bandwidths and sample sizes are the defaults of the authors' code (DEMO.m). As in
the paper, K = 100 eigenfunctions expand the products and M = 20 form the frame.

The circle and flat torus have known spectra, and are checked against them. For the
other examples we check the first Betti number and the nonzero eigenvalues printed
in Table 2. The digits of that table cannot be matched: with its default
settings, the authors' own code gives other digits too.
"""

import numpy as np
import pytest

from spectral_exterior_calculus import datasets
from spectral_exterior_calculus import SpectralExteriorCalculus, diffusion_maps


def one_laplacian(points, bandwidth):
    basis = diffusion_maps(points, n_eigenfunctions=100, bandwidth=bandwidth)
    calculus = SpectralExteriorCalculus(basis, n_frame=20)
    return basis, calculus, calculus.one_laplacian()


def alignment(arrows, directions):
    """|cosine| of the angle between two fields, as elements of L2."""
    norms = np.linalg.norm(arrows) * np.linalg.norm(directions)
    return abs(np.sum(arrows * directions)) / norms


# ----------------------------------------------------------------------------
# Section 7.1: known spectra
# ----------------------------------------------------------------------------

def test_circle():
    points = datasets.circle(101)
    _, calculus, spectrum = one_laplacian(points, 0.05)

    # The values quoted in Figure 2 and in the Discussion.
    assert spectrum.eigenvalues[0] == pytest.approx(2.46e-6, rel=0.01)
    assert spectrum.eigenvalues[1] == pytest.approx(1.06, abs=0.005)
    assert len(spectrum) == 40

    exact = np.repeat(np.arange(1, 11) ** 2, 2)
    np.testing.assert_allclose(spectrum.eigenvalues[1:21], exact, rtol=0.06)

    # The harmonic form is d(theta).
    tangent = np.column_stack([-points[:, 1], points[:, 0]])
    assert alignment(calculus.pushforward(spectrum.eigenforms[0], points), tangent) > 0.9999


@pytest.mark.parametrize("seed", range(3))
def test_random_circle(seed):
    """Random sampling degrades the spectrum but preserves the leading eigenforms.

    The eigenvalues scatter by 10 to 25% between samples, hence the wide tolerance.
    The paper does not give the bandwidth of this example; 0.1 is our choice.
    """
    points = datasets.random_circle(500, seed=seed)
    _, calculus, spectrum = one_laplacian(points, 0.1)
    assert abs(spectrum.eigenvalues[0]) < 0.1
    np.testing.assert_allclose(spectrum.eigenvalues[1:5], [1, 1, 4, 4], rtol=0.25)
    tangent = np.column_stack([-points[:, 1], points[:, 0]])
    assert alignment(calculus.pushforward(spectrum.eigenforms[0], points), tangent) > 0.95


@pytest.mark.slow
def test_flat_torus():
    points = datasets.flat_torus(10_000)
    _, calculus, spectrum = one_laplacian(points, 0.05)
    assert len(spectrum) == 107  # quoted in the Discussion

    # Two harmonic forms; the paper reports 1.20e-4 and 2.43e-4. The exact values
    # depend on how the eigensolver splits the degenerate eigenspaces.
    assert np.all(np.abs(spectrum.eigenvalues[:2]) < 5e-4)
    exact = np.repeat([1, 2, 4, 5, 8, 9], [8, 8, 8, 16, 8, 8])
    np.testing.assert_allclose(spectrum.eigenvalues[2:58], exact, rtol=0.005)

    # Together, the harmonic forms span d(theta) and d(phi).
    c1, s1, c2, s2 = points.T
    zero = np.zeros_like(c1)
    harmonic = [calculus.pushforward(w, points) for w in spectrum.eigenforms[:2]]
    for exact in (np.column_stack([-s1, c1, zero, zero]), np.column_stack([zero, zero, -s2, c2])):
        assert np.hypot(*(alignment(arrows, exact) for arrows in harmonic)) > 0.999


# ----------------------------------------------------------------------------
# Section 7.2: topology
# ----------------------------------------------------------------------------

TABLE_2 = {
    "mobius": [0.0242, 1.0415, 1.0449, 3.8684, 3.8948, 8.0352, 8.1018, 8.9369],
    "torus": [0.0040, 0.0093, 0.2574, 0.2575, 0.2575, 0.2587, 0.8061, 0.8067],
    "genus two": [0.0021, 0.0026, 0.0026, 0.0041, 0.0893, 0.0901, 0.2151, 0.2175],
    "sphere": [1.9349, 1.9521, 1.9781, 1.9817, 2.0042, 2.0172, 5.8001, 5.8142],
}


@pytest.mark.parametrize(
    "name, points, bandwidth, betti, rtol",
    [
        pytest.param("mobius", datasets.mobius_band, 0.1, 1, 0.04, id="mobius"),
        pytest.param("torus", datasets.torus, 0.2, 2, 0.01, id="torus"),
        pytest.param("genus two", datasets.genus_two, 0.1, 4, 0.12, id="genus-two",
                     marks=pytest.mark.slow),
        pytest.param("sphere", datasets.sphere, 0.1, 0, 0.03, id="sphere",
                     marks=pytest.mark.slow),
    ],
)
def test_surfaces(name, points, bandwidth, betti, rtol):
    _, _, spectrum = one_laplacian(points(), bandwidth)
    eigenvalues = spectrum.eigenvalues[:8]
    np.testing.assert_allclose(eigenvalues[betti:], TABLE_2[name][betti:], rtol=rtol)
    # The harmonic forms are separated from the rest of the spectrum.
    assert np.all(np.abs(eigenvalues[:betti]) < 0.2 * eigenvalues[betti])


def test_torus_spectrum_doubles_that_of_functions():
    """An exact property of closed oriented surfaces, not used in the paper."""
    basis, _, spectrum = one_laplacian(datasets.torus(), 0.2)
    np.testing.assert_allclose(
        spectrum.eigenvalues[2:10], np.repeat(basis.eigenvalues[1:5], 2), rtol=0.015
    )


@pytest.mark.parametrize("seed", range(3))
def test_lorenz63(seed):
    """The attractor is not a manifold, so only the order of magnitude is compared.

    In Table 2 the first two eigenvalues are 0.0011 and 0.0017, out of a range that
    reaches 0.026 at the eighth.
    """
    _, _, spectrum = one_laplacian(datasets.lorenz63(4000, seed=seed), 2.0)
    assert np.all(np.abs(spectrum.eigenvalues[:2]) < 0.005)
    assert 0.01 < abs(spectrum.eigenvalues[7]) < 0.04


# ----------------------------------------------------------------------------
# Agreement with the authors' code
# ----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "points, bandwidth, antisymmetric, expected",
    [
        # Del1AS.m, circle and Moebius band; Del1.m, circle. Run in GNU Octave 10.2.
        (datasets.circle, 0.05, True, "CIRCLE_AS"),
        (datasets.mobius_band, 0.1, True, "MOBIUS_AS"),
        (datasets.circle, 0.05, False, "CIRCLE_PLAIN"),
    ],
)
def test_same_result_as_the_authors_matlab_code(points, bandwidth, antisymmetric, expected):
    basis = diffusion_maps(points(), 100, bandwidth)
    spectrum = SpectralExteriorCalculus(basis, 20).one_laplacian(antisymmetric)
    np.testing.assert_allclose(
        spectrum.eigenvalues[:8], AUTHORS_CODE[expected], rtol=1e-5, atol=1e-8
    )


AUTHORS_CODE = {
    "CIRCLE_AS": [
        2.46045301e-06, 1.05758172, 1.05758172, 4.05426299,
        4.05426299, 9.0572096, 9.0572096, 16.0649154,
    ],
    "MOBIUS_AS": [
        0.0295978134, 1.01964287, 1.03461948, 3.77543911,
        3.80163103, 7.75481649, 7.82156906, 9.08930023,
    ],
    "CIRCLE_PLAIN": [
        0.0751753728, 1.00253658, 1.07792269, 4.06535773,
        4.06535773, 9.05965181, 9.05965181, 16.0618367,
    ],
}
