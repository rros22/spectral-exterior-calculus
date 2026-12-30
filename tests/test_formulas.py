"""Every formula of the SEC, checked on the flat torus against direct integration.

The frame uses M = 9 functions of degree <= 1 in each angle. Their products have
degree <= 2 and lie in the span of the K = 25 functions of the basis, so the
expansions are exact.
"""

import numpy as np
import pytest
from analytic import flat_torus_basis

from spectral_exterior_calculus import SpectralExteriorCalculus, tensors
from spectral_exterior_calculus.k_forms import exterior_derivative_inner_product, k_form_inner_product

M = 9


@pytest.fixture(scope="module")
def torus():
    """The calculus, together with the exact values that the frame should have."""

    class Torus:
        basis, gradients = flat_torus_basis(degree=2)
        calculus = SpectralExteriorCalculus(basis, n_frame=M)
        phi, grad = basis.eigenfunctions[:, :M], gradients[:, :M]
        lam, w = basis.eigenvalues[:M], basis.weights
        # Values at the points of grad phi_i . grad phi_j and of b^ij = phi_i d phi_j.
        dot = np.einsum("xia,xja->xij", grad, grad)
        b = np.einsum("xi,xja->xija", phi, grad)
        db = np.einsum("xi,xj->xij", grad[..., 0], grad[..., 1])
        db = db - db.transpose(0, 2, 1)
        delta_b = np.einsum("xi,j,xj->xij", phi, lam, phi) - dot

    return Torus


def integrate_products(w, a, b):
    return np.einsum("x,xij,xkl->ijkl", w, a, b, optimize=True)


def test_basis_is_orthonormal(torus):
    phi, w = torus.basis.eigenfunctions, torus.basis.weights
    np.testing.assert_allclose((phi.T * w) @ phi, np.eye(torus.basis.size), atol=1e-12)
    np.testing.assert_allclose(phi[:, 0], 1)


def test_hodge_grammian(torus):
    exact = np.einsum("x,xija,xkla->ijkl", torus.w, torus.b, torus.b, optimize=True)
    np.testing.assert_allclose(torus.calculus.grammian, exact, atol=1e-11)


def test_dirichlet_energy_and_its_two_parts(torus):
    c, lam = torus.calculus._frame_products, torus.calculus.eigenvalues
    curl_part = integrate_products(torus.w, torus.db, torus.db)
    divergence_part = integrate_products(torus.w, torus.delta_b, torus.delta_b)
    np.testing.assert_allclose(tensors.exterior_energy(c, lam), curl_part, atol=1e-11)
    np.testing.assert_allclose(tensors.codifferential_energy(c, lam), divergence_part, atol=1e-11)
    np.testing.assert_allclose(torus.calculus.energy, curl_part + divergence_part, atol=1e-11)


def test_antisymmetric_energy_matches_the_closed_formula_of_table_3(torus):
    c, lam = torus.calculus._frame_products, torus.calculus.eigenvalues
    c1, c2 = (tensors.product_energy(c, lam, p) for p in (1, 2))
    total = sum(np.meshgrid(lam[:M], lam[:M], lam[:M], lam[:M], indexing="ij"))
    il_jk, ik_jl = "iljk->ijkl", "ikjl->ijkl"
    closed = total * (np.einsum(il_jk, c1) - np.einsum(ik_jl, c1))
    closed += np.einsum(ik_jl, c2) - np.einsum(il_jk, c2)
    np.testing.assert_allclose(tensors.antisymmetrise(torus.calculus.energy), closed, atol=1e-10)


def test_products_and_metric_of_functions(torus):
    calculus, basis = torus.calculus, torus.basis
    f, h = np.random.default_rng(0).standard_normal((2, M))
    values_f, values_h = torus.phi @ f, torus.phi @ h
    np.testing.assert_allclose(basis.values(calculus.multiply(f, h)), values_f * values_h)
    np.testing.assert_allclose(
        basis.values(calculus.metric(f, h)), np.einsum("xij,i,j->x", torus.dot, f, h), atol=1e-11
    )


def test_vector_field_operations(torus):
    calculus, basis = torus.calculus, torus.basis
    rng = np.random.default_rng(1)
    v, w = rng.standard_normal((2, M, M))
    f = rng.standard_normal(M)
    arrows = np.einsum("xija,ij->xa", torus.b, v)

    # v(f), whose first M coefficients are returned.
    exact = np.einsum("xa,xja,j->x", arrows, torus.grad, f)
    np.testing.assert_allclose(calculus.derivative(v, f), basis.coefficients(exact)[:M], atol=1e-11)

    # div v = -delta v, and its relation to the operator, <phi_i, div v> = -V_0i.
    divergence = calculus.divergence(v)
    np.testing.assert_allclose(
        basis.values(divergence), -np.einsum("xij,ij->x", torus.delta_b, v), atol=1e-11
    )
    np.testing.assert_allclose(divergence[:M], -calculus.operator_from_frame(v)[0], atol=1e-11)

    exact = np.sum(torus.w[:, None] * arrows * np.einsum("xija,ij->xa", torus.b, w))
    assert calculus.hodge_inner_product(v, w) == pytest.approx(exact)


def test_pushforward(torus):
    """The arrows of a field in R^4, exact and truncated, for one field and a stack."""
    basis, calculus = torus.basis, torus.calculus
    fields = np.random.default_rng(5).standard_normal((2, M, M))
    # The first four nonconstant functions are the coordinates, up to a factor.
    points = basis.eigenfunctions[:, 1:5]
    exact = np.einsum("rij,xija,xka->rxk", fields, torus.b, torus.grad[:, 1:5])
    np.testing.assert_allclose(calculus.pushforward(fields, points), exact, atol=1e-10)
    np.testing.assert_allclose(calculus.pushforward(fields[1], points), exact[1], atol=1e-10)
    projected = basis.values(basis.coefficients(exact[0])[:M])
    np.testing.assert_allclose(
        calculus.pushforward(fields[0], points, truncated=True), projected, atol=1e-10
    )


def test_codifferential_is_the_adjoint_of_the_exterior_derivative(torus):
    calculus = torus.calculus
    rng = np.random.default_rng(2)
    f, form = rng.standard_normal(M), rng.standard_normal((M, M))
    left = calculus.codifferential(form)[:M] @ f
    assert left == pytest.approx(calculus.hodge_inner_product(form, calculus.exterior_derivative(f)))


def test_laplacians_commute_with_the_exterior_derivative(torus):
    """Laplacian_1 (df) = d(Laplacian f), hence <df, Laplacian_1 df> = |Laplacian f|^2."""
    f = np.random.default_rng(3).standard_normal(M)
    df = torus.calculus.exterior_derivative(f)
    energy = torus.calculus.dirichlet_form(df, df)
    assert energy == pytest.approx(np.sum(torus.calculus.laplacian(f) ** 2))


def test_frame_and_operator_representations_are_equivalent(torus):
    calculus = torus.calculus
    field = np.random.default_rng(4).standard_normal((M, M))
    recovered = calculus.frame_from_operator(calculus.operator_from_frame(field), 1e-10)
    difference = recovered - field
    # The coefficients may differ, since the frame is redundant, but not the field.
    assert np.linalg.norm(recovered) <= np.linalg.norm(field) + 1e-12
    assert calculus.hodge_inner_product(difference, difference) == pytest.approx(0, abs=1e-10)


def test_k_form_inner_products(torus):
    calculus = torus.calculus
    assert k_form_inner_product(calculus, (3, 1), (2, 4)) == pytest.approx(
        calculus.grammian[3, 1, 2, 4], abs=1e-12
    )
    # d(b^ij) = d phi_i ^ d phi_j, and a 2-form phi_i d phi_j ^ d phi_k.
    assert exterior_derivative_inner_product(calculus, (1, 3), (2, 4)) == pytest.approx(
        np.sum(torus.w * torus.db[:, 1, 3] * torus.db[:, 2, 4]), abs=1e-12
    )
    for I, J in [((0, 1, 3), (0, 1, 3)), ((1, 2, 3), (1, 2, 3)), ((2, 1, 4), (1, 2, 3))]:
        exact = np.sum(
            torus.w * torus.phi[:, I[0]] * torus.phi[:, J[0]]
            * torus.db[:, I[1], I[2]] * torus.db[:, J[1], J[2]]
        )
        assert k_form_inner_product(calculus, I, J) == pytest.approx(exact, abs=1e-12)
    # There are no 3-forms on a surface.
    assert k_form_inner_product(calculus, (0, 1, 2, 3), (0, 1, 2, 3)) == pytest.approx(0, abs=1e-12)
