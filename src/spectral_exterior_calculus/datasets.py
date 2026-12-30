"""Point clouds for the examples and the tests.

They are the data sets of Section 7 of Berry and Giannakis, "Spectral exterior calculus", with
the sampling of the authors' code. Each function returns an array (N, n) with one point per
row. ``n_points`` is a target: grids round it down to a perfect square.
"""

import numpy as np


def circle(n_points=101):
    """Evenly spaced points on the unit circle."""
    theta = 2 * np.pi * np.arange(1, n_points + 1) / n_points
    return np.column_stack([np.cos(theta), np.sin(theta)])


def random_circle(n_points=500, seed=0):
    """Independent uniform points on the unit circle."""
    theta = np.random.default_rng(seed).uniform(0, 2 * np.pi, n_points)
    return np.column_stack([np.cos(theta), np.sin(theta)])


def flat_torus(n_points=10_000):
    """Uniform grid on the flat torus in R^4, (cos t, sin t, cos p, sin p)."""
    theta, phi = _angle_grid(n_points)
    return np.column_stack([np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)])


def torus(n_points=5000, major=2.0, minor=1.0):
    """Uniform grid in the angles of a torus of revolution in R^3."""
    theta, phi = _angle_grid(n_points)
    radius = major + minor * np.cos(theta)
    return np.column_stack([radius * np.cos(phi), radius * np.sin(phi), minor * np.sin(theta)])


def genus_two(n_points=12_000):
    """Two tori of revolution, cut by a plane and glued along the cut."""
    x, y, z = torus(n_points // 2).T
    n_side = int(np.sqrt(n_points // 2))
    gap = np.pi / n_side / 4
    left, right = x < 2, x > -2
    return np.vstack([
        np.column_stack([x[left] - 2 - gap, y[left], z[left]]),
        np.column_stack([x[right] + 2 + gap, y[right], z[right]]),
    ])


def sphere(n_points=10_000, seed=0):
    """Independent uniform points on the unit sphere."""
    points = np.random.default_rng(seed).standard_normal((n_points, 3))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def mobius_band(n_points=1000):
    """Uniform grid in the coordinates of a Moebius band of unit width."""
    n_side = int(np.sqrt(n_points))
    grid = np.arange(1, n_side + 1) / n_side
    width, phi = np.meshgrid(2 * grid - 1, 2 * np.pi * grid)
    width, phi = width.ravel(), phi.ravel()
    radius = 1 + width * np.cos(phi / 2) / 2
    return np.column_stack([
        radius * np.cos(phi), radius * np.sin(phi), width * np.sin(phi / 2) / 2
    ])


def lorenz63(n_points=4000, time_step=0.05, seed=0, n_transient=10_000, n_substeps=10):
    """States of the Lorenz 63 system along one orbit, after a transient (RK4)."""

    def velocity(state):
        x, y, z = state
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    h = time_step / n_substeps
    state = np.random.default_rng(seed).standard_normal(3)
    orbit = np.empty((n_transient + n_points, 3))
    for n in range(len(orbit)):
        for _ in range(n_substeps):
            k1 = velocity(state)
            k2 = velocity(state + h / 2 * k1)
            k3 = velocity(state + h / 2 * k2)
            k4 = velocity(state + h * k3)
            state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        orbit[n] = state
    return orbit[n_transient:]


def _angle_grid(n_points):
    n_side = int(np.sqrt(n_points))
    angles = 2 * np.pi * np.arange(1, n_side + 1) / n_side
    theta, phi = np.meshgrid(angles, angles)
    return theta.ravel(), phi.ravel()
