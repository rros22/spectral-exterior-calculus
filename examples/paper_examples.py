"""Spectral exterior calculus: the examples of Section 7 of Berry and Giannakis (2020).

    python examples/paper_examples.py              # all of them, about a minute
    python examples/paper_examples.py circle torus # only some

Figures are saved in examples/output, and the eigenvalues are printed next to those
of the paper.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spectral_exterior_calculus import datasets
from spectral_exterior_calculus import SpectralExteriorCalculus, diffusion_maps

OUTPUT = Path(__file__).parent / "output"

# Table 2 of the paper.
TABLE_2 = {
    "mobius": [0.0242, 1.0415, 1.0449, 3.8684, 3.8948, 8.0352, 8.1018, 8.9369],
    "torus": [0.0040, 0.0093, 0.2574, 0.2575, 0.2575, 0.2587, 0.8061, 0.8067],
    "genus_two": [0.0021, 0.0026, 0.0026, 0.0041, 0.0893, 0.0901, 0.2151, 0.2175],
    "sphere": [1.9349, 1.9521, 1.9781, 1.9817, 2.0042, 2.0172, 5.8001, 5.8142],
    "lorenz63": [0.0011, 0.0017, 0.0030, 0.0072, 0.0105, 0.0109, 0.0205, 0.0262],
}


def one_laplacian(points, bandwidth):
    """The procedure used for every example: K = 100 and M = 20."""
    basis = diffusion_maps(points, n_eigenfunctions=100, bandwidth=bandwidth)
    calculus = SpectralExteriorCalculus(basis, n_frame=20)
    return calculus, calculus.one_laplacian()


# ----------------------------------------------------------------------------
# Known spectra (Figures 2 and 3)
# ----------------------------------------------------------------------------

def circle():
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    exact = np.concatenate([[0], np.repeat(np.arange(1, 21) ** 2, 2)])
    cases = [
        ("101 evenly spaced points", datasets.circle(101), 0.05, 3),
        ("500 random points", datasets.random_circle(500), 0.1, 12),
    ]
    for row, (title, points, bandwidth, stride) in zip(axes, cases):
        calculus, spectrum = one_laplacian(points, bandwidth)
        report(f"circle, {title}", spectrum, exact[:8], "exact")
        plot_spectrum(row[0], spectrum, exact[:40])
        row[0].set_title(title)
        for r in (0, 1):
            arrows = calculus.pushforward(spectrum.eigenforms[r], points)
            plot_arrows_2d(row[r + 1], points, arrows, stride, "x", "y")
            row[r + 1].set_title(eigenvalue_label(spectrum, r))
    save(figure, "circle")


def flat_torus():
    points = datasets.flat_torus(10_000)
    calculus, spectrum = one_laplacian(points, 0.05)
    exact = np.sort(np.add.outer(np.arange(-9, 10) ** 2, np.arange(-9, 10) ** 2).ravel())
    exact = np.repeat(exact, 2)
    report("flat torus", spectrum, exact[:8], "exact")

    figure, axes = plt.subplot_mosaic(
        [["spectrum", "t0", "p0"], ["spectrum", "t1", "p1"]],
        figsize=(12, 8), layout="constrained",
    )
    plot_spectrum(axes["spectrum"], spectrum, exact[:100])
    for r in (0, 1):
        arrows = calculus.pushforward(spectrum.eigenforms[r], points)
        # One row and one column of the 100 x 100 grid.
        along_theta, along_phi = np.arange(0, 100, 4), np.arange(0, 10_000, 400)
        for key, subset, a, name in (("t", along_theta, 0, r"\theta"), ("p", along_phi, 2, r"\phi")):
            ax = axes[f"{key}{r}"]
            plot_arrows_2d(ax, points[subset, a : a + 2], arrows[subset, a : a + 2], 1,
                           rf"$\cos{name}$", rf"$\sin{name}$")
            ax.set_title(eigenvalue_label(spectrum, r))
    save(figure, "flat_torus")


# ----------------------------------------------------------------------------
# Topology (Table 2 and Figures 4 to 8)
# ----------------------------------------------------------------------------

def mobius():
    surface("mobius", datasets.mobius_band(1000), 0.1, n_forms=2, stride=2, view=(35, -120))


def sphere():
    surface("sphere", datasets.sphere(10_000), 0.1, n_forms=2, stride=12, view=(20, -60))


def torus():
    surface("torus", datasets.torus(5000), 0.2, n_forms=4, stride=5, view=(45, -125))


def genus_two():
    surface("genus_two", datasets.genus_two(12_000), 0.1, n_forms=4, stride=11, view=(55, -90))


def lorenz63():
    points = datasets.lorenz63(4000)
    calculus, spectrum = one_laplacian(points, 2.0)
    report("lorenz63", spectrum, TABLE_2["lorenz63"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    projection = np.array([[1, 0], [1, 0], [0, 1]])  # (x, y, z) -> (x + y, z)
    for r, ax in enumerate(axes):
        arrows = calculus.pushforward(spectrum.eigenforms[r], points)
        plot_arrows_2d(ax, points @ projection, arrows @ projection, 3, "x + y", "z", equal=False)
        ax.set_title(eigenvalue_label(spectrum, r))
    save(figure, "lorenz63")


def surface(name, points, bandwidth, n_forms, stride, view):
    calculus, spectrum = one_laplacian(points, bandwidth)
    report(name, spectrum, TABLE_2[name])
    n_rows = n_forms // 2
    figure, axes = plt.subplots(
        n_rows, 2, figsize=(12, 5.5 * n_rows), layout="constrained",
        subplot_kw={"projection": "3d", "elev": view[0], "azim": view[1]},
    )
    for r, ax in enumerate(np.ravel(axes)):
        arrows = calculus.pushforward(spectrum.eigenforms[r], points)
        size = np.ptp(points, axis=0).max()
        arrows = arrows * 0.1 * size / np.linalg.norm(arrows, axis=1).max()
        ax.quiver(*points[::stride].T, *arrows[::stride].T, color="tab:red", linewidth=0.8)
        ax.set_aspect("equal")
        ax.locator_params(nbins=4)
        ax.set_title(eigenvalue_label(spectrum, r))
    save(figure, name)


# ----------------------------------------------------------------------------
# Plotting and printing
# ----------------------------------------------------------------------------

def plot_spectrum(ax, spectrum, exact):
    index = np.arange(1, len(exact) + 1)
    ax.plot(index, exact, color="0.7", linewidth=4, label="exact")
    ax.plot(index, spectrum.eigenvalues[: len(exact)], "--", color="tab:red", label="SEC")
    ax.set_ylim(0, 1.15 * exact[-1])
    ax.set_xlabel("index")
    ax.set_ylabel(r"eigenvalues of $\Delta_1$")
    ax.legend(loc="upper left", frameon=False)


def plot_arrows_2d(ax, points, arrows, stride, xlabel, ylabel, equal=True):
    ax.plot(*points.T, ".", color="tab:blue", markersize=3 if equal else 1)
    ax.quiver(*points[::stride].T, *arrows[::stride].T, color="tab:red", zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.margins(0.2)
    if equal:
        ax.set_aspect("equal")


def eigenvalue_label(spectrum, r):
    return rf"$\nu_{{{r + 1}}}$ = {spectrum.eigenvalues[r]:.3g}"


def report(name, spectrum, reference, label="paper"):
    print(f"\n{name}")
    print("  SEC  ", " ".join(f"{v:9.4f}" for v in spectrum.eigenvalues[:8]))
    print(f"  {label:5s}", " ".join(f"{v:9.4f}" for v in reference))


def save(figure, name):
    OUTPUT.mkdir(exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.png", dpi=150)
    plt.close(figure)


EXAMPLES = {f.__name__: f for f in (circle, flat_torus, mobius, sphere, torus, genus_two, lorenz63)}

if __name__ == "__main__":
    for example in sys.argv[1:] or EXAMPLES:
        EXAMPLES[example]()
