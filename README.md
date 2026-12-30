# Spectral exterior calculus in Python

An independent implementation of the spectral exterior calculus (SEC) of T. Berry and
D. Giannakis. **The method is theirs, and this repository is not affiliated with them.** If you
use it, please cite their paper:

> T. Berry and D. Giannakis, *Spectral exterior calculus*, Communications on Pure and Applied
> Mathematics 73 (2020), [arXiv:1802.01209](https://arxiv.org/abs/1802.01209).

The SEC builds gradients, vector fields, differential forms and the Laplacian on 1-forms from a
point cloud. Its only input is the eigenbasis of the Laplacian on functions, which diffusion
maps estimate from the data.

![Smoothest eigenforms of a torus](docs/torus.png)

*The four smoothest eigenforms of the Laplacian on 1-forms, from 5000 points on a torus. The
first two have eigenvalues close to zero, one for each of its two independent loops.*

## Install

Python 3.10 or later:

    git clone https://github.com/rros22/spectral-exterior-calculus
    cd spectral-exterior-calculus
    python3 -m venv .venv
    source .venv/bin/activate            # on Windows: .venv\Scripts\activate
    pip install -e ".[examples,test]"

## Use

```python
from spectral_exterior_calculus import SpectralExteriorCalculus, datasets, diffusion_maps

points = datasets.torus(5000)                      # (N, n), one point per row
basis = diffusion_maps(points, n_eigenfunctions=100, bandwidth=0.2)
calculus = SpectralExteriorCalculus(basis, n_frame=20)

spectrum = calculus.one_laplacian()
spectrum.eigenvalues[:3]                           # two near zero: two loops
arrows = calculus.pushforward(spectrum.eigenforms[0], points)   # (N, n), to plot
```

Functions are vectors of Fourier coefficients, and vector fields and 1-forms are matrices of
frame coefficients:

```python
f = basis.coefficients(points[:, 0])               # the coordinate function x
grad_f = calculus.gradient(f)                      # frame coefficients, (M, M)
calculus.divergence(grad_f)                        # equals -calculus.laplacian(f)
basis.values(calculus.metric(f, f))                # |grad f|^2 at each point
```

For your own data, pass an array with one point per row. `suggest_bandwidth(points)` gives a
starting value for the bandwidth. The memory grows with the square of the number of points:
10,000 points need a few gigabytes.

## Examples

`paper_examples.py` repeats the examples of Section 7 of the paper, and prints the eigenvalues
next to those of its Table 2. The figures are saved in `examples/output`.

    python examples/paper_examples.py               # all of them, about a minute
    python examples/paper_examples.py circle torus  # only some: circle, flat_torus, mobius,
                                                    # sphere, torus, genus_two, lorenz63

## Modules

| Module | Contents | Paper |
|---|---|---|
| `diffusion_maps.py` | Laplacian eigenfunctions from a point cloud | 2.1 |
| `basis.py` | Fourier transform on the data, triple products `c_ijk` | 2.2 |
| `tensors.py` | Hodge Grammian `G`, Dirichlet energy `E` and its two parts | Table 3, B.1 |
| `calculus.py` | Operations on functions, vector fields and 1-forms | 2.2 to 2.5 |
| `one_laplacian.py` | Eigenforms of the 1-Laplacian | 2.5, 5 |
| `k_forms.py` | Inner products of k-forms | B.2 |
| `datasets.py` | Point clouds of the examples | 7 |

## Tests

    python -m pytest                     # about a minute
    python -m pytest -m "not slow"       # about 20 seconds

[docs/validation.md](docs/validation.md) explains what they check, and where this
implementation differs from the paper and from the authors' MATLAB code.

## Citation and licence

Cite the paper of Berry and Giannakis for the method. To refer to this implementation, use
[CITATION.cff](CITATION.cff). The code is under the [MIT licence](LICENSE).

It was written for the PhD thesis of Ramon Ros, and is used in
[the-lie-detector](https://github.com/rros22/the-lie-detector) and `beyond-noether`.
