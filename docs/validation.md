# Validation, and differences with the paper

## Validation

1. **Formulas** (`test_formulas.py`, `test_exact_spectra.py`). With exact
   eigenfunctions on the circle, flat torus and sphere, every tensor and spectrum
   agrees with direct integration to rounding error.
2. **The paper's examples** (`test_paper_examples.py`). The circle and flat torus
   reproduce the known spectra and the quoted basis sizes (40 and 107). The Moebius
   band, torus, genus-two surface and sphere give the right Betti numbers.
3. **The authors' MATLAB code**, run in GNU Octave: same leading eigenvalues for the
   circle, the Moebius band and the genus-two surface.

## Where this differs from the paper

- **A misprint in Table 3.** The Hodge Grammian needs `c^1_ikjl`, not `c^1_ijkl`.
  Appendix B.1 and the authors' code have it right.
- **Size of the basis.** The text keeps the directions with `h_ii > 1e-3 h_11`. The
  authors' code keeps one more, and so do we. It matters: on the circle, without it
  the smallest eigenvalue is 0.075 instead of 2.5e-6.
- **Unphysical directions.** Expanding products in finitely many eigenfunctions can
  make `G` and `G + E` indefinite. The authors' code hides this by taking absolute
  values. Here, forms with a negative squared norm are discarded, and negative
  eigenvalues keep their sign so that they can be seen. The two codes then agree
  closely, but not exactly, on the torus, sphere and Lorenz 63.
- **Pushforward.** The paper expands the data coordinates in the M frame functions.
  We use all K, which matters when the arrows are used for more than a plot. Pass
  `truncated=True` for the paper's version.
- **Table 2 is not reproduced digit by digit.** The authors' code with its default
  settings does not give those digits either. Nonzero eigenvalues agree within 1 to
  12%. Those near zero agree only in order of magnitude; for the genus-two surface
  ours (and the authors' code) give about 0.013, against 0.003 in the paper.
- **k-forms.** The paper has no closed formula for the codifferential of k-forms with
  k > 1, so the Laplacian is only available on functions and 1-forms.
