# Loss and recovery of associativity for star products built from noncommuting vector fields

Programs for the article by D. Ousmane Samary (2026).

They compute the numerical values and the figures of the article, and they check its main formulas by computer algebra. The theorems are proved by hand in the article: no proof depends on these programs.

## Use

```
pip install -r requirements.txt
python3 run_all.py
```

`run_all.py` runs everything in about ten minutes and writes the output in `results/output.txt`. Each program can also be run alone, for example `python3 checks/check_oscillator.py`. Every check prints `OK` or `FAIL`.

Python 3.8 or later is needed, with numpy, scipy, sympy and matplotlib.

## Numerical calculations

| Program | Content |
|---|---|
| `hyperbolic.py` | functions used by the next two programs: spectrum for the translations of the hyperbolic plane (method of Appendix B), semiclassical rule, and law for large `n` |
| `make_tables.py` | Tables 2 and 3, written as CSV files in `results/` |
| `make_figures.py` | Figures 1 and 2, written in `figures/` |
| `least_squares.py` | numerical minimum given after Proposition A.1 |

## Checks of the formulas

| Program in `checks/` | Content |
|---|---|
| `check_preliminaries.py` | Theorem 2.1, formula (2.7), Propositions 3.6, 3.7 and 6.4 |
| `check_plane_operators.py` | Theorem 4.3, Proposition 4.5, Theorem 5.2, Corollary 5.3, Lemma 6.2, Theorem 6.1 |
| `check_hyperbolic.py` | Proposition 7.1, Theorem 7.2 (order 5), formula (7.11), Theorem 7.7(1) (dimension 4, order 3) |
| `check_charged_products.py` | Theorem 8.2 (order 6), formula (8.12), Propositions 8.4 and 9.4 |
| `check_oscillator.py` | Theorems 9.1 and 9.3, Propositions 9.2, 9.8 and 9.10, formula (9.22), Theorem 11.1 |
| `check_general_dimension.py` | dimension 4+1: Theorems 8.5 (order 4), 9.11, 9.12 and 10.6(1) (order 3) |
| `check_variable_parameter.py` | Theorem 10.1 (order 3), Theorem 10.2 |
| `check_four_coordinates.py` | Theorem 10.4 (order 3) |
| `check_mean_energy.py` | Theorem 11.2 (order 5) |

The orders are those of the expansion in the parameter of the product. The checks use particular functions (polynomials, or polynomials times a Gaussian function) or a finite number of levels, and a few of them are made at one point. They detect errors in the formulas, but they do not replace the proofs.
