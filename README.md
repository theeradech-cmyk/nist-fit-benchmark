# Does your curve fit depend on where you started?

A reproducible study of nonlinear least-squares fitting on the 27 benchmark
problems of the **NIST Statistical Reference Datasets**, where the right answer
is published and the accuracy of a fit can be measured rather than argued about.

Five fitting strategies, 27 datasets, two questions asked separately:

* did the solver reach the **right minimum** at all?
* once there, how many **correct digits** did the parameters actually have?

![Correct digits per dataset and strategy](results/digits_heatmap.png)

## Why this matters

Nonlinear least-squares solvers are sensitive to the starting values you give
them. On a real dataset you have no reference answer, so a fit that converged to
the wrong solution looks exactly like a fit that converged to the right one: the
solver reports success, the residual plot looks acceptable, and the parameters
you report are wrong.

The NIST suite is the one place where this can be checked. Each dataset ships
with certified parameter values, a certified residual sum of squares, and two
sets of starting values - the first deliberately far from the solution, the
second close to it.

## What the run found

| Strategy | Found the right minimum | >= 6 correct digits in every parameter | Time for the suite |
| --- | --- | --- | --- |
| Levenberg-Marquardt, far start | 26/27 | 23/27 | 0.3 s |
| Trust-region reflective, far start | 27/27 | 24/27 | 0.4 s |
| Levenberg-Marquardt, near start | 27/27 | 24/27 | 0.1 s |
| Multi-start LM (64 starts) | 27/27 | 25/27 | 224 s |
| Differential evolution + LM | 17/27 | 17/27 | 17 s |

Full per-dataset tables are in [RESULTS.md](RESULTS.md).

**1. Plain LM is more robust than its reputation, and fails silently when it
fails.** From the deliberately bad starting values it reached the right minimum
on 26 of 27 datasets. The exception, BoxBOD, is the instructive one: it stopped
at a residual sum of squares 8.4 times the certified value and raised nothing.
The same problem from the same starting point is solved to 9 correct digits by
the trust-region method.

**2. A global optimizer is not a free upgrade.** Differential evolution on the
scalar sum of squares, followed by LM refinement, reached the right minimum on
only 17 of 27 problems. On Kirby2 it finished 215 times above the certified
residual. Throwing away the residual structure that LM exploits costs more than
the global search buys: on this suite it was both less reliable than a plain
local solver and, dataset for dataset, not where the robustness came from.

**2b. Reliability was bought with compute, not with a cleverer algorithm.**
Multi-start LM was the only strategy to reach the right minimum on all 27 and
score six digits on 25 of them - and it took 224 seconds against 0.3 seconds for
a single LM fit, because it simply runs 64 of them per dataset. That is the real
trade: eight seconds per dataset to stop worrying about the starting guess. It
is almost always worth paying, and it is worth knowing that is what you are
paying for.

**3. Finding the minimum and estimating the parameters are different
achievements.** Hahn1 and Kirby2 are reached by every LM-based strategy, and
still yield only 2.2 and 5.1 correct digits. The model is ill-conditioned at the
solution: the data simply does not pin those parameters down. No solver setting
fixes that, and quoting such parameters to four decimals is false precision.

**4. "My fit disagrees with the reference" is often a relabelling.** Nine of the
27 models are sums of interchangeable components - several Gaussians, sums of
exponentials, two periodic terms. On nine runs the fit sat exactly on the
certified minimum yet scored *zero* correct parameter digits, purely because the
components came back in a different order, or with a sign that the model cannot
identify:

* Eckerle4 is `(b1/b2) * exp(-0.5*((x-b3)/b2)^2)`; negating b1 and b2 together
  leaves the curve untouched.
* Gaussian widths enter only as their square, so their sign is arbitrary.
* A negative period in the ENSO model reproduces the same curve with the sine
  coefficient flipped.

Compare parameters only after putting such components in a canonical order -
`src/nist.py` does this explicitly - or compare the fitted curve instead.

**5. Bounds that exclude the answer cannot be rescued by any optimizer.** The
search box used here is built from the starting guess alone (`start ± 3 ×
max(|start|, 1)`), as a user with a rough sense of scale would set it. For
BoxBOD and Rat43 the certified values fall outside that box. This is reported
per dataset rather than quietly fixed, because it is exactly what happens in
practice when a scale assumption is wrong by an order of magnitude.

![Accuracy profile](results/accuracy_profile.png)

## What I would take to your data

* Fit from several starting points and compare the residual sum of squares, not
  just the first fit that converges. It costs seconds and it is the only cheap
  protection against a silent wrong answer.
* Treat a converged status flag as no evidence of anything.
* Before trusting a parameter, check whether the data constrains it: a profile
  of the objective in that parameter takes minutes and settles the question.
* For mixtures and sums of components, canonicalise the component order before
  comparing anything to anything.
* Prefer a solver that exploits the residual structure. Use a global search to
  choose starting points, not to replace the local solver.
* Budget for the multi-start: it is the cheapest reliability you can buy, but it
  is tens of local fits, so say so when you quote a runtime.

## How the accuracy is measured

NIST's log relative error, per parameter:

```
LRE_i = -log10( |estimate_i - certified_i| / |certified_i| )
```

reported as the minimum over the parameters, capped at 15 for double precision.
"Found the right minimum" is a separate test: the achieved residual sum of
squares within 0.1 percent of the certified one.

Every model implemented in `src/nist.py` is checked before any benchmarking:
the residual sum of squares computed at the certified parameter values must
reproduce the certified residual sum of squares. All 27 pass
(`results/model_validation.txt`). A mistyped model is caught there instead of
being silently benchmarked.

## Reproducing it

```bash
pip install -r requirements.txt
./run_all.sh
```

The whole suite takes about four minutes on a laptop; no GPU, no cluster. The
run is seeded, so the multi-start and global-search results are reproducible.

```
src/fetch_data.py        download the NIST .dat files
src/nist.py              file parser, the 27 models, canonical component order
src/validate_models.py   check every model against the certified RSS
src/run_benchmark.py     run the five strategies, write results.csv / .json
src/make_figures.py      the two figures
src/make_report.py       RESULTS.md, generated from results.json
```

Numbers in `RESULTS.md` are generated from the run, never typed in by hand.

## Data

NIST/ITL Statistical Reference Datasets, nonlinear regression collection:
https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml

The dataset files are downloaded by `src/fetch_data.py` and are not
redistributed here. Certified values are NIST's; everything else in this
repository is mine.

## Contact

Theeradech Mookum, PhD - theeradech@mfu.ac.th

Upwork profile: add the link here once the profile is live.

Mathematical modelling, numerical analysis and optimization. I work on parameter
estimation, differential-equation models and scientific computing in Python and
MATLAB.
