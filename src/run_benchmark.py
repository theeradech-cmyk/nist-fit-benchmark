"""Benchmark nonlinear least-squares strategies on the NIST StRD suite.

Five strategies are run on every dataset:

  lm_start1    Levenberg-Marquardt from NIST "Start 1" (deliberately far)
  lm_start2    Levenberg-Marquardt from NIST "Start 2" (relatively close)
  trf_start1   trust-region reflective from Start 1
  multistart   64 random starts inside a search box, LM from each, best RSS kept
  de_lm        differential evolution over the same box, then LM refinement

Accuracy is scored the way NIST suggests, with the log relative error

    LRE_i = -log10(|estimate_i - certified_i| / |certified_i|)

reported as the minimum over the parameters: the number of correct digits in
the worst-estimated parameter. 0 means no correct digits, 15 is the cap set by
double precision.

Two things are measured separately, because they answer different questions:

  digits      correct digits in the parameters, after the interchangeable
              components of sum-of-components models are put in a fixed order
  rss_digits  agreement between the achieved residual sum of squares and the
              certified one, i.e. whether the solver reached the same minimum
              at all

A fit can reach the certified minimum exactly and still score zero parameter
digits if its components come out in a different order - the usual reason a
mixture fit "disagrees" with a reference result.

The search box is built from the Start 1 values alone - never from the
certified answer - as start1 +/- 3 * max(|start1|, 1) per parameter. That is
what a user with a rough idea of parameter scale would supply. Whether the
certified value actually lies inside that box is recorded per dataset, because
a global search cannot find an answer that its bounds exclude.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nist  # noqa: E402

MAX_DIGITS = 15.0
SEED = 20261220
N_STARTS = 64


def rss_agreement(found, certified):
    """Correct digits in the residual sum of squares: did we reach that minimum?"""
    if not np.isfinite(found):
        return 0.0
    if certified <= 0:
        return MAX_DIGITS if found <= 0 else 0.0
    err = abs(found - certified) / certified
    return MAX_DIGITS if err == 0 else min(MAX_DIGITS, max(0.0, -np.log10(err)))


def lre(estimate, certified):
    """Correct digits in the worst-estimated parameter (NIST log relative error)."""
    estimate = np.asarray(estimate, float)
    certified = np.asarray(certified, float)
    if estimate.size != certified.size or not np.all(np.isfinite(estimate)):
        return 0.0
    out = []
    for e, c in zip(estimate, certified):
        err = abs(e - c) / abs(c) if c != 0 else abs(e - c)
        out.append(MAX_DIGITS if err == 0 else min(MAX_DIGITS, max(0.0, -np.log10(err))))
    return float(min(out))


def search_box(start1):
    """Bounds from the starting guess alone: start1 +/- 3 * max(|start1|, 1)."""
    s = np.maximum(np.abs(start1), 1.0)
    return start1 - 3.0 * s, start1 + 3.0 * s


def _fit(problem, x0, method="lm"):
    fun = lambda b: nist.residuals(problem, b)
    x0 = np.asarray(x0, float)
    try:
        with np.errstate(all="ignore"):
            res = least_squares(fun, x0, method=method, max_nfev=20000,
                                xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if not np.all(np.isfinite(res.x)):
            return x0, nist.rss(problem, x0), "non-finite solution"
        return res.x, nist.rss(problem, res.x), True
    except Exception as exc:
        return x0, nist.rss(problem, x0), type(exc).__name__


def run_multistart(problem):
    """What a practitioner actually does: many starts, keep the lowest RSS."""
    lo, hi = search_box(problem.start1)
    rng = np.random.default_rng(SEED)
    best_x, best_rss = None, np.inf
    for _ in range(N_STARTS):
        x0 = rng.uniform(lo, hi)
        x, rss_val, _ = _fit(problem, x0, "lm")
        if rss_val < best_rss:
            best_x, best_rss = x, rss_val
    return best_x, best_rss


def run_de_lm(problem):
    lo, hi = search_box(problem.start1)
    fun = lambda b: nist.rss(problem, b)
    with np.errstate(all="ignore"):
        de = differential_evolution(
            fun, list(zip(lo, hi)), seed=SEED, maxiter=1500, popsize=25,
            tol=1e-12, mutation=(0.5, 1.0), recombination=0.9, polish=True,
        )
    x, rss_val, _ = _fit(problem, de.x, "lm")
    de_rss = nist.rss(problem, de.x)
    if de_rss < rss_val:                      # refinement did not help
        x, rss_val = de.x, de_rss
    return x, rss_val


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for path in sorted(data_dir.glob("*.dat")):
        p = nist.parse(path)
        # guard: never benchmark a model that does not reproduce the certified RSS
        got, want = nist.rss(p, p.certified), p.certified_rss
        scale = float(((p.y - p.y.mean()) ** 2).sum())
        rel = abs(got - want) / want if want else abs(got - want)
        if not (rel < 1e-6 or (scale > 0 and max(got, want) / scale < 1e-16)):
            raise SystemExit(f"model check failed for {p.name}")

        lo, hi = search_box(p.start1)
        row = {
            "dataset": p.name,
            "difficulty": p.difficulty,
            "n_obs": int(len(p.y)),
            "n_params": int(p.n_params),
            "certified_rss": want,
            "certified_in_box": bool(np.all(p.certified >= lo) and np.all(p.certified <= hi)),
        }

        cert_canon = nist.canonical(p, p.certified)

        def record(key, x, rss_val, note="", seconds=None):
            row[f"{key}_digits"] = round(lre(nist.canonical(p, x), cert_canon), 2)
            row[f"{key}_digits_raw"] = round(lre(x, p.certified), 2)
            row[f"{key}_rss_digits"] = round(rss_agreement(rss_val, want), 2)
            row[f"{key}_rss"] = rss_val
            row[f"{key}_params"] = [float(v) for v in np.asarray(x, float)]
            if seconds is not None:
                row[f"{key}_seconds"] = round(seconds, 3)
            if note:
                row[f"{key}_note"] = note

        t0 = time.time()
        for key, x0, method in (("lm_start1", p.start1, "lm"),
                                ("lm_start2", p.start2, "lm"),
                                ("trf_start1", p.start1, "trf")):
            t = time.time()
            x, rss_val, ok = _fit(p, x0, method)
            record(key, x, rss_val, "" if ok is True else str(ok), time.time() - t)

        t = time.time()
        x, rss_val = run_multistart(p)
        record("multistart", x, rss_val, "", time.time() - t)

        t = time.time()
        x, rss_val = run_de_lm(p)
        record("de_lm", x, rss_val, "", time.time() - t)
        row["exchangeable"] = p.name in nist.EXCHANGEABLE
        row["seconds"] = round(time.time() - t0, 1)

        records.append(row)
        print(f"{p.name:<9} p={p.n_params}  "
              f"LM/far {row['lm_start1_digits']:>5}  "
              f"TRF/far {row['trf_start1_digits']:>5}  "
              f"multi {row['multistart_digits']:>5}"
              f"(rss {row['multistart_rss_digits']:>5})  "
              f"DE+LM {row['de_lm_digits']:>5}"
              f"(rss {row['de_lm_rss_digits']:>5})  "
              f"box{'+' if row['certified_in_box'] else '-'} {row['seconds']:>6}s",
              flush=True)

    (out_dir / "results.json").write_text(json.dumps(records, indent=2))

    keys = ["lm_start1", "lm_start2", "trf_start1", "multistart", "de_lm"]
    cols = (["dataset", "difficulty", "n_obs", "n_params", "exchangeable",
             "certified_in_box"]
            + [f"{k}_digits" for k in keys]
            + [f"{k}_digits_raw" for k in keys]
            + [f"{k}_rss_digits" for k in keys]
            + ["certified_rss"] + [f"{k}_rss" for k in keys]
            + [f"{k}_seconds" for k in keys] + ["seconds"])
    with open(out_dir / "results.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in records:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"\nwrote {out_dir/'results.csv'} and {out_dir/'results.json'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
