"""Check every implemented model against the certified residual sum of squares.

Run before benchmarking: if a model form is wrong, the RSS computed at the
certified parameter values will not match the value NIST publishes.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nist  # noqa: E402

data_dir = Path(sys.argv[1])
bad = 0
for path in sorted(data_dir.glob("*.dat")):
    p = nist.parse(path)
    got = nist.rss(p, p.certified)
    want = p.certified_rss
    rel = abs(got - want) / want if want else abs(got - want)
    # Lanczos1 is noise-free generated data: the certified RSS (1.4E-25) is far
    # below what double precision can resolve for this model, so both values are
    # numerically zero. Accept when the RSS is negligible against the spread of y.
    scale = float(((p.y - p.y.mean()) ** 2).sum())
    negligible = max(got, want) / scale < 1e-16 if scale > 0 else False
    good = rel < 1e-6 or negligible
    flag = "ok " if good else "BAD"
    if not good:
        bad += 1
    print(f"{flag} {p.name:<9} n={len(p.y):>3} p={p.n_params} "
          f"rss_model={got:.10E} rss_certified={want:.10E} rel={rel:.2E}")
print(f"\n{bad} model(s) failed the certified-RSS check")
sys.exit(1 if bad else 0)
