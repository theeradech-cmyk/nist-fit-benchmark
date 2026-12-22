"""Download the NIST StRD nonlinear regression datasets.

The files are the ones NIST publishes at
https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml - each one carries the
model statement, two sets of starting values, the certified parameter values
with their standard deviations, the certified residual sum of squares, and the
observations. They are not redistributed in this repository; this script pulls
them into data/ so a run is reproducible from a clean checkout.
"""

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ceres-solver/ceres-solver/master/data/nist"

DATASETS = [
    "Misra1a", "Chwirut1", "Chwirut2", "Lanczos3", "Gauss1", "Gauss2", "DanWood",
    "Misra1b", "Kirby2", "Hahn1", "Nelson", "MGH17", "Lanczos1", "Lanczos2",
    "Gauss3", "Misra1c", "Misra1d", "Roszman1", "ENSO", "MGH09", "Thurber",
    "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5",
]


def main(out_dir="data"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in DATASETS:
        target = out / f"{name}.dat"
        if target.exists():
            continue
        try:
            with urllib.request.urlopen(f"{BASE}/{name}.dat", timeout=30) as resp:
                target.write_bytes(resp.read())
            print(f"fetched {name}")
        except Exception as exc:
            missing.append((name, exc))
    if missing:
        print("\ncould not fetch:")
        for name, exc in missing:
            print(f"  {name}: {exc}")
        print("\nThe same files are available from the NIST StRD pages:")
        print("  https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml")
        return 1
    print(f"\n{len(DATASETS)} datasets present in {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
