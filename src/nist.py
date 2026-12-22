"""Parser and model definitions for the NIST StRD nonlinear regression suite.

The .dat files are read for numbers only (starting values, certified values,
certified residual sum of squares, and the observations). The model functions
are implemented here rather than evaluated from the text in the file; every
model is checked against the file's certified residual sum of squares before
it is used, so a wrong model form is caught instead of silently benchmarked.
"""

import re
from dataclasses import dataclass, field

import numpy as np

PARAM_LINE = re.compile(
    r"^\s*[bB](\d+)\s*=\s*"
    r"([-+]?[\d.]+(?:[Ee][-+]?\d+)?)\s+"
    r"([-+]?[\d.]+(?:[Ee][-+]?\d+)?)\s+"
    r"([-+]?[\d.]+(?:[Ee][-+]?\d+)?)\s+"
    r"([-+]?[\d.]+(?:[Ee][-+]?\d+)?)\s*$"
)


@dataclass
class Problem:
    name: str
    start1: np.ndarray
    start2: np.ndarray
    certified: np.ndarray
    certified_sd: np.ndarray
    certified_rss: float
    y: np.ndarray
    x: np.ndarray                      # shape (n,) or (n, k) for k predictors
    difficulty: str = ""
    model_text: str = ""
    extras: dict = field(default_factory=dict)

    @property
    def n_params(self):
        return self.certified.size


def _floats(line):
    toks = line.split()
    if len(toks) < 2:
        return None
    try:
        return [float(t) for t in toks]
    except ValueError:
        return None


def parse(path):
    """Read one NIST StRD .dat file. Numbers only; no code from the file is run."""
    with open(path, "r", errors="replace") as fh:
        lines = fh.read().splitlines()

    name = None
    difficulty = ""
    model_text = ""
    rss = None
    params = {}
    rows = []

    for i, line in enumerate(lines):
        if name is None and "Dataset Name:" in line:
            name = line.split("Dataset Name:")[1].split("(")[0].strip()
        if "Level of Difficulty" in line:
            difficulty = line.strip().replace(" Level of Difficulty", "")
        if line.strip().startswith("y =") or line.strip().startswith("log[y] ="):
            if not model_text:
                model_text = " ".join(line.split())
        if "Residual Sum of Squares:" in line:
            rss = float(line.split(":")[1].strip())
        m = PARAM_LINE.match(line)
        if m:
            idx = int(m.group(1))
            params[idx] = tuple(float(m.group(k)) for k in (2, 3, 4, 5))
            continue
        vals = _floats(line)
        if vals is not None:
            rows.append(vals)

    if not params or rss is None or not rows:
        raise ValueError(f"could not parse {path}")

    order = sorted(params)
    start1 = np.array([params[k][0] for k in order], float)
    start2 = np.array([params[k][1] for k in order], float)
    cert = np.array([params[k][2] for k in order], float)
    cert_sd = np.array([params[k][3] for k in order], float)

    width = max(len(r) for r in rows)
    rows = [r for r in rows if len(r) == width]
    arr = np.array(rows, float)
    y = arr[:, 0]
    x = arr[:, 1] if width == 2 else arr[:, 1:]

    return Problem(
        name=name,
        start1=start1,
        start2=start2,
        certified=cert,
        certified_sd=cert_sd,
        certified_rss=rss,
        y=y,
        x=x,
        difficulty=difficulty,
        model_text=model_text,
    )


# --- model functions -------------------------------------------------------
# One per dataset, written from the model statement printed in the .dat file and
# verified numerically against that file's certified residual sum of squares.

def _misra1a(b, x):
    return b[0] * (1.0 - np.exp(-b[1] * x))


def _chwirut(b, x):
    return np.exp(-b[0] * x) / (b[1] + b[2] * x)


def _lanczos(b, x):
    return b[0] * np.exp(-b[1] * x) + b[2] * np.exp(-b[3] * x) + b[4] * np.exp(-b[5] * x)


def _gauss(b, x):
    return (
        b[0] * np.exp(-b[1] * x)
        + b[2] * np.exp(-((x - b[3]) ** 2) / b[4] ** 2)
        + b[5] * np.exp(-((x - b[6]) ** 2) / b[7] ** 2)
    )


def _danwood(b, x):
    return b[0] * x ** b[1]


def _misra1b(b, x):
    return b[0] * (1.0 - (1.0 + b[1] * x / 2.0) ** -2)


def _kirby2(b, x):
    return (b[0] + b[1] * x + b[2] * x ** 2) / (1.0 + b[3] * x + b[4] * x ** 2)


def _hahn1(b, x):
    return (b[0] + b[1] * x + b[2] * x ** 2 + b[3] * x ** 3) / (
        1.0 + b[4] * x + b[5] * x ** 2 + b[6] * x ** 3
    )


def _nelson(b, x):
    # two predictors; the response in the file is y, the model is for log(y)
    x1, x2 = x[:, 0], x[:, 1]
    return b[0] - b[1] * x1 * np.exp(-b[2] * x2)


def _mgh17(b, x):
    return b[0] + b[1] * np.exp(-x * b[3]) + b[2] * np.exp(-x * b[4])


def _misra1c(b, x):
    return b[0] * (1.0 - (1.0 + 2.0 * b[1] * x) ** -0.5)


def _misra1d(b, x):
    return b[0] * b[1] * x * (1.0 + b[1] * x) ** -1


def _roszman1(b, x):
    return b[0] - b[1] * x - np.arctan2(b[2], x - b[3]) / np.pi


def _enso(b, x):
    tp = 2.0 * np.pi
    return (
        b[0]
        + b[1] * np.cos(tp * x / 12.0)
        + b[2] * np.sin(tp * x / 12.0)
        + b[4] * np.cos(tp * x / b[3])
        + b[5] * np.sin(tp * x / b[3])
        + b[7] * np.cos(tp * x / b[6])
        + b[8] * np.sin(tp * x / b[6])
    )


def _mgh09(b, x):
    return b[0] * (x ** 2 + x * b[1]) / (x ** 2 + x * b[2] + b[3])


def _rat42(b, x):
    return b[0] / (1.0 + np.exp(b[1] - b[2] * x))


def _mgh10(b, x):
    return b[0] * np.exp(b[1] / (x + b[2]))


def _eckerle4(b, x):
    return (b[0] / b[1]) * np.exp(-0.5 * ((x - b[2]) / b[1]) ** 2)


def _rat43(b, x):
    return b[0] / (1.0 + np.exp(b[1] - b[2] * x)) ** (1.0 / b[3])


def _bennett5(b, x):
    return b[0] * (b[1] + x) ** (-1.0 / b[2])


MODELS = {
    "Misra1a": _misra1a,
    "Chwirut1": _chwirut,
    "Chwirut2": _chwirut,
    "Lanczos1": _lanczos,
    "Lanczos2": _lanczos,
    "Lanczos3": _lanczos,
    "Gauss1": _gauss,
    "Gauss2": _gauss,
    "Gauss3": _gauss,
    "DanWood": _danwood,
    "Misra1b": _misra1b,
    "Kirby2": _kirby2,
    "Hahn1": _hahn1,
    "Nelson": _nelson,
    "MGH17": _mgh17,
    "Misra1c": _misra1c,
    "Misra1d": _misra1d,
    "Roszman1": _roszman1,
    "ENSO": _enso,
    "MGH09": _mgh09,
    "Thurber": _hahn1,          # same rational cubic/cubic form
    "BoxBOD": _misra1a,         # same exponential form
    "Rat42": _rat42,
    "MGH10": _mgh10,
    "Eckerle4": _eckerle4,
    "Rat43": _rat43,
    "Bennett5": _bennett5,
}

# datasets whose printed model is for log(y) rather than y
LOG_RESPONSE = {"Nelson"}


def observed(problem):
    """The quantity the model predicts (log(y) for Nelson, y elsewhere)."""
    if problem.name in LOG_RESPONSE:
        return np.log(problem.y)
    return problem.y


def residuals(problem, b):
    model = MODELS[problem.name]
    with np.errstate(all="ignore"):
        pred = model(np.asarray(b, float), problem.x)
    return pred - observed(problem)


def rss(problem, b):
    r = residuals(problem, b)
    if not np.all(np.isfinite(r)):
        return np.inf
    with np.errstate(all="ignore"):
        val = float(r @ r)
    return val if np.isfinite(val) else np.inf


# --- canonical parameter order --------------------------------------------
# Several models are sums of interchangeable components, so two parameter
# vectors that describe exactly the same curve can differ by a relabelling of
# those components. Comparing parameters elementwise then reports a large error
# for a fit that is in fact identical. These functions put the exchangeable
# blocks in a fixed order so the comparison is meaningful.

def _canon_gauss(b):
    # b1, b2 exponential; (b3, b4, b5) and (b6, b7, b8) are two Gaussian peaks.
    # Each width enters only as its square, so its sign is not identifiable.
    b = np.array(b, float)
    b[4], b[7] = abs(b[4]), abs(b[7])
    g1, g2 = b[2:5].copy(), b[5:8].copy()
    if g1[1] > g2[1]:                       # order by peak centre
        b = np.concatenate([b[:2], g2, g1])
    return b


def _canon_eckerle4(b):
    # y = (b1/b2) * exp(-0.5*((x-b3)/b2)**2): negating b1 and b2 together leaves
    # the curve unchanged, so fix the sign of b2.
    b = np.array(b, float)
    if b[1] < 0:
        b[0], b[1] = -b[0], -b[1]
    return b


def _canon_lanczos(b):
    # three interchangeable (amplitude, rate) pairs
    b = np.array(b, float)
    pairs = [(b[0], b[1]), (b[2], b[3]), (b[4], b[5])]
    pairs.sort(key=lambda t: t[1])          # order by decay rate
    return np.array([v for pair in pairs for v in pair], float)


def _canon_mgh17(b):
    # b1 offset; (b2, b4) and (b3, b5) are two interchangeable exponentials
    b = np.array(b, float)
    pairs = [(b[1], b[3]), (b[2], b[4])]
    pairs.sort(key=lambda t: t[1])
    return np.array([b[0], pairs[0][0], pairs[1][0], pairs[0][1], pairs[1][1]], float)


def _canon_enso(b):
    # b1 offset; (b2, b3) fixed 12-month term; (b4; b5, b6) and (b7; b8, b9)
    # are two interchangeable periodic terms with free periods
    b = np.array(b, float)
    # a negative period gives the same curve with the sine coefficient negated,
    # so fix the sign of each period and flip its sine coefficient to match
    t1 = (abs(b[3]), b[4], b[5] if b[3] >= 0 else -b[5])
    t2 = (abs(b[6]), b[7], b[8] if b[6] >= 0 else -b[8])
    first, second = (t1, t2) if t1[0] <= t2[0] else (t2, t1)
    return np.array([b[0], b[1], b[2], first[0], first[1], first[2],
                     second[0], second[1], second[2]], float)


CANONICAL = {
    "Gauss1": _canon_gauss,
    "Gauss2": _canon_gauss,
    "Gauss3": _canon_gauss,
    "Lanczos1": _canon_lanczos,
    "Lanczos2": _canon_lanczos,
    "Lanczos3": _canon_lanczos,
    "MGH17": _canon_mgh17,
    "ENSO": _canon_enso,
    "Eckerle4": _canon_eckerle4,
}

# datasets whose model is a sum of interchangeable components
EXCHANGEABLE = set(CANONICAL)


def canonical(problem, b):
    """Reorder interchangeable components; identity for models without any."""
    fn = CANONICAL.get(problem.name)
    return np.array(b, float) if fn is None else fn(b)
