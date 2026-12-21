# -*- coding: utf-8 -*-
"""How sharp an ALFS integral is - where the animals are.

An integral lays several frames over each other on the terrain. With the
cameras where they really were, what stood still comes out sharp; with a
camera too high or turned a little, it is smeared along the flight. The
Correction Wizard's track mode searches the correction that makes the
integral sharpest *at the animals that stood still*, and these are the
measures it searches by.

The measures and the way they are put together follow AutoCor, which
optimises a correction by the sharpness inside the labels of a rendered
light field: the variance of the Laplacian and the acutance (the mean
squared gradient), weighted 1.5 : 1, per label, and the labels' scores
combined by a mean that one outlier cannot pull along. Two things differ
here. Every animal's score is taken **relative to its own score at the
start** - a warm stag on cold ground has many times the contrast of a
hare in grass, and would otherwise decide alone. And pixels no frame
covers do not count as edges.

No QGIS, no OpenCV: plain NumPy on the RGBA integral
(``flight_viewer.integral_to_rgba``).
"""

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

#: The weights of AutoCor's default measure.
LAPLACIAN_WEIGHT = 1.5
ACUTANCE_WEIGHT = 1.0
#: Fewer covered pixels than this say nothing.
MIN_PIXELS = 60


def crop_centre(rgba, fraction: float):
    """The middle of an image: *fraction* of each side (1.0 = all of it).
    The animal stands in the middle of its patch, whichever way the
    renderer puts north."""
    image = np.asarray(rgba)
    fraction = float(min(1.0, max(0.05, fraction)))
    if fraction >= 1.0 or image.ndim < 2:
        return image
    height, width = image.shape[:2]
    keep_h = max(3, int(round(height * fraction)))
    keep_w = max(3, int(round(width * fraction)))
    top, left = (height - keep_h) // 2, (width - keep_w) // 2
    return image[top:top + keep_h, left:left + keep_w]


def grey_and_cover(rgba) -> Tuple[np.ndarray, np.ndarray]:
    """``(grey values, which pixels a frame covered)`` of an integral."""
    image = np.asarray(rgba, dtype=np.float64)
    if image.ndim == 2:
        return image, np.ones(image.shape, bool)
    grey = image[..., :3] @ np.array([0.299, 0.587, 0.114])
    covered = image[..., 3] > 0 if image.shape[2] > 3 else np.ones(
        grey.shape, bool)
    return grey, covered


def _inner(covered: np.ndarray) -> np.ndarray:
    """Pixels whose eight neighbours are covered too - so that the edge of
    what the frames saw is not taken for detail."""
    ok = covered[1:-1, 1:-1].copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            ok &= covered[dy:dy + covered.shape[0] - 2,
                          dx:dx + covered.shape[1] - 2]
    return ok


def _usable(rgba):
    grey, covered = grey_and_cover(rgba)
    if grey.ndim != 2 or grey.shape[0] < 3 or grey.shape[1] < 3:
        return None
    inner = _inner(covered)
    if int(inner.sum()) < MIN_PIXELS:
        return None
    return grey, inner


def laplacian_variance(rgba) -> float:
    """The variance of the Laplacian: how much fine detail there is.
    ``nan`` when too little is covered."""
    usable = _usable(rgba)
    if usable is None:
        return float("nan")
    grey, inner = usable
    around = grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
    laplacian = around - 4.0 * grey[1:-1, 1:-1]
    return float(laplacian[inner].var())


def _sobel(grey: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a, b, c = grey[:-2, :-2], grey[:-2, 1:-1], grey[:-2, 2:]
    d, f = grey[1:-1, :-2], grey[1:-1, 2:]
    g, h, i = grey[2:, :-2], grey[2:, 1:-1], grey[2:, 2:]
    return (c + 2.0 * f + i) - (a + 2.0 * d + g), \
        (g + 2.0 * h + i) - (a + 2.0 * b + c)


def acutance(rgba) -> float:
    """The mean squared gradient (Sobel): how steep the edges are."""
    usable = _usable(rgba)
    if usable is None:
        return float("nan")
    grey, inner = usable
    gx, gy = _sobel(grey)
    return float((gx ** 2 + gy ** 2)[inner].mean())


def brenner(rgba) -> float:
    """The Brenner gradient: squared differences two pixels apart, along
    the rows and the columns alike - the flight has no preferred
    direction in the integral."""
    usable = _usable(rgba)
    if usable is None:
        return float("nan")
    grey, inner = usable
    across = (grey[1:-1, 2:] - grey[1:-1, :-2]) ** 2
    down = (grey[2:, 1:-1] - grey[:-2, 1:-1]) ** 2
    return float((across + down)[inner].mean() / 2.0)


def combined(rgba) -> float:
    """AutoCor's measure: Laplacian variance and acutance, 1.5 : 1."""
    fine, steep = laplacian_variance(rgba), acutance(rgba)
    if not (np.isfinite(fine) and np.isfinite(steep)):
        return float("nan")
    return (LAPLACIAN_WEIGHT * fine + ACUTANCE_WEIGHT * steep) / (
        LAPLACIAN_WEIGHT + ACUTANCE_WEIGHT)


#: ``key -> (what the wizard calls it, the measure)``; the first is the
#: default.
METRICS: Dict[str, Tuple[str, Callable]] = {
    "combined": ("Laplacian variance + acutance", combined),
    "laplacian": ("Laplacian variance", laplacian_variance),
    "acutance": ("Acutance (gradients)", acutance),
    "brenner": ("Brenner gradient", brenner),
}


# ---------------------------------------------------------------------------
# Several animals, one number
# ---------------------------------------------------------------------------

def huber_mean(values: Sequence[float], delta: float = 1.5,
               iterations: int = 20) -> float:
    """A mean that an outlier cannot pull along (Huber's M-estimate of
    location): values within *delta* robust standard deviations of the
    middle count fully, those further out less and less."""
    data = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not len(data):
        return float("nan")
    middle = float(np.median(data))
    scale = 1.4826 * float(np.median(np.abs(data - middle)))
    if scale <= 0.0:
        return float(data.mean()) if np.ptp(data) == 0 else middle
    for _ in range(iterations):
        distance = np.abs(data - middle) / scale
        weights = np.where(distance <= delta, 1.0,
                           delta / np.maximum(distance, 1e-12))
        new = float(np.sum(weights * data) / np.sum(weights))
        if abs(new - middle) < 1e-9 * max(1.0, abs(middle)):
            break
        middle = new
    return middle


def trimmed_mean(values: Sequence[float], cut: float = 0.15) -> float:
    """The mean without the lowest and the highest *cut* of the values."""
    data = np.sort([v for v in values if np.isfinite(v)])
    if not len(data):
        return float("nan")
    drop = int(len(data) * cut)
    kept = data[drop:len(data) - drop] if len(data) > 2 * drop else data
    return float(kept.mean())


def _finite(function):
    def aggregate(values):
        data = [v for v in values if np.isfinite(v)]
        return float(function(data)) if data else float("nan")
    return aggregate


#: ``key -> (what the wizard calls it, the aggregation)``.
AGGREGATIONS: Dict[str, Tuple[str, Callable]] = {
    "huber": ("Huber mean (robust)", huber_mean),
    "trimmed": ("Trimmed mean", trimmed_mean),
    "median": ("Median", _finite(np.median)),
    "mean": ("Mean", _finite(np.mean)),
}


def relative(scores: Sequence[float], baseline: Sequence[float]
             ) -> np.ndarray:
    """Each animal's score as a multiple of its own score at the start:
    1.0 = as sharp as it was. ``nan`` where either is unknown, or there
    was nothing to see at the start."""
    scores = np.asarray(scores, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    out = np.full(scores.shape, np.nan)
    ok = np.isfinite(scores) & np.isfinite(baseline) & (baseline > 0)
    out[ok] = scores[ok] / baseline[ok]
    return out


class Scorer:
    """Scores a set of integrals - one per animal - as the search needs
    it: one number, higher = sharper.

    :param metric: a key of :data:`METRICS`
    :param aggregation: a key of :data:`AGGREGATIONS`
    :param regions: per integral, the fraction of its middle that is the
        animal (:func:`crop_centre`); ``None`` = the whole integral
    """

    def __init__(self, metric: str = "combined", aggregation: str = "huber",
                 regions: Optional[Sequence[float]] = None):
        if metric not in METRICS:
            raise ValueError(f"Unknown sharpness measure '{metric}'.")
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"Unknown aggregation '{aggregation}'.")
        self.metric = METRICS[metric][1]
        self.aggregate = AGGREGATIONS[aggregation][1]
        self.regions = None if regions is None else list(regions)
        #: each animal's score at the first call - what "sharper" is
        #: measured against
        self.baseline: Optional[np.ndarray] = None

    def window_score(self, index: int, rgba) -> float:
        """One animal's integral: the measure in the animal's region."""
        if self.regions is not None and index < len(self.regions):
            rgba = crop_centre(rgba, self.regions[index])
        return float(self.metric(rgba))

    def __call__(self, scores: Sequence[float]) -> float:
        """The animals' scores as one number: their gains over the first
        call's scores, combined. The first call returns 1.0 where anything
        could be measured."""
        scores = np.asarray(scores, dtype=float)
        if self.baseline is None:
            self.baseline = scores.copy()
        gains = relative(scores, self.baseline)
        value = self.aggregate(gains)
        return float(value) if np.isfinite(value) else 0.0
