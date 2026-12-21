# -*- coding: utf-8 -*-
"""Correction factors from animals that did not move.

The second Correction Wizard (``bambi_track_correction_wizard``). An animal
that stands still while the drone passes is one point on the ground. Each
of its boxes, sent from its frame's camera onto the terrain model, should
land on that point; with a camera that is a little too high, or turned a
little, the boxes of one animal land apart - in a line along the flight.
The correction that brings the boxes of every such animal together is the
flight's correction.

What it needs are tracks made in the picture: imported ones (TRex, a custom
importer) and hand labels. The tracks of the geo-referenced trackers are no
use here - they were *made* by putting boxes together that the present
correction placed near each other, so they agree with it by construction.

Two ways to find the correction, to be used one after the other:

* **from the positions** (:func:`solve`): least squares on how far the
  boxes of each animal land from their common middle;
* **from the sharpness of an ALFS integral** (:func:`sharpness_job`): the
  frames around each animal are laid over each other on the terrain, and
  the correction is searched that makes the result sharpest. This reads
  the pictures instead of the boxes, so it is not limited by how well a
  box was drawn.

Both are wrong about an animal that walked: its boxes do not belong in one
place. The user unticks those; :func:`describe_tracks` points at the ones
whose boxes stay spread out, or march in one direction, after the fit.

No QGIS here. The camera and the terrain come in as a *projector*
(:class:`Projector`, or any object with the same ``ground`` method), so the
solver runs on made-up geometry in the tests.
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import flight_corrections as fc

#: Track runs made in the picture, by kind: TRex tracklets, a custom
#: importer, and labels drawn or imported by hand.
ELIGIBLE_KINDS = ("trex", "import", "manual")
KIND_LABELS = {"trex": "TRex import", "import": "custom import",
               "manual": "labelled by hand"}

#: The six correction factors, in the order of ``flight_corrections``'
#: vectors, and which of them an animal standing still can tell: the
#: height and the heading plainly, the tilts only where the flight turns,
#: and a shift of the whole flight not at all (every box moves with it).
PARAMS = fc.PARAMS
DEFAULT_ACTIVE = (False, False, True, False, False, True)
#: How far the search may go from where it starts: metres, radians.
LIMITS = np.array([50.0, 50.0, 150.0] + [math.radians(20.0)] * 3)
#: Steps for the derivatives: 25 cm, and about a tenth of a degree.
STEPS = np.array([0.25, 0.25, 0.25] + [0.002] * 3)
#: A track needs boxes on this many frames to say anything.
MIN_BOXES = 3
#: How many boxes of one track are used: more make the fit slower, not
#: better - neighbouring frames see the animal from the same place.
MAX_BOXES = 12


class TrackCorrectionError(RuntimeError):
    """The correction cannot be found as asked."""


@dataclass
class Track:
    """An animal's boxes: ``points`` are ``(frame, x, y)``, the middle of
    each box in the pixels of the extracted frame; ``box_px`` is how large
    a box usually is (the median of half its diagonal, in pixels)."""
    track_id: int
    points: List[Tuple[int, float, float]]
    species: str = ""
    kind: str = ""
    box_px: float = 0.0

    @property
    def frames(self) -> Tuple[int, int]:
        return self.points[0][0], self.points[-1][0]

    def sample(self, most: int = MAX_BOXES,
               frames: Optional[Tuple[int, int]] = None
               ) -> List[Tuple[int, float, float]]:
        """At most *most* of the boxes, spread evenly over the track -
        those inside the frame range *frames* where one is given."""
        points = self.points
        if frames is not None:
            points = [p for p in points if frames[0] <= p[0] <= frames[1]]
        if len(points) <= most:
            return list(points)
        chosen = np.unique(np.linspace(0, len(points) - 1, most).round()
                           .astype(int))
        return [points[index] for index in chosen]


# ---------------------------------------------------------------------------
# The tracks of a flight
# ---------------------------------------------------------------------------

def tracks_from_rows(rows: Sequence[dict], kinds: Dict[int, str],
                     species: Optional[Dict[int, str]] = None,
                     skip_frames=()) -> List[Track]:
    """Tracks out of the store's pixel rows (``track_store
    .load_pixel_tracks``): one box per frame, interpolated boxes and those
    on frozen frames left out - nobody saw the animal there.

    :param kinds: ``{track_id: run kind}``
    :param species: ``{track_id: name}``
    :param skip_frames: frames whose picture repeats the one before
    """
    skip = set(skip_frames)
    grouped: Dict[int, Dict[int, Tuple[float, float]]] = {}
    sizes: Dict[int, List[float]] = {}
    for row in rows:
        if row.get("interpolated") or row["frame"] in skip:
            continue
        centre = ((row["x1"] + row["x2"]) / 2.0, (row["y1"] + row["y2"]) / 2.0)
        grouped.setdefault(int(row["track_id"]), {})[int(row["frame"])] = centre
        sizes.setdefault(int(row["track_id"]), []).append(0.5 * math.hypot(
            row["x2"] - row["x1"], row["y2"] - row["y1"]))
    tracks = []
    for track_id in sorted(grouped):
        points = [(frame, x, y)
                  for frame, (x, y) in sorted(grouped[track_id].items())]
        tracks.append(Track(track_id, points,
                            (species or {}).get(track_id, ""),
                            kinds.get(track_id, ""),
                            float(np.median(sizes[track_id]))))
    return tracks


def load_tracks(target_folder: str, modality: str
                ) -> Tuple[List[Track], List[str]]:
    """The tracks of a flight that can be used, and why others cannot.

    :return: ``(tracks, notes)`` - *tracks* are those of the eligible
        runs (:data:`ELIGIBLE_KINDS`) with at least :data:`MIN_BOXES`
        boxes; *notes* say what was left out, for the user
    """
    from . import poses, track_store
    from .exporters import common

    notes: List[str] = []
    active = track_store.active_run(target_folder, modality)
    manual = track_store.manual_run(target_folder, modality)
    runs = [run for run in (active, manual) if run is not None]
    if not runs:
        return [], ["This camera has no tracks."]
    if active is not None and active["kind"] not in ELIGIBLE_KINDS:
        tracker = active.get("tracker") or active["kind"]
        notes.append(
            f"The tracks of the tracker ({tracker}) are not used: a "
            "tracker that follows animals on the ground "
            "put their boxes together by the very correction that is to be "
            "found. Import tracks, or label animals by hand.")

    vocabulary = common.load_vocabulary(target_folder)
    animals = common.animals_by_track(target_folder, modality, vocabulary)
    rows, kinds = [], {}
    for run in runs:
        if run["kind"] not in ELIGIBLE_KINDS:
            continue
        own = track_store.load_pixel_tracks(target_folder, modality,
                                            run["run_id"])
        rows.extend(own)
        kinds.update({int(row["track_id"]): run["kind"] for row in own})
    species = {track_id: animal.get("species", "")
               for track_id, animal in animals.items()}
    tracks = tracks_from_rows(rows, kinds, species,
                              poses.flagged(target_folder, modality))
    short = [track for track in tracks if len(track.points) < MIN_BOXES]
    if short:
        notes.append(f"{len(short)} track(s) with fewer than {MIN_BOXES} "
                     "boxes are left out.")
    return [track for track in tracks if len(track.points) >= MIN_BOXES], notes


# ---------------------------------------------------------------------------
# From the picture onto the ground
# ---------------------------------------------------------------------------

class Projector:
    """Sends a pixel of a frame onto the terrain model, under a correction.

    :param images: the ``images`` of ``poses_{m}.json``
    :param size: ``(width, height)`` of the extracted frames
    :param caster: a ray caster over the DEM (``flight_viewer.make_caster``)
    """

    def __init__(self, images: Sequence[dict], size: Tuple[int, int], caster):
        self.images = images
        self.width, self.height = int(size[0]), int(size[1])
        self.aspect = self.width / float(self.height)
        self.caster = caster

    def camera(self, frame: int, correction: dict):
        from . import flight_viewer as fv

        translation, rotation = fv.correction_for(frame, correction)
        return fv.camera_for_pose(self.images[frame], translation, rotation,
                                  self.aspect)

    def ground(self, points: Sequence[Tuple[int, float, float]],
               correction: dict) -> np.ndarray:
        """``(n, 3)`` ground points of ``(frame, x, y)`` pixels; a row of
        NaN where the frame has no pose or the ray misses the terrain."""
        from . import flight_viewer as fv

        out = np.full((len(points), 3), np.nan)
        origins, directions, rows = [], [], []
        cameras = {}
        for row, (frame, x, y) in enumerate(points):
            if not 0 <= frame < len(self.images):
                continue
            if frame not in cameras:
                try:
                    cameras[frame] = self.camera(frame, correction)
                except Exception:  # noqa: BLE001 - a pose nobody can use
                    cameras[frame] = None
            camera = cameras[frame]
            if camera is None:
                continue
            origins.append(camera.position)
            directions.append(fv.pixel_rays(
                camera, self.width, self.height, [[x, y]])[0])
            rows.append(row)
        if rows:
            out[rows] = fv.cast_rays(self.caster, np.array(origins),
                                     np.array(directions))
        return out


# ---------------------------------------------------------------------------
# How far apart the boxes of an animal land
# ---------------------------------------------------------------------------

def with_vector(correction: dict, entry: Optional[int], vector) -> dict:
    """*correction* with the entry that is being found set to *vector*."""
    translation, rotation = fc.from_vector(vector)
    return fc.set_entry(correction, entry, translation, rotation)


def vector_of(correction: dict, entry: Optional[int]) -> np.ndarray:
    return fc.to_vector(*fc.get_entry(fc.normalized(correction), entry))


def _spread(ground: np.ndarray) -> Tuple[np.ndarray, int]:
    """``(offsets from the middle in the plane, boxes that landed)``."""
    landed = np.isfinite(ground[:, 0])
    if landed.sum() < 2:
        return np.zeros((0, 2)), int(landed.sum())
    plane = ground[landed, :2]
    return plane - plane.mean(axis=0), int(landed.sum())


def residuals(samples: Sequence[Sequence[Tuple[int, float, float]]],
              projector, correction: dict) -> Tuple[np.ndarray, int]:
    """Every box's offset from the middle of its animal's boxes, in metres,
    as one long vector - and how many boxes did not land on the terrain."""
    parts, missed = [], 0
    for points in samples:
        offsets, landed = _spread(projector.ground(points, correction))
        missed += len(points) - landed
        parts.append(offsets.ravel())
    if not parts:
        return np.zeros(0), missed
    return np.concatenate(parts), missed


def rms(values: np.ndarray) -> float:
    """Root mean square offset per box, in metres (x and y together)."""
    if not len(values):
        return float("nan")
    return float(np.sqrt(2.0 * np.mean(np.square(values))))


@dataclass
class TrackFit:
    """How one animal's boxes land: ``spread_m`` is their RMS distance
    from their middle, ``drift_m`` how far the last third of them is from
    the first third - an animal that walked has both."""
    track_id: int
    boxes: int
    spread_m: float
    drift_m: float
    ground: np.ndarray = field(repr=False, default=None)


def fit_of(track: Track, projector, correction: dict,
           frames: Optional[Tuple[int, int]] = None) -> TrackFit:
    points = track.sample(frames=frames)
    ground = projector.ground(points, correction)
    landed = ground[np.isfinite(ground[:, 0])]
    if len(landed) < 2:
        return TrackFit(track.track_id, len(landed), float("nan"),
                        float("nan"), landed)
    offsets = landed[:, :2] - landed[:, :2].mean(axis=0)
    third = max(1, len(landed) // 3)
    first, last = landed[:third, :2], landed[-third:, :2]
    drift = np.linalg.norm(last.mean(axis=0) - first.mean(axis=0))
    return TrackFit(track.track_id, len(landed),
                    float(np.sqrt(np.mean(np.sum(offsets ** 2, axis=1)))),
                    float(drift), landed)


def describe_tracks(tracks: Sequence[Track], projector, correction: dict,
                    frames: Optional[Tuple[int, int]] = None
                    ) -> Dict[int, TrackFit]:
    """:class:`TrackFit` of every track under *correction*."""
    return {track.track_id: fit_of(track, projector, correction, frames)
            for track in tracks}


def suspected_movers(fits: Dict[int, TrackFit], factor: float = 3.0,
                     floor_m: float = 1.0) -> List[int]:
    """The tracks whose boxes stay apart where the others' come together:
    a spread of more than *factor* times the usual one (the median), and
    of more than *floor_m* - probably animals that walked.

    Only a pointer: the user decides. With a correction that is still far
    off every animal looks as if it had moved.
    """
    spreads = [fit.spread_m for fit in fits.values()
               if math.isfinite(fit.spread_m)]
    if len(spreads) < 3:
        return []
    usual = float(np.median(spreads))
    limit = max(floor_m, factor * usual)
    return sorted(track_id for track_id, fit in fits.items()
                  if math.isfinite(fit.spread_m) and fit.spread_m > limit)


# ---------------------------------------------------------------------------
# The correction from the positions
# ---------------------------------------------------------------------------

@dataclass
class Solution:
    """What :func:`solve` found.

    ``vector`` is the entry's six factors (metres, radians);
    ``rms_before`` / ``rms_after`` the boxes' RMS distance from their
    animal's middle; ``undetermined`` the ticked factors these tracks
    could not tell and that were therefore left as they were.
    """
    vector: np.ndarray
    rms_before: float
    rms_after: float
    iterations: int
    tracks: int
    boxes: int
    missed: int
    undetermined: List[str]
    at_limit: List[str]


def _jacobian(function, x, active, steps):
    base = function(x)
    columns = []
    for index in np.flatnonzero(active):
        ahead, behind = x.copy(), x.copy()
        ahead[index] += steps[index]
        behind[index] -= steps[index]
        up, down = function(ahead), function(behind)
        if len(up) != len(base) or len(down) != len(base):
            # a box left the terrain: one-sided, or no say for this factor
            columns.append(np.zeros(len(base)))
            continue
        columns.append((up - down) / (2.0 * steps[index]))
    return base, np.array(columns).T if columns else np.zeros((len(base), 0))


def solve(tracks: Sequence[Track], projector, correction: dict,
          entry: Optional[int] = None,
          active: Sequence[bool] = DEFAULT_ACTIVE,
          frames: Optional[Tuple[int, int]] = None,
          max_iterations: int = 40,
          should_stop: Optional[Callable[[], bool]] = None,
          progress: Optional[Callable[[int, float], None]] = None
          ) -> Solution:
    """The correction that brings the boxes of every animal together.

    Levenberg-Marquardt on :func:`residuals`, over the ticked factors of
    one entry of *correction* - the default, or a frame range.

    :param tracks: the animals that stood still
    :param entry: ``None`` for the default correction, else the index of
        the ``additional`` range that is being found
    :param active: which of the six factors may change (:data:`PARAMS`)
    :param frames: only the boxes on these frames count (a frame range)
    :raises TrackCorrectionError: with too little to go by
    """
    active = np.asarray(active, dtype=bool)
    if not active.any():
        raise TrackCorrectionError("Tick at least one factor to find.")
    samples = [track.sample(frames=frames) for track in tracks]
    samples = [points for points in samples if len(points) >= MIN_BOXES]
    if not samples:
        where = " in the frame range." if frames else "."
        raise TrackCorrectionError(
            f"No ticked track has {MIN_BOXES} boxes{where}")
    correction = fc.normalized(correction)
    start = vector_of(correction, entry)

    def function(vector):
        return residuals(samples, projector,
                         with_vector(correction, entry, vector))[0]

    x = start.copy()
    current = function(x)
    if not len(current):
        raise TrackCorrectionError(
            "None of the boxes lands on the terrain model. Check the DEM "
            "and the camera's poses.")
    before = rms(current)
    cost = float(current @ current)
    damping = 1e-2
    iterations = 0
    sensitivity = np.zeros(6)
    for iterations in range(1, max_iterations + 1):
        if should_stop and should_stop():
            break
        base, jacobian = _jacobian(function, x, active, STEPS)
        if not jacobian.size or len(base) != len(current):
            break
        # per metre / radian: how much the boxes move at all
        sensitivity[np.flatnonzero(active)] = np.sqrt(
            np.mean(jacobian ** 2, axis=0))
        scale = np.maximum(np.linalg.norm(jacobian, axis=0), 1e-9)
        scaled = jacobian / scale
        gradient = scaled.T @ base
        hessian = scaled.T @ scaled
        improved = False
        for _attempt in range(8):
            try:
                step = -np.linalg.solve(
                    hessian + damping * np.eye(len(gradient)), gradient)
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue
            trial = x.copy()
            trial[np.flatnonzero(active)] += step / scale
            trial = np.clip(trial, start - LIMITS, start + LIMITS)
            value = function(trial)
            if len(value) == len(base) and float(value @ value) < cost:
                moved = float(np.max(np.abs(trial - x) / STEPS))
                gained = cost - float(value @ value)
                x, current, cost = trial, value, float(value @ value)
                damping = max(damping / 3.0, 1e-7)
                improved = True
                break
            damping *= 10.0
        if progress:
            progress(iterations, rms(current))
        if not improved or (moved < 1e-3) or gained < 1e-10 * max(cost, 1e-12):
            break

    # A factor these tracks cannot tell moves the boxes by next to nothing
    # compared with the others: in metres per step of its own size.
    effect = sensitivity * STEPS
    strongest = float(effect.max()) if effect.max() > 0 else 0.0
    undetermined = [PARAMS[index] for index in np.flatnonzero(active)
                    if strongest and effect[index] < 0.02 * strongest]
    for name in undetermined:
        x[PARAMS.index(name)] = start[PARAMS.index(name)]
    final = function(x)
    at_limit = [PARAMS[index] for index in np.flatnonzero(active)
                if abs(x[index] - start[index]) >= LIMITS[index] * 0.999]
    missed = residuals(samples, projector,
                       with_vector(correction, entry, x))[1]
    return Solution(
        vector=x, rms_before=before,
        rms_after=rms(final) if len(final) else float("nan"),
        iterations=iterations, tracks=len(samples),
        boxes=sum(len(points) for points in samples), missed=missed,
        undetermined=undetermined, at_limit=at_limit)


def describe_vector(vector) -> str:
    """``"z +4.25 m, yaw +1.90°"``: the factors that are not nought."""
    names = {"tx": ("x", "m"), "ty": ("y", "m"), "tz": ("z", "m"),
             "rx": ("pitch", "°"), "ry": ("roll", "°"), "rz": ("yaw", "°")}
    parts = []
    for index, key in enumerate(PARAMS):
        value = float(vector[index])
        label, unit = names[key]
        if unit == "°":
            value = math.degrees(value)
        if abs(value) < 5e-4:
            continue
        parts.append(f"{label} {value:+.2f}{'' if unit == '°' else ' '}{unit}")
    return ", ".join(parts) or "no correction"


# ---------------------------------------------------------------------------
# The correction from the sharpness of an ALFS integral
# ---------------------------------------------------------------------------

@dataclass
class SharpnessWindows:
    """What the sharpness search renders, one entry per animal:
    ``windows`` are the frames laid over each other, ``extents`` the
    patch of ground ``(lower, upper)`` they are laid on, ``regions`` the
    share of that patch (about its middle) that is the animal itself -
    where the sharpness is measured - and ``track_ids`` whose it is."""
    windows: List[List[int]] = field(default_factory=list)
    extents: List[tuple] = field(default_factory=list)
    regions: List[float] = field(default_factory=list)
    track_ids: List[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.windows)


def _box_metres(track: Track, point, projector, correction) -> float:
    """Half the diagonal of the animal's box on the ground, in metres:
    what its usual size in pixels is at the middle of the track."""
    if track.box_px <= 0.0:
        return 0.0
    frame, x, y = point
    pair = projector.ground([(frame, x, y), (frame, x + track.box_px, y)],
                            correction)
    if not np.all(np.isfinite(pair[:, :2])):
        return 0.0
    return float(np.linalg.norm(pair[1, :2] - pair[0, :2]))


def sharpness_windows(tracks: Sequence[Track], projector, correction: dict,
                      frames: Optional[Tuple[int, int]] = None,
                      per_window: int = 9, margin_m: float = 4.0,
                      most_windows: int = 8, animal_m: float = 1.5
                      ) -> SharpnessWindows:
    """What the sharpness search renders: for each animal the frames it is
    on (at most *per_window*, spread over the track), the patch of ground
    around where it stands - *margin_m* beyond the animal to every side -
    and how much of that patch is the animal.

    An integral of those frames over that patch shows the animal sharp
    when the cameras are right, and smeared along the flight when they are
    not - but only an animal that stood still. The sharpness is measured
    where the animal is (as AutoCor measures inside its labels): the
    ground around it is there so that the animal stays in the picture
    while the search moves the cameras.

    :param animal_m: the least an animal is taken to reach from its
        middle, where its boxes do not say (metres)
    :return: the animals with the most boxes first, at most
        *most_windows* of them
    """
    chosen = sorted(tracks, key=lambda track: -len(track.points))
    found = SharpnessWindows()
    for track in chosen:
        points = track.sample(per_window, frames)
        if len(points) < 2:
            continue
        ground = projector.ground(points, correction)
        landed = ground[np.isfinite(ground[:, 0])]
        if len(landed) < 2:
            continue
        middle = landed[:, :2].mean(axis=0)
        reach = float(np.max(np.linalg.norm(landed[:, :2] - middle, axis=1)))
        # the animal: as far as its boxes land apart now, and its own size
        animal = reach + max(animal_m, _box_metres(
            track, points[len(points) // 2], projector, correction))
        half = animal + margin_m
        found.windows.append([frame for frame, _x, _y in points])
        found.extents.append((middle - half, middle + half))
        found.regions.append(animal / half)
        found.track_ids.append(track.track_id)
        if len(found) >= most_windows:
            break
    return found
