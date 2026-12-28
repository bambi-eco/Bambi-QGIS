# -*- coding: utf-8 -*-
"""A missing SRT or flight log, approximated from the other one.

Frames are placed by two files: the video's **SRT** says when each frame
was taken, the **AirData flight log** says where the drone was and which
way the camera looked at that time. With one of them missing nothing can
be extracted. For a first look at a flight - with limited accuracy, and
said so wherever it matters - the missing one is made up from the other:

* **an SRT from the flight log** (:func:`srt_from_airdata`): the log marks
  when video was recorded (``isVideo``). The frames of each video are
  spread evenly over its recording, at the video's own frame rate. What is
  not known is how exactly the mark and the first frame coincide: the
  whole video may be off by up to a second or so, which at survey speed
  is some metres along the flight line.
* **a flight log from the SRT** (:func:`airdata_from_srt`): DJI writes a
  part of the log into the SRT - position, height, and on newer drones
  the gimbal's angles. Position there is coarse (it changes about once a
  second, in steps), so it is smoothed; a heading the SRT does not have is
  taken from the direction of travel, and a camera pitch it does not have
  is taken to be straight down. An SRT without positions cannot be used.

Both write ordinary files in the formats the plugin reads anyway, next to
the flight (``<target>/approximated/``), and note in the flight's folder
what was made from what (:func:`mark`) - the Input tab and the frame
extraction say so from then on. Replacing an approximated file by the real
one is all it takes to be rid of the note.

No QGIS here; ``bambi`` (the parsers and the log writer) and OpenCV (to
ask a video for its length) are imported where they are used.
"""

import datetime
import json
import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Where the approximated files of a flight go, and the note about them.
FOLDER = "approximated"
MARKS_FILE = "approximated_inputs.json"
#: What can be approximated: the SRTs of a camera, and the flight log.
SRT_T, SRT_W, AIRDATA = "srt_t", "srt_w", "airdata"
LABELS = {SRT_T: "Thermal SRT (from the flight log)",
          SRT_W: "RGB SRT (from the flight log)",
          AIRDATA: "Flight log (from the SRT)"}

#: The flight log made from an SRT has a row this often.
LOG_STEP_MS = 100
#: Positions in an SRT change in steps about once a second: smoothed over
#: this long.
SMOOTH_SECONDS = 1.5
#: Recordings whose lengths differ by more than this (and more than 3 in
#: a hundred) are not taken for the same one.
TOLERANCE_SECONDS = 5.0
UTC = datetime.timezone.utc


class ApproximationError(RuntimeError):
    """The missing file cannot be made from what is there."""


# ---------------------------------------------------------------------------
# The note in the flight's folder
# ---------------------------------------------------------------------------

def marks_path(target_folder: str) -> str:
    return os.path.join(target_folder, MARKS_FILE)


def read_marks(target_folder: str) -> Dict[str, dict]:
    """``{what: {"files", "made_from", "created", "assumed"}}`` of a
    flight; empty when nothing was approximated."""
    try:
        with open(marks_path(target_folder), encoding="utf-8") as handle:
            marks = json.load(handle)
    except (OSError, ValueError):
        return {}
    return marks if isinstance(marks, dict) else {}


def mark(target_folder: str, what: str, files: Sequence[str],
         made_from: Sequence[str], assumed: Sequence[str] = ()) -> dict:
    """Note that *files* were approximated. :return: the note."""
    marks = read_marks(target_folder)
    marks[what] = {
        "files": [os.path.abspath(path) for path in files],
        "made_from": [os.path.abspath(path) for path in made_from],
        "created": datetime.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "assumed": list(assumed),
    }
    os.makedirs(target_folder, exist_ok=True)
    with open(marks_path(target_folder), "w", encoding="utf-8") as handle:
        json.dump(marks, handle, indent=2)
    return marks[what]


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(
        os.path.abspath(b))


def in_use(target_folder: str, srt_t: Sequence[str] = (),
           srt_w: Sequence[str] = (), airdata: str = "") -> Dict[str, dict]:
    """The notes that apply to what a flight is set to use *now*: a note
    whose files are no longer the ones entered says nothing any more."""
    entered = {SRT_T: [p for p in srt_t if p], SRT_W: [p for p in srt_w if p],
               AIRDATA: [airdata] if airdata else []}
    used = {}
    for what, note in read_marks(target_folder).items():
        files = note.get("files") or []
        if any(_same(path, made) for path in entered.get(what, ())
               for made in files):
            used[what] = note
    return used


def warnings(target_folder: str, srt_t: Sequence[str] = (),
             srt_w: Sequence[str] = (), airdata: str = "") -> List[str]:
    """What to tell the user about the flight's inputs, one line each."""
    lines = []
    for what, note in sorted(in_use(target_folder, srt_t, srt_w,
                                    airdata).items()):
        line = f"{LABELS.get(what, what)} is approximated - positions are " \
               "of limited accuracy."
        if note.get("assumed"):
            line += " Assumed: " + "; ".join(note["assumed"]) + "."
        lines.append(line)
    return lines


def flight_notes(target_folder: str) -> List[str]:
    """What of a flight's inputs is approximated, by what the flight has
    stored as its SRT files and flight log: ``["Thermal SRT (from the
    flight log)", ...]``; empty when nothing is, or nothing is stored."""
    if not os.path.isfile(marks_path(target_folder)):
        return []
    from . import flights

    try:
        stored = flights.load_config(target_folder)
    except Exception:  # noqa: BLE001 - a flight without a stored form
        return []

    def paths(key):
        return [part.strip() for part in str(stored.get(key) or "").split(",")
                if part.strip()]

    used = in_use(target_folder, paths("Input/ThermalSrtPaths"),
                  paths("Input/RgbSrtPaths"),
                  str(stored.get("Input/AirdataPath") or "").strip())
    return [LABELS.get(what, what) for what in sorted(used)]


def survey_notes(flights_of_survey) -> Dict[str, List[str]]:
    """``{flight name: what of its inputs is approximated}`` for the
    flights of a survey (objects with ``name`` and ``target_folder``) that
    have something approximated."""
    found = {}
    for flight in flights_of_survey:
        notes = flight_notes(flight.target_folder)
        if notes:
            found[flight.name] = notes
    return found


#: What a survey tool says about a flight placed by approximated inputs.
SURVEY_WARNING = (
    "its frames were placed with an approximated {what} - positions are of "
    "limited accuracy, good for an overview")


def survey_warnings(flights_of_survey) -> List[str]:
    """One line per flight of a survey whose inputs are approximated."""
    return [f"{name}: " + SURVEY_WARNING.format(
        what=" and ".join(_plain(note) for note in notes))
        for name, notes in survey_notes(flights_of_survey).items()]


def _plain(label: str) -> str:
    """``"Thermal SRT (from the flight log)"`` as it reads in a sentence."""
    return label[0].lower() + label[1:] if label[:1] != "R" else label


def output_folder(target_folder: str) -> str:
    return os.path.join(target_folder, FOLDER)


# ---------------------------------------------------------------------------
# The flight log, read
# ---------------------------------------------------------------------------

def _log_rows(airdata_csv: str) -> List[dict]:
    """The rows of a flight log with the moment (UTC) of each: the log
    gives whole seconds and, beside them, milliseconds since its start."""
    from bambi.airdata.air_data_parser import AirDataParser

    frames = [frame for frame in AirDataParser().parse(airdata_csv)
              if frame is not None and getattr(frame, "time", None) is not None]
    if not frames:
        raise ApproximationError("The flight log has no rows.")
    first = frames[0]
    start = first.datetime
    if not isinstance(start, datetime.datetime):
        raise ApproximationError(
            "The flight log's first row has no date and time "
            "(datetime(utc)).")
    start = start.replace(tzinfo=UTC)
    rows = []
    for frame in frames:
        rows.append({
            "moment": start + datetime.timedelta(
                milliseconds=float(frame.time) - float(first.time)),
            "video": bool(getattr(frame, "isVideo", 0)),
            "frame": frame,
        })
    return rows


def video_runs(rows: Sequence[dict]) -> List[Tuple[int, int]]:
    """``(first row, last row)`` of every stretch the log marks as video
    being recorded."""
    runs, start = [], None
    for index, row in enumerate(rows):
        if row["video"] and start is None:
            start = index
        elif not row["video"] and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(rows) - 1))
    return [run for run in runs if run[1] > run[0]]


def probe_video(path: str) -> Tuple[int, float]:
    """``(frames, frames per second)`` of a video file."""
    import cv2

    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise ApproximationError(f"The video cannot be opened: {path}")
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        rate = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if frames <= 0 or rate <= 0:
        raise ApproximationError(
            f"The video does not say how long it is: {path}")
    return frames, rate


def assign_videos(durations: Sequence[float],
                  runs: Sequence[float]) -> List[Tuple[int, float]]:
    """Which recording of the log each video is, and how far into it the
    video starts: ``[(run, seconds into it), ...]``.

    The videos are in the order they were recorded. A recording is one
    video, or several one after the other - DJI cuts a long recording
    into files of a few gigabytes. A recording none of the videos fits is
    passed over: not every clip of a flight is handed in.

    :param durations: the videos' lengths in seconds
    :param runs: the recordings' lengths in seconds
    :raises ApproximationError: when a video fits no recording that is
        left
    """
    assigned: List[Tuple[int, float]] = []
    run, used = 0, 0.0
    for number, duration in enumerate(durations):
        while True:
            if run >= len(runs):
                raise ApproximationError(
                    f"Video {number + 1} ({duration:.0f} s) fits none of "
                    f"the {len(runs)} recording(s) the flight log marks "
                    f"({', '.join(f'{length:.0f} s' for length in runs)}). "
                    "Are these the videos of this log, in the order they "
                    "were recorded?")
            slack = max(TOLERANCE_SECONDS, 0.03 * runs[run])
            if used + duration <= runs[run] + slack:
                # as the first video of a recording it has to be about as
                # long as the recording, or be followed by the rest of it
                assigned.append((run, used))
                used += duration
                if used >= runs[run] - slack:
                    run, used = run + 1, 0.0
                break
            run, used = run + 1, 0.0
    return assigned


# ---------------------------------------------------------------------------
# An SRT from the flight log
# ---------------------------------------------------------------------------

def _unwrapped(values: Sequence[Optional[float]]) -> Optional[np.ndarray]:
    """Angles in degrees as one continuous line, gaps filled; ``None``
    where there is no angle at all."""
    angles = np.array([np.nan if value is None else float(value)
                       for value in values])
    known = np.isfinite(angles)
    if not known.any():
        return None
    positions = np.arange(len(angles))
    filled = np.interp(positions, positions[known], np.degrees(np.unwrap(
        np.radians(angles[known]))))
    return filled


def _column(rows: Sequence[dict], name: str) -> Optional[np.ndarray]:
    values = np.array([np.nan if getattr(row["frame"], name, None) is None
                       else float(getattr(row["frame"], name))
                       for row in rows])
    known = np.isfinite(values)
    if not known.any():
        return None
    positions = np.arange(len(values))
    return np.interp(positions, positions[known], values[known])


def _srt_block(number: int, start_ms: float, end_ms: float, local, fields
               ) -> str:
    def clock(milliseconds: float) -> str:
        total = int(round(milliseconds))
        hours, rest = divmod(total, 3600000)
        minutes, rest = divmod(rest, 60000)
        seconds, millis = divmod(rest, 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

    stamp = local.strftime("%Y-%m-%d %H:%M:%S.") + f"{local.microsecond // 1000:03d}"
    meta = " ".join(f"[{key}: {value}]" for key, value in fields)
    return (f"{number}\n{clock(start_ms)} --> {clock(end_ms)}\n"
            f"<font size=\"28\">FrameCnt: {number}, DiffTime: "
            f"{int(round(end_ms - start_ms))}ms\n{stamp}\n{meta} </font>\n\n")


def srt_from_airdata(video_paths: Sequence[str], airdata_csv: str,
                     folder: str, utc_offset_hours: float = 0.0,
                     probe: Optional[Callable[[str], Tuple[int, float]]] = None,
                     log: Optional[Callable[[str], None]] = None) -> dict:
    """Write an SRT for each video, with the frame times taken from the
    recordings the flight log marks.

    :param video_paths: the videos of one camera, in recording order
    :param folder: where the SRTs are written
    :param utc_offset_hours: the hours the camera's clock is ahead of UTC
        (the flight's timezone setting): an SRT gives local time
    :param probe: stands in for :func:`probe_video` (tests)
    :return: ``{"files": [srt, ...], "assumed": [...], "frames": n}``
    :raises ApproximationError: no recording in the log, or videos that
        do not fit its recordings
    """
    log = log or (lambda message: None)
    probe = probe or probe_video
    videos = [path for path in video_paths if path]
    if not videos:
        raise ApproximationError("There is no video to make an SRT for.")
    rows = _log_rows(airdata_csv)
    runs = video_runs(rows)
    if not runs:
        raise ApproximationError(
            "The flight log marks no video recording (isVideo), so nobody "
            "can say when the frames were taken.")
    sizes = [probe(path) for path in videos]
    durations = [frames / rate for frames, rate in sizes]
    lengths = [(rows[b]["moment"] - rows[a]["moment"]).total_seconds()
               for a, b in runs]
    placed = assign_videos(durations, lengths)

    seconds = np.array([(row["moment"] - rows[0]["moment"]).total_seconds()
                        for row in rows])
    latitude, longitude = _column(rows, "latitude"), _column(rows, "longitude")
    height = _column(rows, "height_above_takeoff")
    sea = _column(rows, "altitude_above_seaLevel")
    gimbal_yaw = _unwrapped([getattr(row["frame"], "gimbal_heading", None)
                             for row in rows])
    gimbal_pitch = _column(rows, "gimbal_pitch")
    drone_yaw = _unwrapped([getattr(row["frame"], "compass_heading", None)
                            for row in rows])
    offset = datetime.timedelta(hours=float(utc_offset_hours))

    def at(series, when, default=None, angle=False):
        if series is None:
            return default
        value = float(np.interp(when, seconds, series))
        if angle:
            value = (value + 180.0) % 360.0 - 180.0
        return value

    os.makedirs(folder, exist_ok=True)
    written, total = [], 0
    for path, (frames, rate), (run, into) in zip(videos, sizes, placed):
        start = seconds[runs[run][0]] + into
        target = os.path.join(
            folder, os.path.splitext(os.path.basename(path))[0] + ".srt")
        with open(target, "w", encoding="utf-8") as handle:
            for index in range(frames):
                when = start + index / rate
                moment = rows[0]["moment"] + datetime.timedelta(seconds=when)
                fields = []
                if latitude is not None and longitude is not None:
                    fields += [("latitude", f"{at(latitude, when):.7f}"),
                               ("longitude", f"{at(longitude, when):.7f}")]
                if height is not None:
                    fields.append((
                        "rel_alt", f"{at(height, when):.3f} abs_alt: "
                                   f"{at(sea, when, at(height, when)):.3f}"))
                if gimbal_yaw is not None:
                    fields.append((
                        "gb_yaw", f"{at(gimbal_yaw, when, angle=True):.1f} "
                        f"gb_pitch: {at(gimbal_pitch, when, -90.0):.1f} "
                        "gb_roll: 0.0"))
                elif drone_yaw is not None:
                    fields.append((
                        "gb_yaw", f"{at(drone_yaw, when, angle=True):.1f} "
                        f"gb_pitch: {at(gimbal_pitch, when, -90.0):.1f} "
                        "gb_roll: 0.0"))
                handle.write(_srt_block(
                    index + 1, 1000.0 * index / rate,
                    1000.0 * (index + 1) / rate,
                    (moment + offset).replace(tzinfo=None), fields))
        written.append(target)
        total += frames
        where = f", {into:.1f} s into it" if into else ""
        log(f"{os.path.basename(target)}: {frames} frames at {rate:.2f} "
            f"per second, from recording {run + 1} of the flight log{where}")
    assumed = ["each video starts when the flight log marks the start of "
               "its recording (it may be off by a second or so)",
               "the frames are evenly spaced at the video's frame rate"]
    return {"files": written, "assumed": assumed, "frames": total}


# ---------------------------------------------------------------------------
# A flight log from the SRT
# ---------------------------------------------------------------------------

def _smoothed(seconds: np.ndarray, values: np.ndarray,
              window: float = SMOOTH_SECONDS) -> np.ndarray:
    """A running mean over *window* seconds - what takes the steps out of
    a position that changes once a second."""
    if len(values) < 3:
        return values.astype(float)
    step = float(np.median(np.diff(seconds))) or 1.0
    width = max(1, int(round(window / max(step, 1e-6))))
    if width < 2:
        return values.astype(float)
    kernel = np.ones(width) / width
    padded = np.pad(values.astype(float), (width // 2, width - 1 - width // 2),
                    mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _angle(value) -> float:
    """An angle in degrees between 0 and 360."""
    return float(value) % 360.0


def _course(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """The direction of travel in degrees from north, per point; where the
    drone hardly moves, the direction it last went in."""
    north = np.gradient(latitude) * 111320.0
    east = np.gradient(longitude) * 111320.0 * math.cos(
        math.radians(float(np.mean(latitude))))
    course = np.degrees(np.arctan2(east, north)) % 360.0
    moving = np.hypot(north, east) > 0.02           # 2 cm between points
    if not moving.any():
        return np.zeros(len(latitude))
    positions = np.arange(len(course))
    last = np.maximum.accumulate(np.where(moving, positions, -1))
    last[last < 0] = positions[moving][0]
    return course[last]


def airdata_from_srt(srt_paths: Sequence[str], target_csv: str,
                     utc_offset_hours: float = 0.0,
                     log: Optional[Callable[[str], None]] = None) -> dict:
    """Write a flight log made of what the SRTs of one camera say about
    the flight.

    :param srt_paths: the SRTs of one camera, in recording order
    :param utc_offset_hours: the hours the camera's clock is ahead of UTC:
        an SRT gives local time, a flight log UTC
    :return: ``{"files": [csv], "assumed": [...], "rows": n}``
    :raises ApproximationError: an SRT without positions
    """
    from bambi.airdata.air_data_frame import AirDataFrame
    from bambi.airdata.air_data_writer import AirDataWriter
    from bambi.srt.srt_parser import SrtParser

    log = log or (lambda message: None)
    paths = [path for path in srt_paths if path]
    if not paths:
        raise ApproximationError("There is no SRT to make a flight log from.")
    offset = datetime.timedelta(hours=float(utc_offset_hours))
    recordings = []
    for path in paths:
        frames = [frame for frame in SrtParser().parse(path)
                  if frame.timestamp is not None]
        placed = [frame for frame in frames
                  if frame.latitude and frame.longitude]
        if len(placed) < 2 or len(placed) < 0.5 * len(frames):
            raise ApproximationError(
                f"{os.path.basename(path)} carries no positions (latitude "
                "/ longitude), only frame times: a flight log cannot be "
                "made from it. The SRTs of older drones are like that.")
        recordings.append(sorted(placed, key=lambda frame: frame.timestamp))
    recordings.sort(key=lambda frames: frames[0].timestamp)

    assumed = ["positions come from the SRT, which gives them coarsely - "
               f"they are smoothed over {SMOOTH_SECONDS:g} s"]
    first = (recordings[0][0].timestamp - offset).replace(
        microsecond=0, tzinfo=None)
    rows: List = []

    def row(moment, video, **values):
        frame = AirDataFrame()
        frame.datetime = moment
        frame.time = int(round((moment - first).total_seconds() * 1000.0))
        frame.isVideo, frame.isPhoto = (1 if video else 0), 0
        for name, value in values.items():
            setattr(frame, name, value)
        rows.append(frame)
        return frame

    no_yaw = no_pitch = False
    for frames in recordings:
        moments = [(frame.timestamp - offset).replace(tzinfo=None)
                   for frame in frames]
        seconds = np.array([(moment - moments[0]).total_seconds()
                            for moment in moments])
        latitude = _smoothed(seconds, np.array(
            [frame.latitude for frame in frames], float))
        longitude = _smoothed(seconds, np.array(
            [frame.longitude for frame in frames], float))
        height = np.array([0.0 if frame.rel_alt is None else frame.rel_alt
                           for frame in frames], float)
        sea = np.array([np.nan if frame.abs_alt is None else frame.abs_alt
                        for frame in frames], float)
        gimbal = _unwrapped([frame.gb_yaw for frame in frames])
        body = _unwrapped([frame.drone_yaw for frame in frames])
        pitch = [frame.gb_pitch for frame in frames
                 if frame.gb_pitch is not None]
        if gimbal is None and body is None:
            no_yaw = True
            body = np.degrees(np.unwrap(np.radians(
                _course(latitude, longitude))))
        if not pitch:
            no_pitch = True
        pitches = np.array([-90.0 if frame.gb_pitch is None
                            else frame.gb_pitch for frame in frames], float)
        heading = gimbal if gimbal is not None else body

        common = dict(latitude=float(latitude[0]),
                      longitude=float(longitude[0]),
                      height_above_takeoff=float(height[0]),
                      altitude=float(height[0]))
        # a row that is not video before each recording: where one
        # recording ends and the next begins - and, for the first, a whole
        # second to count from (the log gives its start in whole seconds)
        before = moments[0].replace(microsecond=0)
        if not rows or before > rows[-1].datetime:
            row(before - datetime.timedelta(seconds=1 if rows else 0),
                False, **common)
        grid = np.arange(0.0, seconds[-1] + 1e-9, LOG_STEP_MS / 1000.0)
        for when in grid:
            values = dict(
                latitude=float(np.interp(when, seconds, latitude)),
                longitude=float(np.interp(when, seconds, longitude)),
                height_above_takeoff=float(np.interp(when, seconds, height)),
                altitude=float(np.interp(when, seconds, height)),
                compass_heading=_angle(np.interp(
                    when, seconds, body if body is not None else heading)),
                gimbal_heading=_angle(np.interp(when, seconds, heading)),
                gimbal_pitch=float(np.interp(when, seconds, pitches)),
                gimbal_roll=0.0)
            if np.isfinite(sea).all():
                values["altitude_above_seaLevel"] = float(
                    np.interp(when, seconds, sea))
            row(moments[0] + datetime.timedelta(seconds=float(when)), True,
                **values)
        row(moments[-1] + datetime.timedelta(seconds=1), False,
            latitude=float(latitude[-1]), longitude=float(longitude[-1]),
            height_above_takeoff=float(height[-1]),
            altitude=float(height[-1]))
    if no_yaw:
        assumed.append("the SRT gives no heading: the camera is taken to "
                       "look the way the drone flies")
    if no_pitch:
        assumed.append("the SRT gives no camera pitch: the camera is taken "
                       "to look straight down")

    rows.sort(key=lambda frame: frame.time)
    os.makedirs(os.path.dirname(os.path.abspath(target_csv)), exist_ok=True)
    AirDataWriter().write(target_csv, rows)
    log(f"{os.path.basename(target_csv)}: {len(rows)} rows from "
        f"{len(recordings)} SRT file(s)")
    return {"files": [target_csv], "assumed": assumed, "rows": len(rows)}
