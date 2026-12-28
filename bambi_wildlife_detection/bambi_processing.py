# -*- coding: utf-8 -*-
"""
BAMBI Wildlife Detection - Processing Module
=============================================

This module contains the processing logic for all pipeline steps.
"""

import os
import json
from typing import Dict, Any, Optional, List, Sequence

from qgis.PyQt.QtCore import QObject, pyqtSignal

from contextlib import ExitStack, contextmanager
from typing import Callable

from .core.heading import (
    heading_check_message, make_timed_pose_extractor, photo_heading_source,
    resolve_heading_source)
from .core.log_margin import resolve_margin_ms
from .bambi_survey_analytics import SurveyAnalyticsMixin
from .bambi_survey_grid import SurveyGridMixin
from .bambi_survey_trend import SurveyTrendMixin
from .bambi_survey_reaction import SurveyReactionMixin
from .bambi_survey_export import SurveyExportMixin
from .bambi_survey_position import SurveyPositionMixin
from .bambi_survey_report import SurveyReportMixin
from .bambi_environment import ENVIRONMENT_STEPS, EnvironmentMixin
from .core import quiet

# Progress callback receives a single int: percentage 0-100
ProgressCallback = Callable[[int], None]


@contextmanager
def patch_frame_extraction_progress(
        progress_fn: Optional[ProgressCallback],
        total_frames: int,
        log_fn: Optional[Callable[[str], None]] = None,
        log_interval_percent: int = 10,
        cancel_check: Optional[Callable[[], bool]] = None,
):
    """
    Context manager that patches frame extraction to report progress.

    Usage:
        total = count_srt_frames(srt_paths)
        with patch_frame_extraction_progress(progress_fn, total, log_fn, cancel_check=is_cancelled):
            extractor.extract(...)

    :param progress_fn: Function receiving percentage (0-100 int)
    :param total_frames: Total number of frames to extract
    :param log_fn: Optional logging function
    :param log_interval_percent: Log every N percent (default 10)
    :param cancel_check: Optional function that returns True if cancelled
    """
    import bambi.webgl.timed_pose_extractor as tpe_module

    # Get reference to the callback class
    CallbackClass = tpe_module.TimedFrameExtractorCallback

    # Store original __call__
    original_call = CallbackClass.__call__

    # Progress tracking state
    state = {'processed': 0, 'last_logged_percent': -1}

    def patched_call(self, idx, img):
        # Check for cancellation
        if cancel_check is not None and cancel_check():
            raise CancelledException("Frame extraction cancelled")

        # Call original
        result = original_call(self, idx, img)

        # Track progress on success
        if result and total_frames > 0:
            state['processed'] += 1
            current = state['processed']
            percent = int((current / total_frames) * 100)

            # Report percentage via callback
            if progress_fn is not None:
                progress_fn(percent)

            # Log periodically
            if log_fn is not None and percent >= state['last_logged_percent'] + log_interval_percent:
                state['last_logged_percent'] = percent
                log_fn(f"Extracting frames: {current} / {total_frames} ({percent}%)")

        return result

    try:
        # Patch
        CallbackClass.__call__ = patched_call
        yield
    finally:
        # Restore
        CallbackClass.__call__ = original_call


def count_srt_frames(srt_paths: List[str]) -> int:
    """Count total frames in SRT files."""
    from bambi.srt.srt_parser import SrtParser
    parser = SrtParser()
    return sum(len(parser.parse(p)) for p in srt_paths)


def _make_curve_colorizer(parse_fn, colormap: str, curve_cfg: Dict[str, Any]):
    """Build a ThermalColorizer that tone-maps via a curve instead of lo/hi clipping.

    The curve (see ``core.thermal_curve.ThermalCurve``) normalizes the
    temperatures into its own domain and shapes them through the control-
    point curve; out-of-domain pixels clamp to the curve's endpoint values
    rather than being rendered black. Only ``_apply_colormap`` is replaced -
    parsing and BGR conversion stay in the framework class.
    """
    import numpy as np
    from bambi.thermal.thermal_colorizer import ThermalColorizer
    from .core.thermal_curve import ThermalCurve

    class _CurveThermalColorizer(ThermalColorizer):
        def __init__(self, parse_fn, colormap, curve):
            super().__init__(parse_fn=parse_fn, colormap=colormap)
            self.curve = curve

        def _apply_colormap(self, temp):
            norm = self.curve.apply(np.asarray(temp, dtype=np.float32))
            rgba = self._get_cmap()(norm)               # H×W×4 float64
            return (rgba[:, :, :3] * 255).astype(np.uint8)

    return _CurveThermalColorizer(
        parse_fn=parse_fn,
        colormap=colormap,
        curve=ThermalCurve.from_dict(curve_cfg),
    )


#: Worker steps that run a classifier, and which task each restricts itself
#: to. Every one dispatches to ``run_classification``; the restriction travels
#: in the config as ``classification_only``, so they share one entry point and
#: one set of prerequisites. ``classification`` runs whatever is enabled, which
#: is what a scripted run of the whole block wants.
CLASSIFY_STEPS = {
    "classification": (),
    "classify_occlusion": ("occlusion",),
    "classify_species": ("species",),
    "classify_sex": ("sex",),
    "classify_life_stage": ("life_stage",),
}


class ProcessingWorker(QObject):
    """Worker class for background processing."""

    finished = pyqtSignal(str, bool)  # step, success
    error = pyqtSignal(str, str)  # step, error_message
    progress = pyqtSignal(int)  # percentage
    log = pyqtSignal(str)  # log message

    def __init__(self, processor: 'BambiProcessor', step: str, config: Dict[str, Any]):
        super().__init__()
        self.processor = processor
        self.step = step
        self.config = config
        self._cancelled = False

    def cancel(self):
        """Request cancellation of the current processing step."""
        self._cancelled = True

    def is_cancelled(self) -> bool:
        """Check if cancellation has been requested."""
        return self._cancelled

    def run(self):
        """Execute the processing step."""
        try:
            if self.step == "extract_thermal_frames":
                self.processor.extract_thermal_frames(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "extract_rgb_frames":
                self.processor.extract_rgb_frames(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "flight_route":
                self.processor.run_flight_route(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "detection":
                self.processor.run_detection(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "georeference":
                self.processor.run_georeference(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "calculate_fov":
                self.processor.run_calculate_fov(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "tracking":
                self.processor.run_tracking(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "alfs":
                self.processor.run_alfs(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "export_geotiffs":
                self.processor.run_export_geotiffs(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "orthomosaic":
                self.processor.run_orthomosaic(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "sam3_segmentation":
                self.processor.run_sam3_segmentation(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "sam3_georeference":
                self.processor.run_sam3_georeference(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "perpendicular":
                self.processor.run_perpendicular(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "track_perpendicular":
                self.processor.run_track_perpendicular(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled
                )
            elif self.step == "life_stage":
                self.processor.run_life_stage(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled
                )
            elif self.step in CLASSIFY_STEPS:
                # One step per classifier; which one is carried in the config
                # as "classification_only", so the signature stays uniform.
                self.processor.run_classification(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled
                )
            elif self.step == "embeddings":
                self.processor.run_embeddings(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled
                )
            elif self.step == "track_matching":
                self.processor.run_track_matching(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled
                )
            elif self.step == "trex_import":
                self.processor.run_trex_import(self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "custom_import":
                self.processor.run_custom_import(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "density_heatmap":
                self.processor.run_density_heatmap(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled
                )
            elif self.step == "grid_density":
                self.processor.run_grid_density(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "survey_trend":
                self.processor.run_survey_trend(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "drone_reaction":
                self.processor.run_drone_reaction(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "dataset_export":
                self.processor.run_dataset_export(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "position_uncertainty":
                self.processor.run_position_uncertainty(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "survey_report":
                self.processor.run_survey_report(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "census_summary":
                self.processor.run_census_summary(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "track_inventory":
                self.processor.run_track_inventory(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled)
            elif self.step == "coverage_map":
                self.processor.run_coverage_map(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled
                )
            elif self.step == "survey_orthomosaic":
                self.processor.run_survey_orthomosaic(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled
                )
            elif self.step == "distance_sampling":
                self.processor.run_distance_sampling(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled
                )
            elif self.step == "population_estimation":
                self.processor.run_population_estimation(
                    self.config, self.progress.emit, self.log.emit, self.is_cancelled
                )
            elif self.step in ENVIRONMENT_STEPS:
                # One sub-step per environment source, so each can fail or
                # be re-run without touching the others.
                getattr(self.processor, f"run_{self.step}")(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            elif self.step == "habitat_summary":
                self.processor.run_habitat_summary(
                    self.config, self.progress.emit, self.log.emit,
                    self.is_cancelled)
            else:
                raise ValueError(f"Unknown step: {self.step}")

            # Check if cancelled before signaling success
            if self._cancelled:
                self.log.emit(f"{self.step} was cancelled")
                self.finished.emit(self.step, False)
            else:
                _record_step_done(self.step, self.config, self.log.emit)
                self.finished.emit(self.step, True)

        except CancelledException:
            self.log.emit(f"{self.step} was cancelled")
            self.finished.emit(self.step, False)
        except Exception as e:
            import traceback
            from .core.redaction import redact, secrets_of
            tb = traceback.format_exc()
            # An error text can quote a URL or a request, and with it an
            # API key or a token; neither belongs in a log.
            self.error.emit(self.step, redact(f"{str(e)}\n\n{tb}",
                                              secrets_of(self.config)))
            self.finished.emit(self.step, False)


#: Steps that do not record their completion themselves, with the setting
#: that names their camera. A step that is never recorded can never be marked
#: out of date: these stayed "Completed" whatever ran again before them.
_STEPS_RECORDED_BY_WORKER = {
    "flight_route": "flight_route_camera",
    "alfs": "alfs_camera",
    "export_geotiffs": "geotiff_camera",
    "orthomosaic": "ortho_camera",
    "sam3_segmentation": "sam3_camera",
    "sam3_georeference": "sam3_camera",
    "perpendicular": "detection_camera",
    "track_perpendicular": "tracking_camera",
}


def _record_step_done(step: str, config: Dict[str, Any], log_fn=None) -> None:
    """Record that *step* finished, where the worker sees it succeed - so
    every way out of the step is covered. Never fails the step."""
    camera_key = _STEPS_RECORDED_BY_WORKER.get(step)
    if camera_key is None:
        return
    modality = "t" if config.get(camera_key, "T") == "T" else "w"
    try:
        _record_stage(config, step, modality, log_fn=log_fn)
    except Exception as exc:  # noqa: BLE001 - bookkeeping only
        if log_fn:
            log_fn(f"Warning: could not record '{step}' as completed: {exc}")


class _DiscardedWriter:
    """Stands in for a file when legacy text output is switched off.

    Lets the stages keep one code path: they always "write" their text file,
    and the toggle decides whether the bytes reach the disk.
    """

    def write(self, _text: str) -> None:
        pass


def _legacy_text_writer(config: Dict[str, Any], path: str, stack):
    """Open *path* for the legacy text output, or discard the writes.

    Only files with a complete equivalent in the 6.0 store may be routed
    through this - switching the toggle off must never remove the only copy of
    something.
    """
    if not config.get("write_legacy_text_outputs", True):
        return _DiscardedWriter()
    return stack.enter_context(open(path, "w", encoding="utf-8"))


def _frames_reextracted(config: Dict[str, Any], modality: str,
                        log_fn=None) -> None:
    """Flag everything computed from a camera's frames as out of date.

    Frame extraction is not a store stage (its output is the frames folder
    and the poses file), so it is not recorded itself - but a re-extraction
    can renumber every frame, and what was computed from the old frames no
    longer belongs to them. A no-op on a first extraction.
    """
    from .core import stages, store

    target_folder = config.get("target_folder", "")
    if not target_folder or not os.path.isfile(
            store.project_path(target_folder)):
        return
    try:
        stale = stages.mark_dependents_stale(
            target_folder, stages.FRAMES, modality)
    except Exception as exc:  # noqa: BLE001 - never fail an extraction on it
        if log_fn:
            log_fn(f"Warning: could not mark dependent steps out of date: "
                   f"{exc}")
        return
    if stale and log_fn:
        log_fn("Now out of date after re-extracting the frames: " + ", ".join(stale))


def _warn_approximated_inputs(config: Dict[str, Any], log_fn) -> None:
    """Say in the log of an extraction that an SRT or the flight log it
    reads was approximated (core.flight_log_approx): what comes out is
    for a first look."""
    from .core import flight_log_approx

    target_folder = config.get("target_folder", "")
    if not target_folder:
        return
    for line in flight_log_approx.warnings(
            target_folder, config.get("thermal_srt_paths") or (),
            config.get("rgb_srt_paths") or (),
            config.get("airdata_path") or ""):
        log_fn(f"WARNING: {line}")


def _dataset_labels_onto_frames(config: Dict[str, Any], log_fn=None) -> None:
    """For a flight of the BAMBI dataset whose labels were asked for: put
    them on the frames that were just extracted.

    The labels name frames of the published video; an extraction numbers
    its own (:func:`core.bambi_dataset.after_extraction`). Never fails an
    extraction.
    """
    from .core import bambi_dataset

    target_folder = config.get("target_folder", "")
    if not target_folder:
        return
    try:
        bambi_dataset.after_extraction(target_folder, "t", log_fn)
    except Exception as exc:  # noqa: BLE001 - the frames are there all the same
        if log_fn:
            log_fn("Warning: the labels of the BAMBI dataset could not be "
                   f"put on the extracted frames ({exc})")


def _only_labelled_boxes(target_folder: str, modality: str,
                         log_fn=None) -> bool:
    """True when a tracker found nothing to associate because every box of
    the camera is hand-labelled - which is no error: label tracks are tracks
    already, and the (empty) tracker run is recorded beside them."""
    from .core import track_store

    labelled = track_store.labelled_boxes(target_folder, modality)
    if labelled and log_fn:
        log_fn(f"All {labelled} box(es) of this camera are hand-labelled. "
               "They are tracks already, so there is nothing for the "
               "tracker to associate.")
    return bool(labelled)


def _camera_frames(target_folder: str, modality: str, log_fn=None):
    """``(images, {frame: image file})`` of one camera's poses file; both
    empty when it cannot be read.

    The perpendicular steps took the first poses file they found - the
    thermal one - whichever camera the boxes were from. A frame number of an
    RGB box then picked the position and footprint of an unrelated thermal
    frame, and the distance was measured from there.
    """
    path = os.path.join(target_folder, f"poses_{modality}.json")
    if not os.path.exists(path):
        if log_fn:
            log_fn(f"Warning: poses_{modality}.json not found - the distances "
                   "are measured to the whole route instead of to the part "
                   "each frame saw")
        return [], {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            images = json.load(fh).get("images", [])
    except (OSError, ValueError) as exc:
        if log_fn:
            log_fn(f"Warning: could not read poses_{modality}.json: {exc}")
        return [], {}
    frame_to_image = {index: info.get("imagefile", "")
                      for index, info in enumerate(images)
                      if info.get("imagefile", "")}
    if log_fn and frame_to_image:
        log_fn(f"Mapped {len(frame_to_image)} frames to image filenames "
               f"(poses_{modality}.json)")
    return images, frame_to_image


def _is_detection_id(value) -> bool:
    """True for the id of a stored detection - not ``None``, and not the -1
    an interpolated box carries."""
    return value is not None and int(value) >= 0


def _note_labelled_boxes(target_folder: str, modality: str,
                         log_fn=None) -> None:
    """Say that the hand-labelled boxes were left out of a tracker's input."""
    from .core import track_store

    labelled = track_store.labelled_boxes(target_folder, modality)
    if labelled and log_fn:
        log_fn(f"{labelled} hand-labelled box(es) are tracks already and "
               "are not tracked again")


def _extraction_interrupted(config: Dict[str, Any], modality: str,
                            log_fn=None) -> None:
    """Say what a video extraction that stopped half-way leaves behind.

    A re-extraction replaces the frame images as it goes, while the frame
    list (the poses file) is written at the end. Stopped in between - Abort,
    an error - the folder holds some new images under the previous list.
    Nothing to say on a first extraction, or when no images are written.
    """
    if config.get("no_images", False):
        return
    target_folder = config.get("target_folder", "")
    if not os.path.isfile(os.path.join(target_folder,
                                       f"poses_{modality}.json")):
        return
    if log_fn:
        log_fn("Warning: the frame extraction did not finish. Some frame "
               "images are already replaced while the frame list is still "
               "the previous one - run the extraction again before using "
               "the frames.")
    _frames_reextracted(config, modality, log_fn)


def _remove_earlier_frames(config: Dict[str, Any], frames_folder: str,
                           images, log_fn=None) -> None:
    """After a video extraction: drop the frames an earlier one left in
    *frames_folder* that the new frame list does not name."""
    if config.get("input_mode") == "photo" or config.get("no_images", False):
        return
    from .core import poses as poses_core
    removed = poses_core.remove_unlisted_frames(frames_folder, images)
    if removed and log_fn:
        log_fn(f"Removed {removed} frame image(s) of an earlier extraction "
               "that this one does not have")


def _drop_duplicated(frame_indices, images, log_fn=None):
    """*frame_indices* without the duplicated (frozen thermal) frames.

    Their image repeats the previous frame, so a step that looks at the
    image would repeat that frame's result at a new position (core.poses).
    The frame numbers themselves are untouched.
    """
    from .core import poses as poses_core

    kept = poses_core.without_duplicated(frame_indices, images)
    skipped = len(frame_indices) - len(kept)
    if skipped and log_fn:
        log_fn(f"Skipping {skipped} duplicated (frozen thermal) frame(s)")
    return kept


def _record_stage(config: Dict[str, Any], stage: str, modality: str,
                  row_count: Optional[int] = None, log_fn=None) -> None:
    """Record a finished stage and flag whatever depended on it.

    A no-op on projects without a 6.0 store. Failures are deliberately not
    recorded: the previous state stays, and reconciliation against the folder
    is what keeps the answer honest either way.
    """
    from .core import stages, store

    target_folder = config.get("target_folder", "")
    if not target_folder or not os.path.isfile(
            store.project_path(target_folder)):
        return

    stale = stages.mark_complete(target_folder, stage, modality, row_count)
    if stale and log_fn:
        names = ", ".join(stale)
        log_fn(f"Now out of date after re-running '{stage}': {names}")


def _store_class_id(row: Dict[str, Any]) -> int:
    """The class a stored detection carries into geo-referencing and tracking.

    ``species_id`` is the class the store resolved through the project's
    class mapping, and it is what every other reader of the store uses. The
    detector's raw ``source_class`` is only a fallback for rows without one,
    and it is a *label*, not a number: the RGB detector says ``"animal"``
    where the thermal one says ``"0"``, so it cannot be ``int()``-ed blindly.
    """
    species_id = row.get("species_id")
    if species_id is not None:
        return int(species_id)
    source_class = row.get("source_class")
    try:
        return int(float(source_class)) if source_class not in (None, "") else 0
    except (TypeError, ValueError):
        return 0


def _modality_name(modality: str) -> str:
    """The head-facing name of a modality suffix (``t`` -> ``thermal``)."""
    return "thermal" if modality == "t" else "rgb"


def _modality_label(modality: str) -> str:
    """The camera name a user reads (``t`` -> ``Thermal``)."""
    return "Thermal" if modality == "t" else "RGB"


def _slice_progress(progress_fn, index: int, total: int):
    """Map a 0-100 sub-progress onto slice *index* of *total*.

    Classification runs one pass per modality, and a bar that restarts halfway
    through reads as a stall rather than as progress.
    """
    if progress_fn is None or total <= 0:
        return None

    def _scaled(percent):
        span = 100.0 / total
        progress_fn(int(index * span + max(0, min(100, percent)) * span / 100))

    return _scaled


def _describe_frame_source(source: str) -> str:
    """A human phrase for where the votable frames came from."""
    from .core import classification

    return {
        classification.FRAMES_FROM_HEAD: "clear frames per the occlusion "
                                         "classifier",
        classification.FRAMES_FROM_ANNOTATIONS: "clear frames per the stored "
                                                "annotations",
        classification.FRAMES_FROM_ALL: "all frames, as configured",
        classification.FRAMES_FROM_NOTHING: "all frames - no occlusion labels "
                                            "were available to filter by",
    }.get(source, source)


def _describe_frame_sources(sources: Dict[int, str]) -> str:
    """:func:`_describe_frame_source` for the tracks of a run - one phrase
    when they all agree, else each with the number of tracks it holds for."""
    counts: Dict[str, int] = {}
    for source in sources.values():
        counts[source] = counts.get(source, 0) + 1
    if not counts:
        return "no tracks"
    if len(counts) == 1:
        return _describe_frame_source(next(iter(counts)))
    return "; ".join(
        f"{_describe_frame_source(source)}: {n} track(s)"
        for source, n in sorted(counts.items(), key=lambda item: -item[1]))


def _plugin_version() -> str:
    """The plugin version, read from ``metadata.txt``.

    Recorded alongside expensive outputs so a folder says which build produced
    it. Never raises: not knowing the version is not a reason to fail a run.
    """
    path = os.path.join(os.path.dirname(__file__), "metadata.txt")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("version="):
                    return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


class _SingleCameraHead:
    """The classifier for the animals only one camera saw, when the task's
    classifier reads both cameras ("matched") and the user chose "Fall back
    to RGB / thermal".

    A matched classifier takes both cameras' vectors side by side - twice
    the width of one. The fallback used to hand it the one vector there was,
    which it refuses, and the refusal ended the whole classification run. An
    animal one camera saw is a question for the classifier of that camera,
    so this opens the task's single-camera classifier - on first use, since
    most flights have no such animal - and remembers a failure rather than
    repeating it.
    """

    def __init__(self, open_head, modality: str, task: str, log_fn=None):
        self._open = open_head
        self.modality = modality
        self._task = task
        self._log = log_fn
        self._head = None
        self._tried = False
        self.frames = 0

    def get(self):
        """The head, or ``None`` when there is none to fall back on."""
        if not self._tried:
            self._tried = True
            try:
                self._head = self._open()
            except (ValueError, OSError, RuntimeError) as exc:
                if self._log:
                    self._log(
                        f"{self._task}: no {self.modality} classifier to "
                        f"fall back on for animals only one camera saw "
                        f"({exc}) - they are skipped")
        return self._head

    def close(self) -> None:
        if self._head is not None and hasattr(self._head, "close"):
            self._head.close()
        if self.frames and self._log:
            self._log(f"{self._task}: {self.frames} frame(s) of animals only "
                      f"one camera saw were classified by the "
                      f"{self.modality} classifier")


class CancelledException(Exception):
    """Exception raised when a processing step is cancelled."""
    pass


class BambiProcessor(SurveyAnalyticsMixin, SurveyGridMixin,
                     SurveyTrendMixin, SurveyReactionMixin,
                     SurveyExportMixin,
                     SurveyPositionMixin, SurveyReportMixin,
                     EnvironmentMixin):
    """Main processing class for BAMBI wildlife detection pipeline."""

    # Default detection models per modality: HuggingFace repo, path of the
    # weights file inside the repo, and the local filename used in the shared
    # bambi_deps/models/ cache.
    DEFAULT_MODELS = {
        "T": {
            "repo": "cpraschl/bambi-thermal-detection",
            "remote_path": "thermal_animal_detector.pt",
            "filename": "thermal_animal_detector.pt",
        },
        "W": {
            "repo": "cpraschl/bambi-models",
            "remote_path": "rgb/weights/best.pt",
            "filename": "rgb_animal_detector.pt",
        },
    }

    @staticmethod
    def _get_default_model_dir() -> str:
        """Return the shared directory used to cache the default detection model.

        Uses the QGIS profile's ``bambi_deps/models/`` folder so the model is
        downloaded once and shared across all projects, rather than being
        re-downloaded into every project's output folder.
        """
        try:
            from qgis.core import QgsApplication
            return os.path.join(
                QgsApplication.qgisSettingsDirPath(), 'bambi_deps', 'models'
            )
        except Exception:
            import tempfile
            return os.path.join(tempfile.gettempdir(), 'bambi_deps', 'models')

    def __init__(self):
        """Initialize the processor."""
        pass

    @staticmethod
    def generate_flat_surface_mesh(
        lat: float,
        lon: float,
        flat_surface_msl: float,
        extent_m: float,
        output_glb_path: str,
        output_json_path: str,
        epsg: int = 0,
    ):
        """Generate a flat horizontal GLB mesh for use as a DEM.

        The mesh is centred at (lat, lon), spans ±extent_m in local X and Y, and sits
        at local z = 0 (the origin altitude equals flat_surface_msl, so cameras at GPS
        altitude H m MSL have local z = H − flat_surface_msl).

        epsg should match the plugin's target CRS (target_epsg in config) so the JSON
        origin is in the same projected CRS as the poses file.  When 0, the UTM zone is
        auto-detected from the centroid longitude.

        The companion JSON uses the same format as a regular DEM JSON so the file can
        be loaded without any special handling.

        Returns (output_glb_path, output_json_path).
        """
        import gltflib as gl
        from pyproj import Transformer
        import numpy as np

        # Use caller-supplied EPSG (must match target_epsg in plugin config so that
        # the JSON origin is in the same CRS as poses_*.json).  Fall back to
        # auto-detecting the UTM zone only when no EPSG is given.
        if not epsg:
            utm_zone = int((lon + 180) / 6) + 1
            epsg = 32600 + utm_zone if lat >= 0 else 32700 + utm_zone
        x_utm, y_utm = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        ).transform(lon, lat)

        # Flat quad at local z = 0, spanning ±extent_m in X and Y
        e = float(extent_m)
        vertices = np.array([
            [-e, -e, 0.0],
            [e, -e, 0.0],
            [e, e, 0.0],
            [-e, e, 0.0],
        ], dtype=np.float32)
        uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        indices = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)

        vb = vertices.tobytes()
        ub = uvs.tobytes()
        ib = indices.flatten().tobytes()

        def _align4(n):
            return (4 - n % 4) % 4

        u_off = len(vb) + _align4(len(vb))
        i_off = u_off + len(ub) + _align4(len(ub))
        total = i_off + len(ib) + _align4(len(ib))
        buf = bytearray(total)
        buf[0:len(vb)] = vb
        buf[u_off:u_off + len(ub)] = ub
        buf[i_off:i_off + len(ib)] = ib

        model = gl.GLTFModel(
            asset=gl.Asset(version='2.0'), scene=0,
            scenes=[gl.Scene(nodes=[0])],
            nodes=[gl.Node(mesh=0)],
            meshes=[gl.Mesh(primitives=[gl.Primitive(
                attributes=gl.Attributes(POSITION=0, TEXCOORD_0=1), indices=2,
            )])],
            bufferViews=[
                gl.BufferView(buffer=0, byteOffset=0, byteLength=len(vb)),
                gl.BufferView(buffer=0, byteOffset=u_off, byteLength=len(ub)),
                gl.BufferView(buffer=0, byteOffset=i_off, byteLength=len(ib)),
            ],
            accessors=[
                gl.Accessor(bufferView=0,
                            componentType=gl.ComponentType.FLOAT.value, count=4,
                            type=gl.AccessorType.VEC3.value,
                            min=vertices.min(axis=0).tolist(),
                            max=vertices.max(axis=0).tolist()),
                gl.Accessor(bufferView=1,
                            componentType=gl.ComponentType.FLOAT.value, count=4,
                            type=gl.AccessorType.VEC2.value),
                gl.Accessor(bufferView=2,
                            componentType=gl.ComponentType.UNSIGNED_INT.value, count=6,
                            type=gl.AccessorType.SCALAR.value),
            ],
            buffers=[gl.Buffer(byteLength=total)],
        )
        gl.GLTF(model=model, resources=[gl.GLBResource(data=bytes(buf))]).export_glb(output_glb_path)

        dem_meta = {
            "origin": [x_utm, y_utm, float(flat_surface_msl)],
            "origin_wgs84": {
                "latitude": lat,
                "longitude": lon,
                "altitude": float(flat_surface_msl),
            },
            "crs": f"EPSG:{epsg}",
        }
        with open(output_json_path, 'w') as _f:
            json.dump(dem_meta, _f, indent=2)

        # GeoJSON polygon covering the mesh extent (for debugging in QGIS / any GIS tool)
        inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        corners_utm = [
            (x_utm - e, y_utm - e),
            (x_utm + e, y_utm - e),
            (x_utm + e, y_utm + e),
            (x_utm - e, y_utm + e),
        ]
        ring = [[round(lo, 8), round(la, 8)]
                for lo, la in (inv.transform(cx, cy) for cx, cy in corners_utm)]
        ring.append(ring[0])  # close the ring
        geojson_path = output_json_path.replace(".json", ".geojson")
        with open(geojson_path, 'w') as _f:
            json.dump({
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {
                        "flat_surface_msl": float(flat_surface_msl),
                        "extent_m": float(extent_m),
                        "crs": f"EPSG:{epsg}",
                    },
                }],
            }, _f, indent=2)

        return output_glb_path, output_json_path

    @staticmethod
    def get_correction_for_frame(frame_idx: int, config: Dict[str, Any]) -> Dict[str, Any]:
        """Get the appropriate correction factors for a given frame index.

        Single source: :func:`core.corrections.correction_for_frame_config`.
        """
        from .core.corrections import correction_for_frame_config
        return correction_for_frame_config(frame_idx, config)

    def download_default_model(self, log_fn=None, camera: str = "T") -> str:
        """The default detection model of *camera*, in the shared
        ``bambi_deps/models/`` folder of the QGIS profile - downloaded from
        Hugging Face where it is not there yet.

        The file is the one this release was tested with
        (:mod:`core.model_pins`): fetched at its pinned commit and checked
        against its published size and SHA-256, also when it is already
        there. It used to come from the repository's current state, and any
        file over a megabyte passed - a model could change unnoticed, and a
        download cut off half-way was used.

        :param log_fn: Optional logging function
        :param camera: Modality to fetch the model for ("T" thermal, "W" RGB)
        :return: Path to the model
        """
        from .core import model_pins

        model_spec = self.DEFAULT_MODELS.get(camera, self.DEFAULT_MODELS["T"])
        models_folder = self._get_default_model_dir()
        os.makedirs(models_folder, exist_ok=True)
        model_path = os.path.join(models_folder, model_spec["filename"])

        repo, remote = model_spec["repo"], model_spec["remote_path"]
        pin = model_pins.pin_of(repo, remote)
        url = model_pins.resolve_url(repo, remote)
        if log_fn and not os.path.isfile(model_path):
            log_fn(f"Downloading model from HuggingFace: {repo}")
            log_fn("This may take a few minutes...")
        try:
            path = model_pins.ensure(
                model_path, url, pin, what="detection model",
                min_size=1000000, log_fn=log_fn)
        except Exception as e:
            from .core.redaction import redact
            raise RuntimeError(
                f"Failed to download model automatically.\n\n"
                f"Please download manually:\n"
                f"1. Download: {url}\n"
                f"   (rename it to: {model_spec['filename']})\n"
                f"2. Save to: {model_path}\n\n"
                f"Or specify a local model path in the Parameters tab.\n\n"
                f"Error: {redact(e)}") from e
        if log_fn:
            log_fn(f"Detection model: {path}")
        return path

    def _get_extraction_prerequisites(self, config: Dict[str, Any]):
        """Get common prerequisites for frame extraction.

        :param config: Configuration dictionary
        :return: Tuple of (target_folder, rel_transformer, ad_origin)
        """
        from pyproj import CRS, Transformer
        from bambi.airdata.air_data_frame import AirDataFrame

        target_folder = config["target_folder"]
        target_epsg = config.get("target_epsg", 32633)
        path_to_dem_json = config.get("alfs_dem_metadata_path")

        # Create target folder
        os.makedirs(target_folder, exist_ok=True)

        # Setup coordinate transformer
        input_crs = CRS.from_epsg(4326)
        target_crs = CRS.from_epsg(target_epsg)

        rel_transformer = Transformer.from_crs(input_crs, target_crs)
        with open(path_to_dem_json, "r") as f:
            dem_json = json.load(f)

        origin_wgs84 = dem_json.get("origin_wgs84", {})
        origin_list = dem_json.get("origin", [0, 0, 0])

        origin_lat = float(origin_wgs84.get("latitude", 0.0))
        origin_lon = float(origin_wgs84.get("longitude", 0.0))
        origin_alt = float(origin_wgs84.get("altitude", origin_list[2] if len(origin_list) > 2 else 0.0))

        # Sanity check: if the stored origin_wgs84 latitude is essentially zero but the
        # DEM origin field contains a non-equatorial latitude, the origin_wgs84 was
        # likely computed incorrectly (e.g. WGS84 degree values were fed into a UTM→WGS84
        # transformer).  Fall back to interpreting the origin field as [longitude, latitude,
        # altitude] in WGS84, which is how the DEM downloader stores the raw bounds corner.
        #
        # The fallback must only fire when the origin field really *is* in degrees.  For
        # survey areas near the equator a correct origin_wgs84 latitude is legitimately
        # close to zero while origin holds projected UTM metres (northings up to 10⁷) -
        # feeding those into the WGS84→UTM transformer yields inf and every camera
        # position becomes -Infinity.  Require plausible lon/lat magnitudes first.
        _origin_looks_like_degrees = len(origin_list) >= 2 and all([
            abs(float(origin_list[0])) <= 180.0,
            abs(float(origin_list[1])) <= 90.0,
        ])
        if abs(origin_lat) < 0.01 and _origin_looks_like_degrees and abs(float(origin_list[1])) > 0.01:
            origin_lon = float(origin_list[0])
            origin_lat = float(origin_list[1])
            origin_alt = float(origin_list[2]) if len(origin_list) > 2 else 0.0

        if not (-90.0 <= origin_lat <= 90.0 and -180.0 <= origin_lon <= 180.0):
            raise RuntimeError(
                f"DEM origin resolves to an invalid WGS84 coordinate "
                f"(lat={origin_lat}, lon={origin_lon}).  Camera positions cannot be "
                f"computed relative to it.\n\n"
                f"Check the 'origin_wgs84' / 'origin' fields in "
                f"{os.path.basename(path_to_dem_json)} - regenerating the DEM mesh "
                f"(Load/Generate DEM) usually repairs them."
            )

        ad_origin = AirDataFrame()
        ad_origin.latitude = origin_lat
        ad_origin.longitude = origin_lon
        ad_origin.altitude = origin_alt

        return target_folder, rel_transformer, ad_origin

    def extract_thermal_frames(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Extract frames from thermal drone videos or photos.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        :param cancel_check: Optional function that returns True if cancelled
        """
        if log_fn:
            log_fn("=" * 50)
            log_fn("Extracting THERMAL frames...")
            log_fn("=" * 50)
            _warn_approximated_inputs(config, log_fn)

        # Check for cancellation before starting
        if cancel_check and cancel_check():
            raise CancelledException("Cancelled before starting")

        target_folder, rel_transformer, ad_origin = self._get_extraction_prerequisites(config)
        airdata_path = config.get("airdata_path", "")

        frames_folder_t = os.path.join(target_folder, "frames_t")
        os.makedirs(frames_folder_t, exist_ok=True)
        target_poses_t = os.path.join(target_folder, "poses_t.json")
        video_flagging = None   # set by a video extraction (core.poses)

        if config.get("input_mode") == "photo":
            from bambi.webgl.photo_pose_extractor import UniqueMatchPhotoPoseExtractor
            from bambi.thermal.thermal_colorizer import ThermalColorizer

            calibration_res = config.get("thermal_photo_calibration_data")
            if calibration_res is None:
                calib_path = config.get("thermal_photo_calibration_path", "")
                if not calib_path:
                    raise ValueError(
                        "No thermal photo calibration provided. "
                        "Please select a preset or specify a calibration file path."
                    )
                with open(calib_path) as f:
                    calibration_res = json.load(f)
            if calibration_res is None:
                raise ValueError("Thermal photo calibration data is None. Check the calibration file or preset.")

            colormap = config.get("thermal_photo_colormap")
            lo_threshold = config.get("thermal_photo_lo_threshold")
            hi_threshold = config.get("thermal_photo_hi_threshold")
            curve_cfg = config.get("thermal_photo_curve")
            thermal_colorizer = None
            thermal_instance = None

            if any(v is not None for v in
                   (colormap, lo_threshold, hi_threshold, curve_cfg)):
                import numpy as np
                from .bambi_thermal import Thermal
                thermal_instance = Thermal(dtype=np.float32)
                if curve_cfg is not None:
                    thermal_colorizer = _make_curve_colorizer(
                        parse_fn=thermal_instance.parse,
                        colormap=colormap or "white-hotspot",
                        curve_cfg=curve_cfg,
                    )
                    if log_fn:
                        log_fn(
                            f"Thermal curve mapping "
                            f"({thermal_colorizer.curve.describe()}) with "
                            f"colormap '{colormap or 'white-hotspot'}' will "
                            f"be applied during frame extraction."
                        )
                else:
                    thermal_colorizer = ThermalColorizer(
                        parse_fn=thermal_instance.parse,
                        colormap=colormap or "white-hotspot",
                        lo_threshold=lo_threshold,
                        hi_threshold=hi_threshold,
                    )
                    if log_fn:
                        log_fn(
                            f"Thermal colormap '{colormap or 'white-hotspot'}' will be applied "
                            f"during frame extraction."
                        )

            # Build extension patterns once (shared by EXIF fallback + extractor)
            _ext_suffixes = (".JPG", ".jpg", ".jpeg", ".JPEG", ".tiff", ".TIFF", ".png", ".PNG")
            if config.get("thermal_photo_filter"):
                photo_extensions_t = tuple(
                    f"{p}{e}" for p in ("*_T_*", "*_T") for e in _ext_suffixes
                )
                if log_fn:
                    log_fn("Thermal filter active: only images with _T_ or _T in filename")
            else:
                photo_extensions_t = ("*.JPG", "*.jpg", "*.jpeg", "*.JPEG",
                                      "*.tiff", "*.TIFF", "*.png", "*.PNG")

            from .core.calibration_check import (
                enforce_calibration_resolution, first_photo_in)
            enforce_calibration_resolution(
                calibration_res,
                first_photo_in(config["thermal_photo_dir"], photo_extensions_t),
                "thermal photo calibration", log_fn=log_fn,
                allow_mismatch=config.get("allow_calibration_mismatch", False))

            # EXIF fallback: reconstruct AirData CSV when no flight log is available
            _use_ordered_t = False
            if not airdata_path or not os.path.exists(airdata_path):
                if log_fn:
                    log_fn("No AirData file – reconstructing flight log from image EXIF…")
                import glob as _glob
                from bambi.airdata.air_data_from_exif_parser import write_airdata_csv_from_exif
                _img_paths = sorted(set(
                    p for ext in photo_extensions_t
                    for p in _glob.glob(os.path.join(config["thermal_photo_dir"], ext))
                ))
                _synthetic_csv = os.path.join(target_folder, "airdata_from_exif_t.csv")
                try:
                    _n = write_airdata_csv_from_exif(_img_paths, _synthetic_csv)
                except Exception as _exc:
                    raise RuntimeError(
                        f"No AirData file and EXIF fallback failed: {_exc}"
                    ) from _exc
                airdata_path = _synthetic_csv
                _use_ordered_t = True
                if log_fn:
                    log_fn(f"Reconstructed {_n} AirData row(s) from EXIF.")

            try:
                if _use_ordered_t:
                    from bambi.webgl.photo_pose_extractor import OrderedPhotoPoseExtractor
                    extractor = OrderedPhotoPoseExtractor(
                        rel_transformer=rel_transformer,
                        calibration_res=calibration_res,
                        thermal_colorizer=thermal_colorizer,
                        heading_source=photo_heading_source(resolve_heading_source(config)),
                    )
                else:
                    extractor = UniqueMatchPhotoPoseExtractor(
                        rel_transformer=rel_transformer,
                        calibration_res=calibration_res,
                        thermal_colorizer=thermal_colorizer,
                        heading_source=photo_heading_source(resolve_heading_source(config)),
                    )
                if log_fn:
                    log_fn(f"Photo mode: processing images in {config['thermal_photo_dir']}")
                    # Monkey-patch per-image progress logging onto this instance
                    # only - the class method is never touched.
                    _orig_undistort = extractor._undistort_and_save
                    _img_counter = [0]

                    def _logged_undistort(source_path, filename, output_dir):
                        _img_counter[0] += 1
                        log_fn(f"  [{_img_counter[0]}] {filename}")
                        return _orig_undistort(source_path, filename, output_dir)

                    extractor._undistort_and_save = _logged_undistort

                extractor.extract(
                    photo_dir=config["thermal_photo_dir"],
                    airdata_csv=airdata_path,
                    output_path=target_poses_t,
                    output_image_dir=frames_folder_t,
                    photo_timezone_offset_hours=config.get("timezone_offset_hours", 1.0),
                    origin=ad_origin,
                    skip=config.get("extract_skip", 0),
                    limit=config.get("extract_limit"),
                    extensions=photo_extensions_t,
                    no_images=config.get("no_images", False),
                )
            finally:
                if thermal_instance is not None:
                    thermal_instance.close()
        else:
            from bambi.video.calibrated_video_frame_accessor import CalibratedVideoFrameAccessor
            from bambi.webgl.timed_pose_extractor import TimedPoseExtractor
            from bambi.domain.camera import Camera
            from dateutil import tz as _dateutil_tz

            thermal_video_paths = config["thermal_video_paths"]
            thermal_srt_paths = config["thermal_srt_paths"]

            _tz_offset_hours = config.get("timezone_offset_hours", 1.0)
            _video_tz = _dateutil_tz.tzoffset(None, int(_tz_offset_hours * 3600))

            calibration_res = config.get("thermal_calibration_data")
            if calibration_res is None:
                with open(config["thermal_calibration_path"]) as f:
                    calibration_res = json.load(f)

            from .core.calibration_check import enforce_calibration_resolution
            enforce_calibration_resolution(
                calibration_res, thermal_video_paths, "thermal calibration",
                log_fn=log_fn,
                allow_mismatch=config.get("allow_calibration_mismatch", False))

            accessor = CalibratedVideoFrameAccessor(
                calibration_res,
                preserve_aspect_ratio=config.get("preserve_aspect_ratio", False))
            padding_ms = resolve_margin_ms(
                config, TimedPoseExtractor, airdata_path, thermal_srt_paths, _video_tz,
                "Thermal", log_fn=log_fn)
            extractor = make_timed_pose_extractor(
                TimedPoseExtractor, accessor, config, padding_ms=padding_ms,
                rel_transformer=rel_transformer,
                camera_name=Camera.from_string("T"),
            )

            total_frames = count_srt_frames(thermal_srt_paths)
            if log_fn:
                log_fn(f"Processing {total_frames} frames...")

            # Frozen thermal frames (shutter closed for calibration) are
            # kept and marked "duplicated" instead of dropped, so the frame
            # index stays the video's frame number (core.poses).
            from .core import poses as poses_core
            flag_duplicates = bool(config.get("flag_duplicate_frames", False))
            try:
                with patch_frame_extraction_progress(progress_fn, total_frames, log_fn, cancel_check=cancel_check):
                    poses_core.extract_with_flag(
                        extractor.extract,
                        frames_folder_t, airdata_path, thermal_video_paths, thermal_srt_paths,
                        flag_duplicates=flag_duplicates,
                        origin=ad_origin, include_gps=True,
                        skip=config.get("extract_skip", 0),
                        limit=config.get("extract_limit"),
                        sampling_rate=config.get("extract_sampling_rate") or 0,
                        timezone=_video_tz,
                        no_images=config.get("no_images", False),
                        # The library keeps an image that is already there.
                        # With another calibration or aspect ratio the same
                        # frame is a different picture, so a re-extraction
                        # left the old pixels under the new poses and mask.
                        overwrite_existing=True,
                    )
            except Exception:
                _extraction_interrupted(config, "t", log_fn)
                raise
            video_flagging = flag_duplicates

        # Move poses.json written into frames_folder to target folder with suffix
        poses_in_frames = os.path.join(frames_folder_t, "poses.json")
        if os.path.exists(poses_in_frames):
            if os.path.exists(target_poses_t):
                os.remove(target_poses_t)
            os.rename(poses_in_frames, target_poses_t)

        if os.path.exists(os.path.join(frames_folder_t, "mask_T.png")):
            mask_path = os.path.join(frames_folder_t, "mask_T.png")
        elif os.path.exists(os.path.join(frames_folder_t, "mask.png")):
            mask_path = os.path.join(frames_folder_t, "mask.png")
        else:
            mask_path = None

        if mask_path is not None:
            target_mask_w = os.path.join(target_folder, "mask_T.png")
            if os.path.exists(target_mask_w):
                os.remove(target_mask_w)
            os.rename(mask_path, target_mask_w)

        # Log frame count from poses file
        if os.path.exists(target_poses_t):
            if video_flagging is not None:
                from .core import poses as poses_core
                n_duplicated = poses_core.record_flag_setting(
                    target_poses_t, video_flagging)
                if video_flagging and log_fn:
                    log_fn(f"{n_duplicated} duplicated (shutter) frames "
                           "flagged - kept in the frame list, skipped by the "
                           "image-based steps")
            self._headings_to_the_map(target_poses_t, config, log_fn)
            with open(target_poses_t, 'r') as f:
                poses_t = json.load(f)
            thermal_frames = len(poses_t.get("images", []))
            _remove_earlier_frames(config, frames_folder_t,
                                   poses_t.get("images"), log_fn)
            _frames_reextracted(config, "t", log_fn)
            _dataset_labels_onto_frames(config, log_fn)
            if log_fn:
                log_fn(f"Thermal extraction complete: {thermal_frames} frames")
                _heading_msg = heading_check_message(poses_t, "Thermal")
                if _heading_msg:
                    log_fn(_heading_msg)
                log_fn("Frames saved to: frames_t/")

    def extract_rgb_frames(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Extract frames from RGB drone videos or photos.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        :param cancel_check: Optional function that returns True if cancelled
        """
        if log_fn:
            log_fn("=" * 50)
            log_fn("Extracting RGB frames...")
            log_fn("=" * 50)
            _warn_approximated_inputs(config, log_fn)

        # Check for cancellation before starting
        if cancel_check and cancel_check():
            raise CancelledException("Cancelled before starting")

        target_folder, rel_transformer, ad_origin = self._get_extraction_prerequisites(config)
        airdata_path = config.get("airdata_path", "")

        frames_folder_w = os.path.join(target_folder, "frames_w")
        os.makedirs(frames_folder_w, exist_ok=True)
        target_poses_w = os.path.join(target_folder, "poses_w.json")

        if config.get("input_mode") == "photo":
            from bambi.webgl.photo_pose_extractor import UniqueMatchPhotoPoseExtractor

            calibration_res = config.get("rgb_photo_calibration_data")
            if calibration_res is None:
                calib_path = config.get("rgb_photo_calibration_path", "")
                if not calib_path:
                    raise ValueError(
                        "No RGB photo calibration provided. "
                        "Please select a preset or specify a calibration file path."
                    )
                with open(calib_path) as f:
                    calibration_res = json.load(f)
            if calibration_res is None:
                raise ValueError("RGB photo calibration data is None. Check the calibration file or preset.")

            # Build extension patterns once (shared by EXIF fallback + extractor)
            _ext_suffixes = (".JPG", ".jpg", ".jpeg", ".JPEG", ".tiff", ".TIFF", ".png", ".PNG")
            if config.get("rgb_photo_filter"):
                photo_extensions_w = tuple(
                    f"{p}{e}" for p in ("*_W_*", "*_W", "*_V_*", "*_V") for e in _ext_suffixes
                )
                if log_fn:
                    log_fn("RGB filter active: only images with _W_, _W, _V_ or _V in filename")
            else:
                photo_extensions_w = ("*.JPG", "*.jpg", "*.jpeg", "*.JPEG",
                                      "*.tiff", "*.TIFF", "*.png", "*.PNG")

            from .core.calibration_check import (
                enforce_calibration_resolution, first_photo_in)
            enforce_calibration_resolution(
                calibration_res,
                first_photo_in(config["rgb_photo_dir"], photo_extensions_w),
                "RGB photo calibration", log_fn=log_fn,
                allow_mismatch=config.get("allow_calibration_mismatch", False))

            # EXIF fallback: reconstruct AirData CSV when no flight log is available
            _use_ordered_w = False
            if not airdata_path or not os.path.exists(airdata_path):
                if log_fn:
                    log_fn("No AirData file – reconstructing flight log from image EXIF…")
                import glob as _glob
                from bambi.airdata.air_data_from_exif_parser import write_airdata_csv_from_exif
                _img_paths = sorted(set(
                    p for ext in photo_extensions_w
                    for p in _glob.glob(os.path.join(config["rgb_photo_dir"], ext))
                ))
                _synthetic_csv = os.path.join(target_folder, "airdata_from_exif_w.csv")
                try:
                    _n = write_airdata_csv_from_exif(_img_paths, _synthetic_csv)
                except Exception as _exc:
                    raise RuntimeError(
                        f"No AirData file and EXIF fallback failed: {_exc}"
                    ) from _exc
                airdata_path = _synthetic_csv
                _use_ordered_w = True
                if log_fn:
                    log_fn(f"Reconstructed {_n} AirData row(s) from EXIF.")

            if _use_ordered_w:
                from bambi.webgl.photo_pose_extractor import OrderedPhotoPoseExtractor
                extractor = OrderedPhotoPoseExtractor(
                    rel_transformer=rel_transformer,
                    calibration_res=calibration_res,
                    heading_source=photo_heading_source(resolve_heading_source(config)),
                )
            else:
                extractor = UniqueMatchPhotoPoseExtractor(
                    rel_transformer=rel_transformer,
                    calibration_res=calibration_res,
                    heading_source=photo_heading_source(resolve_heading_source(config)),
                )
            if log_fn:
                log_fn(f"Photo mode: processing images in {config['rgb_photo_dir']}")
                # Monkey-patch per-image progress logging onto this instance
                # only - the class method is never touched.
                _orig_undistort = extractor._undistort_and_save
                _img_counter = [0]

                def _logged_undistort(source_path, filename, output_dir):
                    _img_counter[0] += 1
                    log_fn(f"  [{_img_counter[0]}] {filename}")
                    return _orig_undistort(source_path, filename, output_dir)

                extractor._undistort_and_save = _logged_undistort

            extractor.extract(
                photo_dir=config["rgb_photo_dir"],
                airdata_csv=airdata_path,
                output_path=target_poses_w,
                output_image_dir=frames_folder_w,
                photo_timezone_offset_hours=config.get("timezone_offset_hours", 1.0),
                origin=ad_origin,
                skip=config.get("extract_skip", 0),
                limit=config.get("extract_limit"),
                extensions=photo_extensions_w,
                no_images=config.get("no_images", False),
            )
        else:
            from bambi.video.calibrated_video_frame_accessor import CalibratedVideoFrameAccessor
            from bambi.webgl.timed_pose_extractor import TimedPoseExtractor
            from bambi.domain.camera import Camera
            from dateutil import tz as _dateutil_tz

            rgb_video_paths = config["rgb_video_paths"]
            rgb_srt_paths = config["rgb_srt_paths"]

            _tz_offset_hours = config.get("timezone_offset_hours", 1.0)
            _video_tz = _dateutil_tz.tzoffset(None, int(_tz_offset_hours * 3600))

            calibration_res = config.get("rgb_calibration_data")
            if calibration_res is None:
                with open(config["rgb_calibration_path"]) as f:
                    calibration_res = json.load(f)

            from .core.calibration_check import enforce_calibration_resolution
            enforce_calibration_resolution(
                calibration_res, rgb_video_paths, "RGB calibration",
                log_fn=log_fn,
                allow_mismatch=config.get("allow_calibration_mismatch", False))

            accessor = CalibratedVideoFrameAccessor(
                calibration_res,
                preserve_aspect_ratio=config.get("preserve_aspect_ratio", False))
            padding_ms = resolve_margin_ms(
                config, TimedPoseExtractor, airdata_path, rgb_srt_paths, _video_tz,
                "RGB", log_fn=log_fn)
            extractor = make_timed_pose_extractor(
                TimedPoseExtractor, accessor, config, padding_ms=padding_ms,
                rel_transformer=rel_transformer,
                camera_name=Camera.from_string("W"),
            )

            total_frames = count_srt_frames(rgb_srt_paths)
            if log_fn:
                log_fn(f"Processing {total_frames} frames...")

            try:
                with patch_frame_extraction_progress(progress_fn, total_frames, log_fn, cancel_check=cancel_check):
                    extractor.extract(
                        frames_folder_w, airdata_path, rgb_video_paths, rgb_srt_paths,
                        origin=ad_origin, include_gps=True,
                        skip=config.get("extract_skip", 0),
                        limit=config.get("extract_limit"),
                        sampling_rate=config.get("extract_sampling_rate") or 0,
                        timezone=_video_tz,
                        no_images=config.get("no_images", False),
                        # see extract_thermal_frames: an image that is
                        # already there is otherwise kept as it is
                        overwrite_existing=True,
                    )
            except Exception:
                _extraction_interrupted(config, "w", log_fn)
                raise

        # Move poses.json written into frames_folder to target folder with suffix
        poses_in_frames = os.path.join(frames_folder_w, "poses.json")
        if os.path.exists(poses_in_frames):
            if os.path.exists(target_poses_w):
                os.remove(target_poses_w)
            os.rename(poses_in_frames, target_poses_w)

        if os.path.exists(os.path.join(frames_folder_w, "mask_W.png")):
            mask_path = os.path.join(frames_folder_w, "mask_W.png")
        elif os.path.exists(os.path.join(frames_folder_w, "mask.png")):
            mask_path = os.path.join(frames_folder_w, "mask.png")
        else:
            mask_path = None

        if mask_path is not None:
            target_mask_w = os.path.join(target_folder, "mask_W.png")
            if os.path.exists(target_mask_w):
                os.remove(target_mask_w)
            os.rename(mask_path, target_mask_w)

        # Log frame count from poses file
        if os.path.exists(target_poses_w):
            self._headings_to_the_map(target_poses_w, config, log_fn)
            with open(target_poses_w, 'r') as f:
                poses_w = json.load(f)
            rgb_frames = len(poses_w.get("images", []))
            _remove_earlier_frames(config, frames_folder_w,
                                   poses_w.get("images"), log_fn)
            _frames_reextracted(config, "w", log_fn)
            if log_fn:
                log_fn(f"RGB extraction complete: {rgb_frames} frames")
                _heading_msg = heading_check_message(poses_w, "RGB")
                if _heading_msg:
                    log_fn(_heading_msg)
                log_fn("Frames saved to: frames_w/")

    def run_flight_route(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Generate flight route layers from AirData GPS and camera frame positions.

        Creates two GeoJSON files:
        - flight_route.geojson: LineString from AirData GPS log
        - camera_positions.geojson: Point markers at each extracted frame position

        The poses file is optional: without it only the AirData route line is
        generated (camera positions are skipped with a warning). At least one of
        the two sources (poses, AirData) must be available.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        camera = config.get("flight_route_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        if log_fn:
            log_fn(f"Generating flight route from AirData + {camera_name} poses...")

        target_folder = config["target_folder"]
        target_epsg = config.get("target_epsg", 32633)
        airdata_path = config.get("airdata_path", "")

        if progress_fn:
            progress_fn(10)

        # Load poses file for camera position markers (optional - without it
        # only the AirData route line is generated)
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        images = []
        if os.path.exists(poses_file):
            with open(poses_file, 'r') as f:
                poses = json.load(f)

            images = poses.get("images", [])
            if len(images) < 1:
                raise RuntimeError("Need at least 1 frame to create a flight route")

            if log_fn:
                log_fn(f"Found {len(images)} frame positions")
        else:
            if not (airdata_path and os.path.exists(airdata_path)):
                raise FileNotFoundError(
                    f"poses_{camera_suffix}.json not found at {poses_file} and no "
                    "AirData file is available - nothing to generate. Run 'Extract "
                    "Frames' or select an AirData CSV first."
                )
            if log_fn:
                log_fn(
                    f"Warning: poses_{camera_suffix}.json not found - camera "
                    "positions will not be generated, only the AirData route line. "
                    "Run 'Extract Frames' and re-run this step to add them."
                )

        if progress_fn:
            progress_fn(20)

        # Get coordinate offset from DEM metadata
        coord_offset_x = 0.0
        coord_offset_y = 0.0

        dem_metadata_path = config.get("alfs_dem_metadata_path")
        dem_path = config.get("dem_path")

        if dem_metadata_path and os.path.exists(dem_metadata_path):
            try:
                with open(dem_metadata_path, 'r') as f:
                    dem_metadata = json.load(f)
                origin = dem_metadata.get("origin", [0, 0, 0])
                coord_offset_x = float(origin[0])
                coord_offset_y = float(origin[1])
            except Exception:
                quiet.problem(
                    f"The DEM metadata {dem_metadata_path} could not be read: the flight route is placed "
                    f"without the DEM's origin")
        elif dem_path:
            auto_metadata_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
            if os.path.exists(auto_metadata_path):
                try:
                    with open(auto_metadata_path, 'r') as f:
                        dem_metadata = json.load(f)
                    origin = dem_metadata.get("origin", [0, 0, 0])
                    coord_offset_x = float(origin[0])
                    coord_offset_y = float(origin[1])
                except Exception:
                    quiet.problem(
                        f"The DEM metadata {auto_metadata_path} could not be read: the flight route is "
                        f"placed without the DEM's origin")

        if coord_offset_x != 0 or coord_offset_y != 0:
            if abs(coord_offset_x) <= 180 and abs(coord_offset_y) <= 90:
                # DEM origin looks like WGS84 degrees - applying it as a UTM offset
                # would place camera positions in the wrong location.  Reset to zero so
                # poses are shown as-is (they are already in the target projected CRS).
                if log_fn:
                    log_fn(
                        f"Warning: DEM origin ({coord_offset_x:.5f}, {coord_offset_y:.5f}) "
                        "appears to be in WGS84 geographic coordinates, not UTM metres. "
                        "Ignoring offset to avoid misplaced camera positions. "
                        "Re-generate the DEM mesh to fix this."
                    )
                coord_offset_x = 0.0
                coord_offset_y = 0.0
            elif log_fn:
                log_fn(f"Using coordinate offset: X={coord_offset_x:.2f}, Y={coord_offset_y:.2f}")

        if progress_fn:
            progress_fn(30)

        # Build camera position point features (no connecting line)
        point_features = []
        for i, img_info in enumerate(images):
            location = img_info.get("location", [0, 0, 0])
            x = location[0] + coord_offset_x
            y = location[1] + coord_offset_y
            z = location[2]
            point_features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [x, y, z]
                },
                "properties": {
                    "frame_idx": i,
                    "imagefile": img_info.get("imagefile", ""),
                    "altitude": z,
                    "timestamp": img_info.get("timestamp", ""),
                    # frozen thermal image; the position itself is valid
                    "duplicated": bool(img_info.get("duplicated")),
                }
            })

        if progress_fn:
            progress_fn(50)

        # Build flight route line from AirData GPS log
        route_coordinates = []
        if airdata_path and os.path.exists(airdata_path):
            try:
                from bambi.airdata.air_data_parser import AirDataParser
                from pyproj import Transformer, CRS as PyprojCRS

                # Use PROJ4 strings to avoid PROJ database version conflicts
                # (QGIS bundles an older proj.db that pyproj may pick up first)
                wgs84_proj4 = "+proj=longlat +datum=WGS84 +no_defs"
                if 32601 <= target_epsg <= 32660:
                    zone = target_epsg - 32600
                    utm_proj4 = f"+proj=utm +zone={zone} +datum=WGS84 +units=m +no_defs"
                elif 32701 <= target_epsg <= 32760:
                    zone = target_epsg - 32700
                    utm_proj4 = f"+proj=utm +zone={zone} +south +datum=WGS84 +units=m +no_defs"
                else:
                    from bambi_wildlife_detection.austria_dem_downloader import get_proj4_for_crs, WGS84_PROJ4
                    wgs84_proj4 = WGS84_PROJ4
                    utm_proj4 = get_proj4_for_crs(f"EPSG:{target_epsg}")

                transformer = Transformer.from_crs(
                    PyprojCRS.from_proj4(wgs84_proj4),
                    PyprojCRS.from_proj4(utm_proj4),
                    always_xy=True
                )

                filter_gps_origin = config.get("filter_gps_origin", True)
                parser = AirDataParser()
                for frame in parser.parse_yield(airdata_path):
                    if frame.latitude is None or frame.longitude is None:
                        continue
                    if filter_gps_origin and frame.latitude == 0.0 and frame.longitude == 0.0:
                        continue
                    alt = frame.altitude_above_seaLevel if frame.altitude_above_seaLevel is not None else (
                        frame.altitude if frame.altitude is not None else 0.0
                    )
                    x, y = transformer.transform(frame.longitude, frame.latitude)
                    route_coordinates.append([x, y, float(alt)])

                if log_fn:
                    log_fn(f"Loaded {len(route_coordinates)} GPS positions from AirData")
            except Exception as e:
                if log_fn:
                    log_fn(f"Warning: Could not load AirData route: {e}")
        else:
            if log_fn:
                log_fn("No AirData file specified, skipping flight route line")

        if progress_fn:
            progress_fn(80)

        # Create output folder (camera-specific)
        route_folder = os.path.join(target_folder, f"flight_route_{camera_suffix}")
        os.makedirs(route_folder, exist_ok=True)

        crs_block = {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{target_epsg}"}
        }

        # Save flight route line (from AirData)
        if route_coordinates:
            if len(route_coordinates) == 1:
                route_geometry = {"type": "Point", "coordinates": route_coordinates[0]}
            else:
                route_geometry = {"type": "LineString", "coordinates": route_coordinates}

            flight_line_geojson = {
                "type": "FeatureCollection",
                "name": "flight_route",
                "crs": crs_block,
                "features": [
                    {
                        "type": "Feature",
                        "geometry": route_geometry,
                        "properties": {
                            "name": "Flight Route",
                            "total_gps_points": len(route_coordinates)
                        }
                    }
                ]
            }
            route_line_file = os.path.join(route_folder, "flight_route.geojson")
            with open(route_line_file, 'w', encoding='utf-8') as f:
                json.dump(flight_line_geojson, f, indent=2)
            if log_fn:
                log_fn(f"Flight route line saved to: {route_line_file}")

        # Save camera frame positions (points only, no connecting line)
        if point_features:
            camera_points_geojson = {
                "type": "FeatureCollection",
                "name": "camera_positions",
                "crs": crs_block,
                "features": point_features
            }
            camera_points_file = os.path.join(route_folder, "camera_positions.geojson")
            with open(camera_points_file, 'w', encoding='utf-8') as f:
                json.dump(camera_points_geojson, f, indent=2)

            if log_fn:
                log_fn(f"Camera positions saved to: {camera_points_file}")

        if not route_coordinates and not point_features:
            raise RuntimeError(
                "No flight route data could be generated - the AirData file "
                "contained no usable GPS positions and no poses are available."
            )

        if log_fn:
            log_fn("Flight route generation complete")

        if progress_fn:
            progress_fn(100)

    @staticmethod
    def _nearest_on_linestring(route_coords: list, cx: float, cy: float):
        """Find the nearest point on a LineString to (cx, cy).

        :param route_coords: List of [x, y, ...] coordinate lists
        :param cx: Query point X
        :param cy: Query point Y
        :return: (foot_x, foot_y, distance)
        """
        import math
        best_dist = float('inf')
        best_fx, best_fy = route_coords[0][0], route_coords[0][1]

        for j in range(len(route_coords) - 1):
            ax, ay = route_coords[j][0], route_coords[j][1]
            bx, by = route_coords[j + 1][0], route_coords[j + 1][1]
            dx, dy = bx - ax, by - ay
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-12:
                fx, fy = ax, ay
            else:
                t = max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / seg_len_sq))
                fx, fy = ax + t * dx, ay + t * dy
            dist = math.sqrt((cx - fx) ** 2 + (cy - fy) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_fx, best_fy = fx, fy

        return best_fx, best_fy, best_dist

    @staticmethod
    def _compute_frame_fov_polygon(
            image_metadata: dict,
            x_offset: float,
            y_offset: float,
            aspect_ratio: float = 4.0 / 3.0
    ) -> list:
        """Approximate ground footprint of a camera frame as a 4-corner polygon.

        Uses a flat-earth projection: the camera altitude is taken from the
        DEM-relative Z coordinate of the poses location, and the FOV rectangle
        is rotated by the camera's yaw (rotation[2]).

        :param image_metadata: One entry from poses["images"]
        :param x_offset: DEM origin X in the target CRS
        :param y_offset: DEM origin Y in the target CRS
        :param aspect_ratio: Image width / height (default 4/3)
        :return: List of 4 (x, y) world-coordinate tuples (convex quadrilateral)
        """
        import math

        location = image_metadata.get("location", [0, 0, 0])
        cam_x = location[0] + x_offset
        cam_y = location[1] + y_offset
        altitude = max(float(location[2]), 1.0)

        fovy = image_metadata.get("fovy", [50])
        if isinstance(fovy, list):
            fovy = fovy[0]
        fovy = float(fovy)

        from .core import grid_north
        yaw_deg = grid_north.map_heading(image_metadata)

        half_h = altitude * math.tan(math.radians(fovy / 2.0))
        fov_x = 2.0 * math.atan(aspect_ratio * math.tan(math.radians(fovy / 2.0)))
        half_w = altitude * math.tan(fov_x / 2.0)

        corners_local = [
            (-half_w, -half_h),
            (half_w, -half_h),
            (half_w, half_h),
            (-half_w, half_h),
        ]

        yaw_rad = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        return [
            (cam_x + cos_y * lx - sin_y * ly,
             cam_y + sin_y * lx + cos_y * ly)
            for lx, ly in corners_local
        ]

    @staticmethod
    def _point_in_polygon(px: float, py: float, poly: list) -> bool:
        """Ray-casting point-in-polygon test for a simple polygon."""
        n = len(poly)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > py) != (yj > py)) and (
                    px < (xj - xi) * (py - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

    @staticmethod
    def _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
        """Return True if segment AB properly crosses segment CD."""
        def cross(ox, oy, qx, qy, rx, ry):
            return (qx - ox) * (ry - oy) - (qy - oy) * (rx - ox)

        d1 = cross(cx, cy, dx, dy, ax, ay)
        d2 = cross(cx, cy, dx, dy, bx, by)
        d3 = cross(ax, ay, bx, by, cx, cy)
        d4 = cross(ax, ay, bx, by, dx, dy)
        return (((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)))

    @staticmethod
    def _segment_intersects_polygon(ax, ay, bx, by, poly: list) -> bool:
        """Return True if segment AB has any part inside or crossing *poly*."""
        if (BambiProcessor._point_in_polygon(ax, ay, poly) or BambiProcessor._point_in_polygon(bx, by, poly)):
            return True
        n = len(poly)
        for i in range(n):
            cx, cy = poly[i]
            dx, dy = poly[(i + 1) % n]
            if BambiProcessor._segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
                return True
        return False

    @staticmethod
    def _nearest_on_fov_linestring(route_coords: list, fov_poly: list,
                                   cx: float, cy: float,
                                   cam_x: float = None, cam_y: float = None):
        """Perpendicular foot on the flight-route segment associated with this frame.

        When the camera position (cam_x, cam_y) is provided the segment is
        chosen by finding whichever route segment lies nearest to the camera -
        i.e. the segment the drone was actually flying on.  This prevents
        snapping to a parallel transect whose FOV overlap or shorter distance
        might otherwise win.

        Without camera position, falls back to filtering by FOV polygon
        intersection (legacy behaviour).

        The foot is the true perpendicular projection (unclamped t) so the
        returned line is always at 90° to the route.

        :param route_coords: List of [x, y, ...] route coordinates
        :param fov_poly: FOV footprint as list of (x, y) tuples
        :param cx, cy: Detection centre in world CRS
        :param cam_x, cam_y: Camera (drone) position in world CRS for this frame
        :return: (foot_x, foot_y, distance)
        """
        import math

        # Primary path: use camera position to identify the correct transect
        # segment, avoiding snapping to parallel routes.
        if cam_x is not None and cam_y is not None:
            best_cam_dist = float('inf')
            best_j = 0
            for j in range(len(route_coords) - 1):
                ax, ay = route_coords[j][0], route_coords[j][1]
                bx, by = route_coords[j + 1][0], route_coords[j + 1][1]
                dx, dy = bx - ax, by - ay
                seg_len_sq = dx * dx + dy * dy
                if seg_len_sq < 1e-12:
                    fx, fy = ax, ay
                else:
                    t = max(0.0, min(1.0, ((cam_x - ax) * dx + (cam_y - ay) * dy) / seg_len_sq))
                    fx, fy = ax + t * dx, ay + t * dy
                dist = math.sqrt((cam_x - fx) ** 2 + (cam_y - fy) ** 2)
                if dist < best_cam_dist:
                    best_cam_dist = dist
                    best_j = j
            # Unclamped perpendicular projection of detection onto the transect line
            ax, ay = route_coords[best_j][0], route_coords[best_j][1]
            bx, by = route_coords[best_j + 1][0], route_coords[best_j + 1][1]
            dx, dy = bx - ax, by - ay
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-12:
                return ax, ay, math.sqrt((cx - ax) ** 2 + (cy - ay) ** 2)
            t = ((cx - ax) * dx + (cy - ay) * dy) / seg_len_sq
            fx, fy = ax + t * dx, ay + t * dy
            return fx, fy, math.sqrt((cx - fx) ** 2 + (cy - fy) ** 2)

        # Legacy fallback: filter by FOV polygon intersection
        visible = [
            j for j in range(len(route_coords) - 1)
            if BambiProcessor._segment_intersects_polygon(
                route_coords[j][0], route_coords[j][1],
                route_coords[j + 1][0], route_coords[j + 1][1],
                fov_poly)
        ]

        if not visible:
            return BambiProcessor._nearest_on_linestring(route_coords, cx, cy)

        # Best interior foot (t ∈ [0, 1]) and best unclamped foot as fallback.
        best_interior_dist = float('inf')
        best_interior_fx = best_interior_fy = None
        best_any_dist = float('inf')
        best_any_fx = route_coords[visible[0]][0]
        best_any_fy = route_coords[visible[0]][1]

        for j in visible:
            ax, ay = route_coords[j][0], route_coords[j][1]
            bx, by = route_coords[j + 1][0], route_coords[j + 1][1]
            dx, dy = bx - ax, by - ay
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-12:
                t, fx, fy = 0.0, ax, ay
            else:
                # Unclamped projection → always perpendicular to the segment
                t = ((cx - ax) * dx + (cy - ay) * dy) / seg_len_sq
                fx, fy = ax + t * dx, ay + t * dy
            dist = math.sqrt((cx - fx) ** 2 + (cy - fy) ** 2)
            if dist < best_any_dist:
                best_any_dist = dist
                best_any_fx, best_any_fy = fx, fy
            if 0.0 <= t <= 1.0 and dist < best_interior_dist:
                best_interior_dist = dist
                best_interior_fx, best_interior_fy = fx, fy

        if best_interior_fx is not None:
            return best_interior_fx, best_interior_fy, best_interior_dist
        return best_any_fx, best_any_fy, best_any_dist

    def run_perpendicular(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Calculate perpendicular distances from detections to the flight route.

        For each georeferenced detection center, finds the nearest point on the
        AirData flight route (LineString) and records the perpendicular distance.
        Results are saved to flight_route_{fr}/perpendicular_{det}.json, suffixed
        with the detection camera the distances were computed for.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        :param cancel_check: Optional function that returns True if cancelled
        """
        target_folder = config["target_folder"]
        target_epsg = config.get("target_epsg", 32633)
        fr_camera = config.get("flight_route_camera", "T")
        fr_suffix = "t" if fr_camera == "T" else "w"
        det_camera = config.get("detection_camera", "T")
        det_suffix = "t" if det_camera == "T" else "w"

        if log_fn:
            log_fn("Calculating perpendicular distances to flight route...")

        if progress_fn:
            progress_fn(5)

        # Load flight route LineString (camera-specific folder)
        route_line_file = os.path.join(target_folder, f"flight_route_{fr_suffix}", "flight_route.geojson")
        if not os.path.exists(route_line_file):
            raise FileNotFoundError(
                "flight_route.geojson not found. Please run 'Generate Flight Route' first."
            )

        with open(route_line_file, 'r') as f:
            route_geojson = json.load(f)

        # Extract LineString coordinates
        route_coords = None
        for feature in route_geojson.get("features", []):
            geom = feature.get("geometry", {})
            if geom.get("type") == "LineString":
                route_coords = geom["coordinates"]
                break

        if not route_coords or len(route_coords) < 2:
            raise RuntimeError(
                "Flight route does not contain a valid LineString. "
                "Need at least 2 GPS points in the AirData file."
            )

        if log_fn:
            log_fn(f"Flight route loaded: {len(route_coords)} GPS points")

        if progress_fn:
            progress_fn(15)

        # Load DEM coordinate offset so poses locations can be converted to world CRS
        x_offset, y_offset = 0.0, 0.0
        dem_path = config.get("dem_path", "")
        if dem_path:
            dem_meta_path = config.get("alfs_dem_metadata_path") or \
                dem_path.replace(".gltf", ".json").replace(".glb", ".json")
            if os.path.exists(dem_meta_path):
                try:
                    with open(dem_meta_path, 'r') as f:
                        dem_meta = json.load(f)
                    origin = dem_meta.get("origin", [0, 0, 0])
                    x_offset, y_offset = float(origin[0]), float(origin[1])
                except Exception:
                    quiet.problem(
                        f"The DEM metadata {dem_meta_path} could not be read: distances are computed "
                        f"without the DEM's origin")

        # The frames of the camera the detections are from: their image
        # names, and the camera position and footprint of each.
        poses_images, frame_to_image = _camera_frames(
            target_folder, det_suffix, log_fn)

        if progress_fn:
            progress_fn(20)

        # Geo-referenced detections come from the store. It applies the
        # population filter (false positives never reach the distance
        # sampling that reads these distances; the survey's species filter is
        # applied there, by class) and its class is
        # the resolved species, which georeferenced.txt never carried.
        from .core import analytics_source, store as _store

        self._require_store(target_folder, _store.GEOREFERENCED, det_suffix,
                            "Geo-Reference Detections")

        detections = []
        try:
            rows, provenance = analytics_source.load_rows(
                target_folder, det_suffix)
        except analytics_source.AnalyticsError:
            rows, provenance = [], {}
        for row in rows:
            detections.append({
                'idx': row["detection_id"],
                'frame': row["frame"],
                'x1': row["gx1"], 'y1': row["gy1"], 'z1': row["gz1"],
                'x2': row["gx2"], 'y2': row["gy2"], 'z2': row["gz2"],
                'confidence': row["confidence"] or 1.0,
                'class_id': row["species_id"],
            })

        if not detections:
            raise RuntimeError(
                "No geo-referenced detections found. Run 'Geo-Reference "
                "Detections' first.")

        if log_fn:
            summary = analytics_source.describe_filter(provenance)
            log_fn(f"Loaded {len(detections)} detection(s) from the store - "
                   f"{summary}")

        if progress_fn:
            progress_fn(40)

        # FOV polygon cache: computed once per unique frame, reused for all
        # detections in the same view.
        fov_cache: Dict[int, list] = {}
        cam_pos_cache: Dict[int, tuple] = {}

        # For each detection compute perpendicular foot and distance
        results = []
        for i, det in enumerate(detections):
            if cancel_check and cancel_check():
                raise CancelledException("Perpendicular calculation cancelled")

            cx = (det['x1'] + det['x2']) / 2.0
            cy = (det['y1'] + det['y2']) / 2.0
            cz = (det['z1'] + det['z2']) / 2.0

            frame_idx = det['frame']
            if frame_idx not in fov_cache:
                if poses_images and frame_idx < len(poses_images):
                    img_meta = poses_images[frame_idx]
                    fov_cache[frame_idx] = self._compute_frame_fov_polygon(
                        img_meta, x_offset, y_offset)
                    location = img_meta.get("location", [0, 0, 0])
                    cam_pos_cache[frame_idx] = (
                        float(location[0]) + x_offset,
                        float(location[1]) + y_offset
                    )
                else:
                    fov_cache[frame_idx] = None

            fov_poly = fov_cache[frame_idx]
            cam_pos = cam_pos_cache.get(frame_idx)
            if fov_poly and cam_pos:
                best_fx, best_fy, best_dist = self._nearest_on_fov_linestring(
                    route_coords, fov_poly, cx, cy, cam_pos[0], cam_pos[1])
            elif fov_poly:
                best_fx, best_fy, best_dist = self._nearest_on_fov_linestring(
                    route_coords, fov_poly, cx, cy)
            else:
                best_fx, best_fy, best_dist = self._nearest_on_linestring(
                    route_coords, cx, cy)

            results.append({
                'det_idx': det['idx'],
                'frame': frame_idx,
                'confidence': det['confidence'],
                'class_id': det['class_id'],
                'detection_center': [cx, cy, cz],
                'foot_point': [best_fx, best_fy],
                'distance_m': round(best_dist, 4)
            })

            if progress_fn and i % max(1, len(detections) // 10) == 0:
                progress_fn(40 + int((i / len(detections)) * 50))

        if log_fn:
            log_fn(f"FOV polygons computed for {len(fov_cache)} unique frames")

        if progress_fn:
            progress_fn(95)

        route_folder = os.path.join(target_folder, f"flight_route_{fr_suffix}")
        os.makedirs(route_folder, exist_ok=True)

        # Save flat perpendicular_{det}.json (used by "Add Perpendicular Lines
        # to QGIS"), suffixed with the detection camera.
        output = {
            'crs': f"EPSG:{target_epsg}",
            'total_detections': len(results),
            'perpendiculas': results
        }
        output_file = os.path.join(route_folder, f"perpendicular_{det_suffix}.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2)

        # Save image-keyed perpendicular_by_image_{det}.json
        # Structure: { "imagefile": { "0": { center, perpendicular, distance }, ... } }
        by_image: Dict[str, Dict] = {}
        for r in results:
            imagefile = frame_to_image.get(r['frame'], f"frame_{r['frame']:06d}")
            if imagefile not in by_image:
                by_image[imagefile] = {}
            # Local detection index within this image (sequential order of appearance)
            local_idx = str(len(by_image[imagefile]))
            cz = r['detection_center'][2]
            by_image[imagefile][local_idx] = {
                'center': r['detection_center'],
                'perpendicular': [r['foot_point'][0], r['foot_point'][1], cz],
                'distance': r['distance_m']
            }

        by_image_file = os.path.join(route_folder, f"perpendicular_by_image_{det_suffix}.json")
        with open(by_image_file, 'w', encoding='utf-8') as f:
            json.dump(by_image, f, indent=2)

        if log_fn:
            log_fn(f"Perpendicular distances saved to: {output_file}")
            log_fn(f"Per-image summary saved to: {by_image_file}")
            distances = [r['distance_m'] for r in results]
            log_fn(f"Distance stats: min={min(distances):.1f}m, "
                   f"max={max(distances):.1f}m, "
                   f"mean={sum(distances) / len(distances):.1f}m")

        if progress_fn:
            progress_fn(100)

    def run_track_matching(self, config: Dict[str, Any], progress_fn=None,
                           log_fn=None, cancel_check=None):
        """Match thermal tracks to RGB tracks - paper §3.2, step A3.

        Confirmation *is* the track definition for the census: a pair seen in
        both modalities is a real animal, a long confident single-modality
        track is an animal one sensor cannot see, and the rest is sensor noise.
        The paper's own numbers make the case - of 34 unmatched tracks only one
        was real, while admitting them wholesale would have added six phantom
        individuals.

        Both modalities must have been tracked. Writes ``matches.gpkg``, which
        belongs to neither modality and so sits beside ``project.gpkg``.
        """
        import math

        from .core import frame_matching, match_store, stages, track_matching
        from .core import track_store

        target_folder = config["target_folder"]

        if log_fn:
            log_fn("Matching thermal and RGB tracks...")
        if progress_fn:
            progress_fn(5)

        rows_t = track_store.load_pixel_tracks(target_folder, "t")
        rows_w = track_store.load_pixel_tracks(target_folder, "w")
        if not rows_t or not rows_w:
            missing = "thermal" if not rows_t else "RGB"
            raise ValueError(
                f"No {missing} tracks found. Cross-modal matching needs both "
                "modalities tracked - run detection, geo-referencing and "
                "tracking for each camera first.")

        if log_fn:
            log_fn(f"Loaded {len(set(r['track_id'] for r in rows_t))} thermal "
                   f"and {len(set(r['track_id'] for r in rows_w))} RGB track(s)")
        if progress_fn:
            progress_fn(20)

        # Frame correspondence by capture time: the two cameras run at
        # different rates, so frame indices do not line up.
        images_t = self._load_pose_images(target_folder, "t")
        images_w = self._load_pose_images(target_folder, "w")
        matcher = frame_matching.FrameMatcher(images_t, images_w)
        if not matcher.usable:
            raise ValueError(
                "The poses carry no timestamps, so thermal and RGB frames "
                "cannot be lined up in time. Re-extract the frames with SRT "
                "files present.")

        max_dt = float(config.get("match_max_time_offset", 0.10))
        frame_map = {}
        for frame in range(len(images_t)):
            if images_t[frame].get("duplicated"):
                continue    # a frozen thermal frame shows an earlier moment
            partner = matcher.matches_within(frame, max_dt)
            if partner is not None:
                frame_map[frame] = partner

        if not frame_map:
            raise ValueError(
                f"No thermal frame has an RGB frame within {max_dt:.2f} s. "
                "Check that both recordings cover the same flight, or raise "
                "the maximum frame time offset.")
        if log_fn:
            log_fn(f"Frame correspondence: {len(frame_map)} of "
                   f"{len(images_t)} thermal frame(s) have an RGB partner "
                   f"within {max_dt:.2f} s")
        if progress_fn:
            progress_fn(40)

        if cancel_check and cancel_check():
            raise CancelledException("Track matching cancelled")

        # Where to measure: on the ground when both cameras' detections have
        # been geo-referenced, which is the normal state of a project by the
        # time it reaches this step. The paper's pixel affine has to be
        # bootstrapped from the correspondences it is meant to find, and on
        # a real flight it converged 39 px off - pairing neighbours instead
        # of partners while still clearing the 28 px gate.
        requested = str(config.get("match_space", "auto"))
        world_t = self._world_centres(target_folder, "t")
        world_w = self._world_centres(target_folder, "w")
        have_world = bool(world_t) and bool(world_w)
        if requested == "world" and not have_world:
            missing = "RGB" if world_t else "thermal"
            raise ValueError(
                f"World-coordinate matching needs geo-referenced detections "
                f"for both cameras, and the {missing} ones have none. Run "
                "'Geo-reference Detections' for that camera, or match in "
                "image pixels instead.")
        space = "pixel" if requested == "pixel" else (
            "world" if have_world else "pixel")
        if log_fn and requested == "auto" and space == "pixel":
            log_fn("One camera's detections are not geo-referenced, so the "
                   "tracks are matched in image pixels through an estimated "
                   "transform; geo-reference both cameras for a more "
                   "reliable match.")

        settings = track_matching.MatchConfig(
            min_shared=int(config.get("match_min_shared", 8)),
            gate_px=float(config.get("match_gate_px", 28.0)),
            gate_m=float(config.get("match_gate_m", 1.5)),
            min_confidence=float(config.get("match_min_confidence", 0.20)),
            max_time_offset=max_dt,
            space=space,
        )
        result = track_matching.match_tracks(
            rows_t, rows_w, frame_map, config=settings,
            frame_size_t=self._frame_size(images_t),
            frame_size_w=self._frame_size(images_w),
            world_t=world_t if space == "world" else None,
            world_w=world_w if space == "world" else None,
            log_fn=log_fn)

        if progress_fn:
            progress_fn(80)

        match_store.record_matches(
            target_folder, result["matches"],
            affine=result["affine"].as_json(),
            affine_rmse=(result["affine_rmse"]
                         if math.isfinite(result["affine_rmse"]) else None),
            config_hash=stages.fingerprint(
                config,
                ("match_min_shared", "match_gate_px", "match_gate_m",
                 "match_space", "match_min_confidence",
                 "match_max_time_offset"),
                upstream=("tracking",)),
            log_fn=log_fn)

        if log_fn:
            counts = match_store.summary(
                target_folder,
                tracks_t=len(set(r["track_id"] for r in rows_t)),
                tracks_w=len(set(r["track_id"] for r in rows_w)))
            log_fn(f"Confirmed {counts['confirmed']} animal(s) from "
                   f"{counts['raw']} raw track(s); {counts['unmatched']} "
                   "track(s) were seen by one camera only")

        _record_stage(config, "track_matching", stages.CROSS_MODAL,
                      row_count=len(result["matches"]), log_fn=log_fn)

        if progress_fn:
            progress_fn(100)

    def run_embeddings(self, config: Dict[str, Any], progress_fn=None,
                       log_fn=None, cancel_check=None):
        """Embed every tracked detection with DINOv3 - step C1.

        The vectors are the expensive part of classification and every head
        reads the same ones, so they are computed once, written beside the
        frames as ``embeddings_{m}/{projection}/<frame>.npz``, and reused. A
        re-run embeds only what is missing, which is what makes an interrupted
        run resumable rather than repeatable.

        ``Matched`` embeds both cameras in one go, since that is what a matched
        head needs and running the same expensive step twice by hand is only a
        way to forget the second one.
        """
        from .core import classification

        choice = config.get("embeddings_camera", "thermal")
        if choice not in classification.INPUT_TARGETS:
            # Loud rather than falling back to both cameras, which would
            # silently double the most expensive step in the pipeline.
            raise ValueError(f"Unknown embeddings input: {choice!r}")
        targets = classification.INPUT_TARGETS[choice]
        for index, suffix in enumerate(targets):
            # Only between passes: the pass itself checks per frame, and an
            # extra call here would consume a cancel budget it owns.
            if index and cancel_check and cancel_check():
                raise CancelledException("Embedding cancelled")
            self._embed_modality(
                config, suffix,
                progress_fn=_slice_progress(progress_fn, index, len(targets)),
                log_fn=log_fn, cancel_check=cancel_check)
        if progress_fn:
            progress_fn(100)

    def _embed_modality(self, config: Dict[str, Any], suffix: str,
                        progress_fn=None, log_fn=None, cancel_check=None):
        """Embed one camera's tracked crops."""
        from .core import classification, track_store

        camera_name = _modality_label(suffix)
        target_folder = config["target_folder"]
        projection = config.get("classification_projection", "non_geo")

        rows = track_store.load_pixel_tracks(target_folder, suffix)
        if not rows:
            raise ValueError(
                f"No {camera_name} tracks found. Run tracking for this camera "
                "before computing embeddings.")

        images = self._load_pose_images(target_folder, suffix)
        image_of_frame = {i: (img.get("imagefile") or "")
                          for i, img in enumerate(images)}
        frames_folder = os.path.join(target_folder, f"frames_{suffix}")

        # Orthorectified crops come from the exported GeoTIFFs, and the boxes
        # reach them through the world coordinates geo-referencing already
        # produced - so one geo-referencing result serves both projections.
        geo_boxes: Dict[int, tuple] = {}
        from .core import raster_sources
        rasters = self._raster_source(config, target_folder, suffix,
                                      projection)
        if rasters is not None:
            if not rasters.frames():
                raise ValueError(raster_sources.missing_message(
                    rasters.kind, camera_name, "The classification "
                    "projection"))
            geo_boxes = {
                row["detection_id"]: (row["gx1"], row["gy1"],
                                      row["gx2"], row["gy2"])
                for row in track_store.load_georeferenced(target_folder, suffix)
            }
            if not geo_boxes:
                raise ValueError(
                    f"No {camera_name} detections have world coordinates. "
                    "Run Geo-Reference Detections before using an "
                    "orthorectified or ALFS projection.")
            rows = [row for row in rows if row["detection_id"] in geo_boxes]
            if not rows:
                raise ValueError(
                    "None of the tracked detections could be geo-referenced, "
                    "so there is nothing to crop from the rasters.")

        crop_config = classification.CropConfig(
            padding=float(config.get("classification_crop_padding", 0.25)),
            size=int(config.get("classification_crop_size", 224)),
            letterbox=bool(config.get("classification_letterbox", True)))

        # A custom embedder (core.custom_models) stands in for DINOv3;
        # cropping, storage and resuming stay the same.
        from .core import custom_models
        custom_spec = (config.get("custom_implementations") or {}).get(
            "embedder")
        custom_embedder = custom_models.is_custom(custom_spec)
        if custom_embedder:
            backbone = custom_models.Embedder(
                custom_models.open_implementation(
                    custom_spec, custom_models.EMBEDDER,
                    self._custom_context(config, custom_models.EMBEDDER,
                                         suffix, log_fn)),
                crop_size=crop_config.size)
        else:
            backbone = classification.Backbone(
                model_id=config.get("classification_backbone", ""),
                models_dir=self._get_default_model_dir(),
                token=config.get("hf_token", ""),
                device=config.get("classification_device", "auto"),
                fp16=bool(config.get("classification_fp16", True)),
                log_fn=log_fn)
        try:
            self._embed_with(
                backbone, config, suffix, rows, images, image_of_frame,
                frames_folder, rasters, geo_boxes, crop_config, projection,
                progress_fn, log_fn, cancel_check)
        finally:
            if custom_embedder:
                backbone.close()

    def _embed_with(self, backbone, config, suffix, rows, images,
                    image_of_frame, frames_folder, rasters, geo_boxes,
                    crop_config, projection, progress_fn=None, log_fn=None,
                    cancel_check=None):
        """Embed *rows* with *backbone* - DINOv3
        (``classification.Backbone``) or a custom embedder
        (``custom_models.Embedder``)."""
        from .core import (classification, classification_store,
                           embedding_files, geo_crops)

        camera_name = _modality_label(suffix)
        target_folder = config["target_folder"]

        if log_fn:
            log_fn(f"Embedding {camera_name} crops with "
                   f"{backbone.model_id} ({projection})")
        if progress_fn:
            progress_fn(2)

        # Loading the backbone before deciding what to do means a bad token or
        # a missing package fails in seconds rather than after a long scan.
        backbone.load()

        # Thermal anchoring only means something in camera space. An orthophoto
        # is already in metric ground units, so both modalities' boxes describe
        # the same footprint and there is nothing to borrow.
        anchor_sizes = ({} if geo_boxes else self._thermal_anchor_sizes(
            config, target_folder, suffix, log_fn))

        settings = dict(
            backbone=backbone.model_id, dim=backbone.dim,
            crop_size=crop_config.size, padding=crop_config.padding,
            projection=projection,
            thermal_anchored=bool(anchor_sizes))
        existing = classification_store.reuse_embedding_run(
            target_folder, suffix, **settings)
        if existing is None:
            run_id = classification_store.start_embedding_run(
                target_folder, suffix,
                folder=embedding_files.relative_run_folder(suffix, projection),
                plugin_version=_plugin_version(), log_fn=log_fn, **settings)
        else:
            run_id = int(existing["run_id"])
            classification_store.activate_embedding_run(
                target_folder, suffix, run_id)
            if log_fn:
                log_fn(f"Resuming embedding run {run_id}")

        # The store records membership; the files are the truth. A vector
        # deleted by hand has to be noticed rather than believed.
        wanted = [{"detection_id": row["detection_id"], "frame": row["frame"],
                   "imagefile": image_of_frame.get(row["frame"], "")}
                  for row in rows]
        recorded = classification_store.embedded_ids(
            target_folder, suffix, run_id)
        if recorded:
            usable, unusable = embedding_files.usable_ids(
                target_folder, suffix, projection,
                [w for w in wanted if w["detection_id"] in recorded])
            vanished = sorted(recorded - set(usable) - set(unusable))
            if vanished:
                classification_store.forget_embedded(
                    target_folder, suffix, run_id, vanished)
                if log_fn:
                    log_fn(f"{len(vanished)} recorded vector(s) are missing "
                           "from disk and will be recomputed")
            if unusable:
                # NaN vectors from a half-precision overflow: the files are
                # there, so only their contents give them away.
                classification_store.forget_embedded(
                    target_folder, suffix, run_id, unusable)
                if log_fn:
                    log_fn(f"{len(unusable)} recorded vector(s) contain NaN "
                           "or infinite values (a reduced-precision overflow "
                           "in the backbone) and will be recomputed")

        boxes = {row["detection_id"]: row for row in rows}
        ids_of_frame: Dict[int, set] = {}
        for row in rows:
            ids_of_frame.setdefault(row["frame"], set()).add(
                int(row["detection_id"]))
        pending = classification_store.pending_ids(
            target_folder, suffix, run_id,
            [row["detection_id"] for row in rows])
        if not pending:
            if log_fn:
                log_fn(f"All {len(rows)} detection(s) are already embedded")
            if progress_fn:
                progress_fn(100)
            _record_stage(config, "embeddings", suffix,
                          row_count=len(rows), log_fn=log_fn)
            return

        by_frame = classification.group_by_frame(
            [boxes[detection_id] for detection_id in pending])
        if log_fn:
            log_fn(f"{len(pending)} of {len(rows)} detection(s) still need "
                   f"embedding, across {len(by_frame)} frame(s)")

        batch_size = int(getattr(backbone, "batch_size", 0) or config.get(
            "classification_batch_size", 16))
        with_items = hasattr(backbone, "implementation")
        done = 0
        skipped_frames = 0
        frozen_frames = 0
        warned_resolution = False
        for index, frame in enumerate(sorted(by_frame)):
            if cancel_check and cancel_check():
                raise CancelledException("Embedding cancelled")

            if 0 <= frame < len(images) and images[frame].get("duplicated"):
                # A frozen thermal frame shows the previous image: a crop
                # from it (e.g. of an interpolated box) is not this animal
                # at this moment, so it gets no vector and no vote.
                frozen_frames += 1
                continue

            imagefile = image_of_frame.get(frame, "")
            image = None
            if rasters is None:
                image = self._read_frame_image(frames_folder, imagefile, frame)
                if image is not None:
                    image = classification.to_rgb(image)

            entries = by_frame[frame]
            crops, ids = [], []
            for row in entries:
                if rasters is not None:
                    # The raster showing this box at this frame - the
                    # frame's GeoTIFF, or the (nearest) ALFS integral and
                    # of its tiles the one the box lies in - and the world
                    # box mapped into that raster's own pixel space.
                    # Thermal anchoring does not apply: a raster is already
                    # in metric ground units, so both modalities' boxes
                    # describe the same footprint.
                    world_box = geo_boxes[row["detection_id"]]
                    raster, transform = rasters.read_for(frame, world_box)
                    if raster is None:
                        continue
                    if not warned_resolution:
                        warning = geo_crops.resolution_warning(
                            projection, raster.shape[1])
                        if warning and log_fn:
                            log_fn(warning)
                        warned_resolution = True
                    source = classification.to_rgb(raster)
                    box = geo_crops.geo_box_to_pixel(transform, world_box)
                    override = None
                else:
                    if image is None:
                        break
                    source = image
                    box = (row["x1"], row["y1"], row["x2"], row["y2"])
                    override = anchor_sizes.get(row["detection_id"])
                window = classification.crop_window(
                    box, crop_config, size_override=override)
                crops.append(classification.extract_crop(
                    source, window, crop_config.size))
                ids.append(int(row["detection_id"]))

            if not crops:
                if log_fn:
                    log_fn(f"Warning: frame {frame} could not be read, "
                           "skipping its detections")
                skipped_frames += 1
                continue

            vectors = {}
            for start in range(0, len(crops), batch_size):
                chunk = crops[start:start + batch_size]
                if with_items:
                    # a custom embedder is told what each crop is
                    embedded = backbone.embed(chunk, [
                        {"detection_id": detection_id,
                         "track_id": boxes[detection_id].get("track_id"),
                         "frame": frame,
                         "box": tuple(boxes[detection_id].get(key)
                                      for key in ("x1", "y1", "x2", "y2"))}
                        for detection_id in ids[start:start + batch_size]])
                else:
                    embedded = backbone.embed(chunk)
                for offset, vector in enumerate(embedded):
                    vectors[ids[start + offset]] = vector

            # Beside the vectors the frame already has: only what was
            # pending is computed, and writing those alone dropped the rest.
            embedding_files.write_frame(
                embedding_files.frame_path(
                    target_folder, suffix, projection, frame, imagefile),
                vectors, keep=ids_of_frame.get(frame, ()))
            # Recorded per frame, so an interrupted run resumes from exactly
            # what it finished rather than starting again.
            classification_store.record_embedded(
                target_folder, suffix, run_id, vectors)
            done += len(vectors)

            if progress_fn and by_frame:
                progress_fn(5 + int(90 * (index + 1) / len(by_frame)))

        if log_fn:
            note = (f", {skipped_frames} frame(s) skipped for want of an image"
                    if skipped_frames else "")
            if frozen_frames:
                note += (f", {frozen_frames} duplicated (frozen thermal) "
                         "frame(s) left out")
            log_fn(f"Embedded {done} crop(s) into "
                   f"{embedding_files.relative_run_folder(suffix, projection)}"
                   f"{note}")

        _record_stage(config, "embeddings", suffix,
                      row_count=len(rows), log_fn=log_fn)
        if progress_fn:
            progress_fn(100)

    def run_classification(self, config: Dict[str, Any], progress_fn=None,
                           log_fn=None, cancel_check=None):
        """Occlusion, then species, then sex.

        The order is load-bearing (paper §3.3): occlusion decides which frames
        carry usable evidence, species fixes what the animal is, and sex reuses
        *exactly* the species frames. Occlusion itself stays per frame; the
        other two are aggregated per track by a quorum vote, which is what
        makes a noisy per-frame call safe - an antler resolves only from some
        angles, so many frames of a true male look female.

        Each stage's Input decides which animals it is about: a single-camera
        view labels that camera's tracks, ``matched`` labels both sides of a
        pair because they are one animal. So the work is grouped by modality
        and each group is one pass over that modality's tracks - a ``matched``
        stage runs in both passes, fusing the same two vectors either way
        (concatenation is always ``[RGB, thermal]``), which is what makes the
        two passes agree rather than merely coincide.
        """
        from .core import classification, hf_access

        models = config.get("classification_models") or {}

        # Each classifier is its own step, so a run is usually one task. An
        # empty restriction means "everything enabled", which is what a
        # scripted run of the whole block gets.
        only = tuple(config.get("classification_only") or ())

        def _enabled(task):
            wanted = not only or task in only
            chosen = (models.get(task) or {}).get("model", "off") != "off"
            return wanted and chosen

        tasks = [task for task in hf_access.TASKS if _enabled(task)]
        if not tasks:
            if only:
                names = ", ".join(only)
                raise ValueError(
                    f"The {names} classifier is switched off. Choose a model "
                    "for it in the Classification tab, or run a different "
                    "step.")
            raise ValueError(
                "No classifier is enabled. Choose a model for at least one of "
                "them in the Classification tab.")

        passes = []
        for suffix in ("t", "w"):
            wanted = [task for task in tasks
                      if suffix in classification.targets_of(models[task])]
            if wanted:
                passes.append((suffix, wanted))

        done = 0
        for suffix, wanted in passes:
            # Only between passes - each pass checks as it goes.
            if done and cancel_check and cancel_check():
                raise CancelledException("Classification cancelled")
            self._classify_modality(
                config, suffix, wanted,
                progress_fn=_slice_progress(progress_fn, done, len(passes)),
                log_fn=log_fn, cancel_check=cancel_check)
            done += 1
        if progress_fn:
            progress_fn(100)

    def _classify_modality(self, config: Dict[str, Any], suffix: str,
                           tasks: Sequence[str], progress_fn=None,
                           log_fn=None, cancel_check=None):
        """One pass over *suffix*'s tracks, running the *tasks* that land on it."""
        from .core import (classification, classification_store,
                           embedding_files, hf_access, match_store,
                           track_store)

        other = "w" if suffix == "t" else "t"
        camera_name = _modality_label(suffix)
        target_folder = config["target_folder"]
        models = config.get("classification_models") or {}

        # Embeddings are only needed by classifiers that read them. A custom
        # implementation may read the cut-out boxes instead, so their
        # absence is reported by the first head that asks for them
        # (_open_head) rather than up front.
        run = classification_store.active_embedding_run(target_folder, suffix)
        projection = run["projection"] if run is not None else None
        if run is not None:
            # The classifiers read the vectors that are there: their width
            # and who made them (_open_head).
            config = dict(config,
                          classification_backbone_dim=int(run["dim"]),
                          classification_embedded_by=run["backbone"])
        rows = track_store.load_pixel_tracks(target_folder, suffix)
        if not rows:
            raise ValueError(f"No {camera_name} tracks found.")

        if log_fn:
            enabled = ", ".join(tasks)
            log_fn(f"Classifying {camera_name} tracks "
                   f"({projection or 'no embeddings'}): {enabled}")
        if progress_fn:
            progress_fn(5)

        # -- features -------------------------------------------------------
        images = self._load_pose_images(target_folder, suffix)
        image_of_frame = {i: (img.get("imagefile") or "")
                          for i, img in enumerate(images)}
        wanted = [{"detection_id": row["detection_id"], "frame": row["frame"],
                   "imagefile": image_of_frame.get(row["frame"], "")}
                  for row in rows]
        # Read frame by frame as the heads ask for them: a flight's
        # vectors are hundreds of megabytes, and no head needs them at once.
        vectors_primary = embedding_files.LazyVectors(
            target_folder, suffix, projection, wanted) if run is not None \
            else {}
        if run is not None and not vectors_primary:
            raise ValueError(
                "The embedding vectors are missing from disk. Re-run 'Compute "
                "DINOv3 Embeddings'.")

        # Only a 'matched' head needs the other side; a single-camera stage
        # lands on the camera it reads, so this pass already holds its vectors.
        primary_name = _modality_name(suffix)
        needs_partner = any(
            (models.get(task) or {}).get("modality", "matched") != primary_name
            for task in tasks)
        vectors_other: Dict[int, Any] = {}
        partner_of_primary: Dict[int, int] = {}
        other_rows: List[dict] = []
        other_images: List[dict] = []
        if needs_partner:
            partner_of_primary = match_store.partner_detections(
                target_folder, suffix)
            other_run = classification_store.active_embedding_run(
                target_folder, other)
            if partner_of_primary:
                other_rows = track_store.load_pixel_tracks(target_folder, other)
                other_images = self._load_pose_images(target_folder, other)
            if partner_of_primary and other_run is not None:
                other_names = {i: (img.get("imagefile") or "")
                               for i, img in enumerate(other_images)}
                vectors_other = embedding_files.LazyVectors(
                    target_folder, other, other_run["projection"],
                    [{"detection_id": r["detection_id"], "frame": r["frame"],
                      "imagefile": other_names.get(r["frame"], "")}
                     for r in other_rows])
            if not vectors_other and log_fn:
                log_fn("No cross-modal features are available: either the "
                       "tracks have not been matched or the other camera has "
                       "not been embedded. Heads configured 'matched' will "
                       "fall back or skip, as configured.")

        resolver = classification.FeatureResolver(
            primary=suffix,
            vectors_t=vectors_primary if suffix == "t" else vectors_other,
            vectors_w=vectors_primary if suffix == "w" else vectors_other,
            partner_of_primary=partner_of_primary)
        resolver.meta = {
            row["detection_id"]: {"track_id": int(row["track_id"]),
                                  "frame": int(row["frame"]),
                                  "box": (row["x1"], row["y1"],
                                          row["x2"], row["y2"])}
            for row in rows}
        # Only read when a custom classifier asks for its items.
        resolver.pose_of = self._pose_lookup(config, target_folder, images)
        resolver.world_boxes = lambda: {
            geo["detection_id"]: (geo["gx1"], geo["gy1"], geo["gz1"],
                                  geo["gx2"], geo["gy2"], geo["gz2"])
            for geo in track_store.load_georeferenced(target_folder, suffix)}
        resolver.crops = self._crop_resolver(
            config, target_folder, suffix, rows, images, other_rows,
            other_images, partner_of_primary)

        by_track: Dict[int, List[dict]] = {}
        for row in rows:
            by_track.setdefault(int(row["track_id"]), []).append(row)

        unmatched = config.get("classification_unmatched", "skip")
        quorum = float(config.get("classification_quorum", 0.5))
        min_frames = int(config.get("classification_min_frames", 1))
        use_all_frames = config.get(
            "classification_frame_selection", "visible") == "all"

        # -- occlusion ------------------------------------------------------
        # Each classifier is a separate step, so what an earlier one produced
        # is read back from the store rather than assumed to be in hand. That
        # is what lets species be classified today and sex tomorrow.
        occlusion_labels: Dict[int, str] = {
            row["detection_id"]: row["label"] for row in
            classification_store.frame_predictions(
                target_folder, suffix, "occlusion")}
        if "occlusion" in tasks:
            if cancel_check and cancel_check():
                raise CancelledException("Classification cancelled")
            occlusion_labels = self._run_head(
                config, target_folder, suffix, "occlusion", models["occlusion"],
                [row["detection_id"] for row in rows], resolver, unmatched,
                projection, log_fn,
                progress=(None if progress_fn is None else
                          lambda f: progress_fn(5 + int(30 * f))),
                cancel_check=cancel_check)
        elif occlusion_labels and log_fn:
            log_fn(f"Using the occlusion classifier's {len(occlusion_labels)} "
                   "stored frame call(s) to choose what may vote")
        if progress_fn:
            progress_fn(35)

        # -- which frames may vote -----------------------------------------
        annotated = self._stored_occlusion(target_folder, suffix)
        clear_head = tuple(
            (models.get("occlusion") or {}).get("clear_labels") or ("clear",))
        clear_annotations = tuple(
            (models.get("occlusion") or {}).get("clear_values") or (0,))

        # Decided frame by frame, and recorded track by track: one track may
        # have calls of the occlusion classifier, the next hand annotations,
        # a third nothing at all.
        voting_frames: Dict[int, List[int]] = {}
        frame_source: Dict[int, str] = {}
        for track_id, members in by_track.items():
            chosen, frame_source[track_id] = classification.visible_detections(
                [row["detection_id"] for row in members],
                head_labels=occlusion_labels, annotated=annotated,
                clear_head_labels=clear_head,
                clear_annotations=clear_annotations,
                use_all=use_all_frames)
            voting_frames[track_id] = chosen

        if log_fn:
            total = sum(len(v) for v in voting_frames.values())
            log_fn(f"{total} of {len(rows)} frame(s) will vote "
                   f"({_describe_frame_sources(frame_source)})")
            unlabelled = 0 if use_all_frames else \
                classification.unlabelled_voters(
                    voting_frames, occlusion_labels, annotated)
            if unlabelled and (occlusion_labels or annotated):
                log_fn(f"{unlabelled} of them have no occlusion label - "
                       "neither from the occlusion classifier nor by hand - "
                       "and vote unfiltered")

        # -- species, then the demographic heads over the same frames -------
        # Sex and life stage both reuse exactly the species frames, and both
        # pick their model from the species that vote assigned.
        # Sex and life stage choose their model by species, so a run that does
        # not include species reads the call it made earlier.
        species_names = self._species_names_of_labels(config, target_folder)
        species_of_track: Dict[int, str] = {
            row["track_id"]: species_names(row["label"]) for row in
            classification_store.track_predictions(
                target_folder, suffix, "species")}
        # A track this modality's classifier never called may still be
        # identified - by hand in the labelling tool, or by a species label
        # synced across from the other camera. Either outranks "unknown", so
        # the per-species model choice reads them too.
        for track_id, name in self._named_track_species(
                target_folder, suffix).items():
            species_of_track.setdefault(track_id, name)
        voted = [task for task in ("species", "sex", "life_stage")
                 if task in tasks]
        if voted and "species" not in voted and not species_of_track:
            needs_species = [task for task in voted
                             if task in hf_access.PER_SPECIES_TASKS]
            if needs_species and log_fn:
                names = " and ".join(needs_species)
                log_fn(f"No species is known for the {camera_name} animals, so "
                       f"{names} has no way to choose a model per species. Run "
                       "the species classifier on this camera, or sync the "
                       "labels across from the other one.")
        for index, task in enumerate(voted):
            if cancel_check and cancel_check():
                raise CancelledException("Classification cancelled")
            species_of_track = self._run_voted_task(
                config, target_folder, suffix, task, models[task],
                by_track, voting_frames, resolver, unmatched, projection,
                quorum, min_frames, frame_source, species_of_track, log_fn,
                progress=(None if progress_fn is None else
                          lambda f, i=index: progress_fn(
                              40 + int(55 * (i + f) / len(voted)))),
                cancel_check=cancel_check)
            if progress_fn:
                progress_fn(40 + int(55 * (index + 1) / len(voted)))

        self._apply_classification_results(
            config, suffix, tasks, log_fn=log_fn)

        _record_stage(config, "classification", suffix,
                      row_count=len(by_track), log_fn=log_fn)
        if progress_fn:
            progress_fn(100)

    @staticmethod
    def _species_names_of_labels(config: Dict[str, Any], target_folder: str):
        """A function turning a species head's label into the project's name.

        The head says ``red_deer``; the per-species model choice and the
        size-based selection are keyed on the project's ``red deer``. The
        translation goes through the same mapping the results are applied
        with, so what picks the sex model is exactly what lands on the track.
        A label the mapping cannot place is returned as it is - it then simply
        matches no per-species entry, which is the honest outcome.
        """
        from .core import apply_results, label_store

        spec = (config.get("classification_models") or {}).get(
            "species") or {}
        names = apply_results.label_names(
            spec, label_store.vocabulary(target_folder), "species")

        def name_of(label: str) -> str:
            return apply_results.resolve(names, label) or label
        return name_of

    @staticmethod
    def _named_track_species(target_folder: str,
                             modality: str) -> Dict[int, str]:
        """``{track_id: species name}`` from the canonical track field.

        The heads speak class labels while the store speaks species ids, so
        this walks back through the project vocabulary. A species nobody in
        this project has named is left out rather than guessed at.
        """
        from .core import label_store, track_store

        vocabulary = label_store.vocabulary(target_folder)
        if not vocabulary:
            return {}
        names = {int(row["species_id"]): row["name"]
                 for row in vocabulary.get("species", [])}
        return {track_id: names[species_id]
                for track_id, species_id
                in track_store.track_species(target_folder, modality).items()
                if species_id in names}

    def _apply_classification_results(self, config: Dict[str, Any],
                                      modality: str, tasks: Sequence[str],
                                      log_fn=None) -> None:
        """Project stored results onto the fields everything else reads.

        Always runs: ``classification.gpkg`` keeps the full provenance, and
        these are the fields the exporters, the layers, the analytics and the
        labelling tool actually read. Idempotent, so a re-run costs nothing.
        """
        from .core import apply_results

        counts = apply_results.apply_all(
            config["target_folder"], modality,
            config.get("classification_models") or {},
            tasks=list(tasks),
            overwrite_detections=bool(
                config.get("classification_overwrite_species", False)),
            log_fn=log_fn)
        if log_fn and not any(counts.values()):
            log_fn("Nothing to apply: the stored results already match the "
                   "tracks and detections.")

    def run_life_stage(self, config: Dict[str, Any], progress_fn=None,
                       log_fn=None, cancel_check=None):
        """Flag juveniles by body size, on each camera the stage targets.

        Box areas are not comparable across cameras - a thermal sensor and an
        RGB sensor frame the same animal differently - so a stage set to
        ``matched`` measures two independent cohorts rather than pooling them.
        """
        from .core import classification

        spec = (config.get("classification_models") or {}).get(
            "life_stage") or {}
        targets = classification.targets_of(spec)
        for index, suffix in enumerate(targets):
            # Only between passes - each pass checks as it goes.
            if index and cancel_check and cancel_check():
                raise CancelledException("Life stage cancelled")
            self._life_stage_modality(
                config, suffix,
                progress_fn=_slice_progress(progress_fn, index, len(targets)),
                log_fn=log_fn, cancel_check=cancel_check)
        self._share_life_stage_across_cameras(config, log_fn=log_fn)
        if progress_fn:
            progress_fn(100)

    def _share_life_stage_across_cameras(self, config: Dict[str, Any],
                                         log_fn=None) -> None:
        """Carry a juvenile call onto the matched track of the other camera.

        Track matching says the two tracks are one animal, and a size outlier
        on one sensor is evidence about the animal, not about the sensor. The
        thermal cohort is usually the one that cannot confirm it: it holds
        every warm blob the detector tracked - species-less, often one frame
        long - which pads out the lower end of the distribution until a calf
        at half the median is nothing special, while among the RGB deer the
        same animal is a clear outlier.

        Only size verdicts move. An animal a life-stage classifier called
        keeps that answer, and *adult* is never carried, because an adult
        call is the absence of an outlier rather than a finding. A track that
        was not measured on its own camera is left alone too, so the
        per-species choice of what to measure still holds.
        """
        from .core import classification_store, life_stage, match_store

        target_folder = config["target_folder"]
        if not match_store.has_store(target_folder):
            return
        partners = {suffix: match_store.partner_tracks(target_folder, suffix)
                    for suffix in ("t", "w")}
        if not any(partners.values()):
            return

        # One snapshot before anything is rewritten, so a call carried onto
        # one camera is not read back as fresh evidence for the other.
        calls = {suffix: classification_store.track_predictions(
            target_folder, suffix, classification_store.LIFE_STAGE)
            for suffix in ("t", "w")}

        for suffix, other in (("t", "w"), ("w", "t")):
            juveniles_there = {
                int(row["track_id"]) for row in calls[other]
                if row["label"] == life_stage.JUVENILE}
            if not juveniles_there or not calls[suffix]:
                continue
            carried = 0
            for row in calls[suffix]:
                if row.get("model") != classification_store.SIZE_MODEL:
                    continue
                if row["label"] == life_stage.JUVENILE:
                    continue
                partner = partners[suffix].get(int(row["track_id"]))
                if partner not in juveniles_there:
                    continue
                evidence = dict(row.get("evidence") or {})
                evidence.update({
                    "own_label": row["label"],
                    "own_source": evidence.get("source"),
                    "partner_track": int(partner),
                    "partner_camera": _modality_label(other),
                    "source": (f"matched {_modality_label(other)} track "
                               f"{int(partner)}"),
                })
                row["label"] = life_stage.JUVENILE
                row["evidence"] = evidence
                carried += 1
                if log_fn:
                    log_fn(f"Life stage: {_modality_label(suffix)} track "
                           f"{int(row['track_id'])} takes the juvenile call "
                           f"of its matched {_modality_label(other)} track "
                           f"{int(partner)} - its own {evidence['own_source']} "
                           "size did not stand out from the "
                           f"{_modality_label(suffix)} cohort")
            if not carried:
                continue
            classification_store.record_track_predictions(
                target_folder, suffix, classification_store.LIFE_STAGE,
                calls[suffix], log_fn=log_fn)
            self._apply_classification_results(
                config, suffix, [classification_store.LIFE_STAGE],
                log_fn=log_fn)

    def _life_stage_modality(self, config: Dict[str, Any], suffix: str,
                             progress_fn=None, log_fn=None, cancel_check=None):
        """Size-based life stage over one modality's tracks.

        Appearance cannot separate a juvenile from an adult female at survey
        resolution, which is why the sex classifier's second class is
        ``female_juvenile``. Size can, within one flight: a juvenile sits far
        below its cohort with a clear gap to the next animal.

        This is the **fallback**, not the only route. Where a life-stage
        classifier is configured for a species, the classifier step has already
        called those animals and they are left alone; size fills in the rest.
        Needs no models and no embeddings - only tracks, and geo-referencing if
        the metric areas are to be used.
        """
        from .core import classification_store, life_stage, track_store

        camera_name = _modality_label(suffix)
        target_folder = config["target_folder"]

        # Which species are measured rather than classified is chosen in the
        # per-species dialog, so the two routes are one decision rather than a
        # model choice plus a switch somewhere else.
        # A selection that was never saved takes the dialog's defaults, so
        # what the dialog shows is what runs.
        from .core import hf_access
        spec = (config.get("classification_models") or {}).get("life_stage") or {}
        per_species = hf_access.per_species_sources(
            spec, "life_stage", hf_access.project_species(target_folder))
        measured = {name for name, entry in per_species.items()
                    if (entry or {}).get("model") == "size"}
        if not measured:
            if log_fn:
                log_fn("No species is set to the size-based estimate, so "
                       "there is nothing to measure. Choose it per species "
                       "under the life-stage classifier's Species… button.")
            if progress_fn:
                progress_fn(100)
            return

        rows = track_store.load_pixel_tracks(target_folder, suffix)
        if not rows:
            raise ValueError(
                f"No {camera_name} tracks found. Run tracking for this camera "
                "first.")

        # Animals a life-stage classifier already called keep that answer.
        existing = classification_store.track_predictions(
            target_folder, suffix, classification_store.LIFE_STAGE)
        from_model = [row for row in existing
                      if row.get("model") != classification_store.SIZE_MODEL]
        called_by_model = {int(row["track_id"]) for row in from_model}
        if called_by_model and log_fn:
            log_fn(f"{len(called_by_model)} animal(s) were called by a "
                   "life-stage classifier and are left as they are")

        # What each animal is: the species classifier's call, the track's
        # own species, and failing both what the detector called most of its
        # boxes (track_store.animal_species) - it decides both whether the
        # animal is measured (only the species set to Size-based are) and
        # which animals it is compared with.
        from .core import label_store, store as _store
        species_names = self._species_names_of_labels(config, target_folder)
        species_of_track = {
            int(row["track_id"]): species_names(row["label"]) for row in
            classification_store.track_predictions(
                target_folder, suffix, "species")}
        for track_id, name in self._named_track_species(
                target_folder, suffix).items():
            species_of_track.setdefault(track_id, name)
        vocabulary = label_store.vocabulary(target_folder) or {}
        named = {int(row["species_id"]): row["name"]
                 for row in vocabulary.get("species", [])
                 if int(row["species_id"]) > 0}
        animal_species = track_store.animal_species(target_folder, suffix)
        for track_id, species_id in animal_species.items():
            if species_id in named:
                species_of_track.setdefault(track_id, named[species_id])
        # "animal", "unknown" and "not-an-animal" are no species: a track
        # that carries one is among the unidentified - and must not count
        # as "a species is known for this flight", after which only the
        # identified animals would be measured.
        species_of_track = {
            track_id: name for track_id, name in species_of_track.items()
            if name in named.values()}
        # A track that is no animal has no size worth comparing.
        no_animal = {track_id for track_id, species_id
                     in animal_species.items()
                     if species_id == _store.NOT_AN_ANIMAL_SPECIES_ID}
        if species_of_track:
            to_measure = {track_id for track_id, name
                          in species_of_track.items() if name in measured}
        else:
            # Nothing has been classified by species yet, so the selection
            # cannot be applied per animal - measure them all rather than
            # silently doing nothing.
            to_measure = None
            if log_fn:
                log_fn(f"No species is known for the {camera_name} animals, so "
                       "every one is measured. Run Species Classification on "
                       "this camera first to apply the per-species choice.")

        if progress_fn:
            progress_fn(10)

        # Orthorectified areas are metric and so the better cue; perspective
        # pixels still work, because the comparison is only ever within one
        # flight.
        geo_rows = track_store.load_georeferenced(target_folder, suffix)
        source = life_stage.AREA_PIXEL
        areas = {}
        if geo_rows:
            geo_by_detection = {row["detection_id"]: row for row in geo_rows}
            joined = [dict(row, **{k: geo_by_detection[row["detection_id"]][k]
                                   for k in ("gx1", "gy1", "gx2", "gy2")})
                      for row in rows
                      if row["detection_id"] in geo_by_detection]
            if joined:
                areas = life_stage.track_areas(joined, geo=True)
                source = life_stage.AREA_GEO
        if not areas:
            areas = life_stage.track_areas(rows, geo=False)
        areas = {track_id: entry for track_id, entry in areas.items()
                 if track_id not in no_animal}

        if log_fn:
            log_fn(f"Measuring {len(areas)} individual(s) on the {source} "
                   "boxes")
        if progress_fn:
            progress_fn(40)

        if cancel_check and cancel_check():
            raise CancelledException("Life stage cancelled")

        settings = life_stage.Config(
            z_threshold=float(config.get("life_stage_z", -2.0)),
            iqr_factor=float(config.get("life_stage_iqr_factor", 0.5)),
            min_individuals=int(config.get("life_stage_min_individuals", 4)))

        # A male was marked by his antlers, not his size, so he is an adult
        # whatever his box area says.
        males = [row["track_id"] for row in
                 classification_store.track_predictions(
                     target_folder, suffix, "sex")
                 if row["label"].lower() == "male"]

        # A cohort keeps every animal of its species - a robust median over
        # the whole herd is the point - but only the ones set to be measured,
        # and not already called by a classifier, take a verdict from it.
        def _takes_a_verdict(track_id):
            if track_id in called_by_model:
                return False
            return to_measure is None or track_id in to_measure

        # Each animal among its own kind: a roe deer is half a red deer at
        # any age, and measured against a herd of them an adult roe deer is
        # exactly the low outlier the rule looks for. The animals nobody
        # identified are compared with each other.
        groups = life_stage.cohorts(areas, species_of_track)
        found, ratios, cohort_of = [], {}, {}
        for name in sorted(groups, key=str):
            members = groups[name]
            assessed = life_stage.assess(members, settings, adults=males)
            taken = [item for item in assessed
                     if _takes_a_verdict(item.track_id)]
            wanted = any(_takes_a_verdict(track_id) for track_id in members)
            if log_fn and wanted:
                label = name or ("no known species" if len(groups) > 1
                                 else "")
                log_fn(life_stage.explain(taken, settings, source,
                                          cohort=label, size=len(members)))
            found.extend(taken)
            ratios.update(life_stage.cohort_ratio(assessed))
            for item in taken:
                cohort_of[item.track_id] = (name, len(members))

        if not found and not from_model:
            if progress_fn:
                progress_fn(100)
            return
        classification_store.record_track_predictions(
            target_folder, suffix, classification_store.LIFE_STAGE,
            from_model + [{
                "track_id": item.track_id, "label": item.label,
                # Size is one measurement per animal, not a vote - recorded as
                # a unanimous call of one so the table stays uniform.
                "votes": 1, "n": 1, "fraction": 1.0,
                "modality_in": source,
                "model": classification_store.SIZE_MODEL,
                "evidence": {
                    "area": item.area, "z": item.z, "gap": item.gap,
                    "separation": item.separation,
                    "cohort_ratio": ratios.get(item.track_id),
                    "cohort": cohort_of[item.track_id][0],
                    "cohort_size": cohort_of[item.track_id][1],
                    "frames": item.frames, "source": source,
                    "low_outlier": item.low_outlier,
                },
            } for item in found], log_fn=log_fn)

        self._apply_classification_results(
            config, suffix, [classification_store.LIFE_STAGE], log_fn=log_fn)

        _record_stage(config, "life_stage", suffix,
                      row_count=len(found), log_fn=log_fn)
        if progress_fn:
            progress_fn(100)

    #: Detections handed to a classifier per call: embedding vectors are
    #: small, crops are not. Keeps the memory of a stage independent of the
    #: size of the flight, and gives the progress bar something to show.
    _HEAD_BATCH = {"embeddings": 1024, "crops": 64}

    def _predict_in_batches(self, head, resolver, detection_ids, modality_in,
                            unmatched, progress=None, cancel_check=None,
                            fallback=None, via=None):
        """Per-frame calls for *detection_ids*, a batch at a time.

        :param fallback: a :class:`_SingleCameraHead` for the animals only
            one camera saw (see there); ``None`` skips them
        :param via: filled with ``detection_id -> (modality, model file)``
            for every frame the fallback classified, so the record of a
            frame names what actually called it
        :return: ``(usable ids, calls)`` - the detections that had an input
            (a vector or a crop), and their ``(class_index, probability)``
            in terms of *head*'s classes
        """
        from .core import classification

        size = self._HEAD_BATCH.get(getattr(head, "input", "embeddings"),
                                    1024)
        # A built-in matched head takes pairs only; what has no pair is
        # the fallback's (a custom implementation is handed what there is,
        # as its contract says).
        reads_vectors = getattr(head, "input", "embeddings") == "embeddings"
        built_in = not hasattr(head, "implementation")
        pairs_only = modality_in == "matched" and built_in and reads_vectors
        rule = classification.UNMATCHED_SKIP if pairs_only else unmatched
        usable, calls, without_pair = [], [], []
        total = len(detection_ids)
        for start in range(0, total, size):
            if cancel_check and cancel_check():
                raise CancelledException("Classification cancelled")
            ids, features = [], []
            for detection_id in detection_ids[start:start + size]:
                vector = self._head_input(head, resolver, detection_id,
                                          modality_in, rule)
                if vector is None:
                    if pairs_only:
                        without_pair.append(detection_id)
                    continue
                ids.append(detection_id)
                features.append(vector)
            if ids:
                calls.extend(self._head_predict(head, features, resolver, ids))
                usable.extend(ids)
            if progress is not None and total:
                progress(min(1.0, (start + size) / total))

        if without_pair and fallback is not None:
            ids, more = self._predict_single_camera(
                head, resolver, without_pair, fallback, size, via,
                cancel_check)
            usable.extend(ids)
            calls.extend(more)
        return usable, calls

    @staticmethod
    def _predict_single_camera(head, resolver, detection_ids, fallback, size,
                               via=None, cancel_check=None):
        """Calls of the single-camera classifier for *detection_ids*, in
        terms of *head*'s classes (matched by name - the two classifiers
        need not list them in the same order; a class *head* does not know
        is no call)."""
        ids, vectors = [], []
        for detection_id in detection_ids:
            vector = resolver.resolve(detection_id, fallback.modality)
            if vector is not None:
                ids.append(detection_id)
                vectors.append(vector)
        other = fallback.get() if ids else None
        if other is None:
            return [], []

        index_of = {label: index for index, label in enumerate(head.classes)}
        model = os.path.basename(getattr(other, "path", "") or "")
        usable, calls = [], []
        for start in range(0, len(ids), size):
            if cancel_check and cancel_check():
                raise CancelledException("Classification cancelled")
            chunk = ids[start:start + size]
            for detection_id, (index, probability) in zip(
                    chunk, other.predict(vectors[start:start + size])):
                label = (other.classes[index]
                         if index < len(other.classes) else None)
                if label not in index_of:
                    continue
                usable.append(detection_id)
                calls.append((index_of[label], probability))
                if via is not None:
                    via[detection_id] = (fallback.modality, model)
        fallback.frames += len(usable)
        return usable, calls

    def _single_camera_fallback(self, config, task, spec, modality_in,
                                unmatched, projection, log_fn=None):
        """A :class:`_SingleCameraHead` for *task*, or ``None`` when the
        task's classifier does not read both cameras, the user chose to
        skip unmatched animals, or the classifier is a file or an
        implementation of the user's own - which has no single-camera
        counterpart to fall back on."""
        from .core import classification, custom_models

        if modality_in != "matched" or unmatched not in (
                classification.UNMATCHED_RGB, classification.UNMATCHED_THERMAL):
            return None
        source = spec.get("model", "default")
        if source == custom_models.SOURCE:
            return None       # handed what there is, as its contract says
        if source == "custom":
            if log_fn:
                log_fn(f"{task}: 'fall back to {unmatched}' needs the "
                       "published single-camera classifier; with a model "
                       "file of your own, animals only one camera saw are "
                       "skipped")
            return None
        return _SingleCameraHead(
            lambda: self._open_head(config, task, spec, unmatched,
                                    projection, log_fn)[0],
            unmatched, task, log_fn)

    def _run_head(self, config, target_folder, suffix, task, spec,
                  detection_ids, resolver, unmatched, projection, log_fn,
                  progress=None, cancel_check=None):
        """Run one per-frame head and record its output. Returns its labels."""
        from .core import classification_store

        modality_in = spec.get("modality", "matched")
        head, _dim = self._open_head(config, task, spec, modality_in,
                                     projection, log_fn)

        if getattr(head, "level", "frame") == "track":
            raise ValueError(
                f"The {task} classifier {head.path} decides per track, but "
                f"{task} is a per-frame call. Use a frame-level classifier "
                "for it.")

        fallback = self._single_camera_fallback(
            config, task, spec, modality_in, unmatched, projection, log_fn)
        via: Dict[int, tuple] = {}
        usable, calls = self._predict_in_batches(
            head, resolver, list(detection_ids), modality_in, unmatched,
            progress, cancel_check, fallback=fallback, via=via)
        if hasattr(head, "close"):
            head.close()
        if fallback is not None:
            fallback.close()

        if not usable:
            if log_fn:
                log_fn(f"No features available for '{task}' - nothing to do")
            return {}

        classes = head.classes
        predictions, labels = [], {}
        for detection_id, (index, probability) in zip(usable, calls):
            label = classes[index] if index < len(classes) else str(index)
            labels[detection_id] = label
            called_by = via.get(
                detection_id, (modality_in, os.path.basename(head.path)))
            predictions.append({
                "detection_id": detection_id, "label": label,
                "class_index": index, "prob": probability,
                "modality_in": called_by[0], "model": called_by[1],
            })

        classification_store.record_frame_predictions(
            target_folder, suffix, task, predictions, log_fn=log_fn)

        if log_fn:
            counts: Dict[str, int] = {}
            for label in labels.values():
                counts[label] = counts.get(label, 0) + 1
            summary = ", ".join(f"{n} {name}" for name, n in
                                sorted(counts.items(), key=lambda x: -x[1]))
            skipped = len(detection_ids) - len(usable)
            note = f"; {skipped} skipped for want of features" if skipped else ""
            log_fn(f"{task}: {summary}{note}")
        return labels

    def _run_voted_task(self, config, target_folder, suffix, task, spec,
                        by_track, voting_frames, resolver, unmatched,
                        projection, quorum, min_frames, frame_source,
                        species_of_track, log_fn, progress=None,
                        cancel_check=None):
        """Run a per-frame head and aggregate it per track by quorum vote."""
        from .core import classification, classification_store, hf_access

        modality_in = spec.get("modality", "matched")
        frame_rows, track_rows = [], []
        resolved_species = dict(species_of_track)
        species_names = self._species_names_of_labels(config, target_folder)

        # Sex is chosen per species, so its heads are opened lazily and cached
        # - a flight with three species uses three different classifiers.
        heads: Dict[str, Any] = {}
        # ... and with each, the single-camera classifier for the animals
        # only one camera saw; which of the two called a frame is recorded.
        fallbacks: Dict[str, Any] = {}
        via: Dict[int, tuple] = {}

        for position, (track_id, members) in enumerate(
                sorted(by_track.items())):
            if cancel_check and cancel_check():
                raise CancelledException("Classification cancelled")
            if progress is not None:
                progress(position / max(1, len(by_track)))
            chosen = voting_frames.get(track_id, [])
            if not chosen:
                continue

            key = ""
            if task in hf_access.PER_SPECIES_TASKS:
                # The cue is species-specific, so the model is chosen by the
                # species the vote just assigned. A species nobody has a
                # classifier for is left uncalled rather than guessed at - for
                # life stage the size estimate then fills the gap.
                key = resolved_species.get(track_id, "")
                # Defaults applied the same way the per-species dialog
                # shows them, so a never-saved selection still runs the
                # published model for the species it was fitted on.
                per_species = hf_access.per_species_sources(
                    spec, task, [key]).get(key) if key else None
                selected = (per_species or {}).get("model", "off")
                # "size" is a measurement, not a head - the life-stage step
                # makes those calls.
                if per_species is None or selected in ("off", "size"):
                    continue
                spec_for_track = dict(spec, **per_species)
            else:
                spec_for_track = spec

            if key not in heads:
                heads[key] = self._open_head(
                    config, task, spec_for_track, modality_in, projection,
                    log_fn)
                fallbacks[key] = self._single_camera_fallback(
                    config, task, spec_for_track, modality_in, unmatched,
                    projection, log_fn)
            head, _dim = heads[key]

            track_level = getattr(head, "level", "frame") == "track"
            usable, features, calls = [], [], []
            if track_level:
                # the whole animal at once: that is what "track level" means
                for detection_id in chosen:
                    vector = self._head_input(head, resolver, detection_id,
                                              modality_in, unmatched)
                    if vector is None:
                        continue
                    usable.append(detection_id)
                    features.append(vector)
            else:
                usable, calls = self._predict_in_batches(
                    head, resolver, list(chosen), modality_in, unmatched,
                    cancel_check=cancel_check, fallback=fallbacks.get(key),
                    via=via)
            if not usable:
                continue

            classes = head.classes
            if track_level:
                # A track-level classifier (custom implementation) sees the
                # animal's frames at once and makes the call itself, so
                # there is no per-frame result and no vote to take.
                call = head.predict_track(features, resolver.items(usable))
                if call is None:
                    continue
                index, probability = call
                label = classes[index] if index < len(classes) else str(index)
                if task == "species":
                    resolved_species[track_id] = species_names(label)
                track_rows.append({
                    "track_id": track_id, "label": label,
                    "votes": len(usable), "n": len(usable),
                    "fraction": probability,
                    "modality_in": modality_in,
                    "model": os.path.basename(head.path),
                    "evidence": {"frames": frame_source.get(track_id, ""),
                                 "class_index": index, "level": "track"},
                })
                continue

            per_frame = []
            for detection_id, (index, probability) in zip(usable, calls):
                label = classes[index] if index < len(classes) else str(index)
                per_frame.append((index, label))
                called_by = via.get(
                    detection_id, (modality_in, os.path.basename(head.path)))
                frame_rows.append({
                    "detection_id": detection_id, "label": label,
                    "class_index": index, "prob": probability,
                    "modality_in": called_by[0], "model": called_by[1],
                })

            vote = classification.quorum_vote(per_frame, quorum, min_frames)
            if vote is None:
                # Abstain on the *call*, never on the animal: the track keeps
                # its place in the census with the attribute left unknown.
                continue
            if task == "species":
                # In the project's words, because that is what the
                # per-species model choice of the next task is keyed on.
                resolved_species[track_id] = species_names(vote.label)
            track_rows.append({
                "track_id": track_id, "label": vote.label,
                "votes": vote.votes, "n": vote.n, "fraction": vote.fraction,
                "modality_in": modality_in,
                "model": os.path.basename(head.path),
                "evidence": {"frames": frame_source.get(track_id, ""),
                             "class_index": vote.class_index},
            })

        for opened, _dim in heads.values():
            if hasattr(opened, "close"):
                opened.close()
        for fallback in fallbacks.values():
            if fallback is not None:
                fallback.close()

        classification_store.record_frame_predictions(
            target_folder, suffix, task, frame_rows)
        classification_store.record_track_predictions(
            target_folder, suffix, task, track_rows, log_fn=log_fn)

        if log_fn:
            counts: Dict[str, int] = {}
            for row in track_rows:
                counts[row["label"]] = counts.get(row["label"], 0) + 1
            summary = ", ".join(f"{n} {name}" for name, n in
                                sorted(counts.items(), key=lambda x: -x[1]))
            undecided = len(by_track) - len(track_rows)
            note = (f"; {undecided} track(s) left undecided"
                    if undecided else "")
            log_fn(f"{task}: {summary or 'nothing called'}{note}")
        return resolved_species

    @staticmethod
    def _head_input(head, resolver, detection_id, modality_in, unmatched):
        """What *head* reads for one detection: its embedding vector, or -
        for a custom classifier working on the image - its crop."""
        if getattr(head, "input", "embeddings") == "crops":
            return resolver.crops.resolve(
                detection_id, modality_in, unmatched,
                size=getattr(head, "crop_size", 224))
        return resolver.resolve(detection_id, modality_in, unmatched)

    @staticmethod
    def _head_predict(head, features, resolver, detection_ids):
        """Per-frame calls of a built-in head or a custom classifier (which
        is also told which detection each row is, where it is and where the
        camera was)."""
        if hasattr(head, "implementation"):
            return head.predict(features, resolver.items(detection_ids))
        return head.predict(features)

    def _crop_resolver(self, config, target_folder, suffix, rows, images,
                       other_rows, other_images, partner_of_primary):
        """Crops for classifiers that read the image (core.classification
        ``CropResolver``); frames are only read when one asks."""
        from .core import classification

        other = "w" if suffix == "t" else "t"
        boxes = {
            suffix: {r["detection_id"]: (r["frame"], (r["x1"], r["y1"],
                                                      r["x2"], r["y2"]))
                     for r in rows},
            other: {r["detection_id"]: (r["frame"], (r["x1"], r["y1"],
                                                     r["x2"], r["y2"]))
                    for r in other_rows},
        }
        pose_images = {suffix: images, other: other_images}

        # The imagery follows the Classification tab's "Projection": the
        # camera frames, or the orthorectified per-frame GeoTIFFs, where a
        # box is placed through its world coordinates (as step C1 does).
        from .core import geo_crops, track_store
        sources = {m: self._raster_source(
            config, target_folder, m,
            config.get("classification_projection", "non_geo"))
            for m in (suffix, other)}
        ortho = sources[suffix] is not None
        world_boxes = None
        if ortho:
            world_boxes = {
                m: {row["detection_id"]: (row["gx1"], row["gy1"],
                                          row["gx2"], row["gy2"])
                    for row in track_store.load_georeferenced(
                        target_folder, m)}
                for m in (suffix, other)}

        def read_image(modality, frame, world_box=None):
            entries = pose_images.get(modality) or []
            if not 0 <= frame < len(entries):
                return None
            if entries[frame].get("duplicated"):
                return None         # frozen thermal image (core.poses)
            if ortho:
                # the frame's GeoTIFF, or the ALFS integral (and tile)
                # showing this box
                return sources[modality].read_for(frame, world_box)
            return self._read_frame_image(
                os.path.join(target_folder, f"frames_{modality}"),
                entries[frame].get("imagefile") or "", frame)

        return classification.CropResolver(
            suffix, boxes["t"], boxes["w"], partner_of_primary, read_image,
            world_boxes=world_boxes, to_pixel=geo_crops.geo_box_to_pixel,
            config=classification.CropConfig(
                padding=float(config.get("classification_crop_padding", 0.25)),
                size=int(config.get("classification_crop_size", 224)),
                letterbox=bool(config.get("classification_letterbox", True))))

    def _open_head(self, config, task, spec, modality_in, projection,
                   log_fn=None):
        """Load the head configured for *task*, downloading a default if needed."""
        from .core import classification, hf_access

        models_dir = self._get_default_model_dir()
        source = spec.get("model", "default")

        from .core import custom_models
        if source == custom_models.SOURCE:
            head = custom_models.ClassifierHead(
                custom_models.open_implementation(
                    spec, custom_models.CLASSIFIER,
                    self._custom_context(config, custom_models.CLASSIFIER,
                                         modality_in, log_fn, task=task)))
            if log_fn:
                log_fn(f"Using custom {task} classifier {head.path} "
                       f"(reads {head.input}, decides per {head.level}; "
                       f"classes: {', '.join(head.classes)})")
            if head.input == custom_models.INPUT_EMBEDDINGS \
                    and projection is None:
                raise ValueError(
                    f"{head.path} reads embeddings, but none have been "
                    "computed for this camera. Run 'Compute DINOv3 "
                    "Embeddings' first.")
            return head, 0

        if projection is None:
            raise ValueError(
                f"No embeddings found for the {task} classifier. Run "
                "'Compute DINOv3 Embeddings' for this camera first.")
        if projection == "alfs" and source != "custom":
            raise ValueError(
                f"No default {task} classifier has been published for ALFS "
                "imagery yet. Choose a custom model or a custom "
                "implementation for it in the Classification tab, or switch "
                "the projection.")

        if source == "custom":
            path = (spec.get("path") or "").strip()
            if not path:
                raise ValueError(
                    f"The {task} classifier is set to a custom model but no "
                    "file was chosen.")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{task} classifier not found: {path}")
        else:
            made_by = config.get("classification_embedded_by", "")
            if custom_models.is_custom_backbone(made_by):
                raise ValueError(
                    f"The embeddings were computed by {made_by}, and the "
                    f"published {task} classifier reads DINOv3 vectors. "
                    "Choose a classifier trained on these embeddings for "
                    f"{task} in the Classification tab (a custom model or "
                    "a custom implementation), or compute the embeddings "
                    "with DINOv3.")
            repo = hf_access.default_head_repo(task)
            if not repo:
                raise ValueError(
                    f"There is no default {task} classifier yet. Choose a "
                    "custom model in the Classification tab, or switch this "
                    "task off.")
            # The published classifier as this release was tested with it:
            # downloaded where missing, and replaced where the file here is
            # another version (hf_access.ensure_head).
            path = hf_access.ensure_head(
                repo, task, projection, modality_in,
                hf_access.head_local_path(
                    models_dir, task, projection, modality_in),
                config.get("hf_token", ""), log_fn,
                download=self._download_head)

        dim = hf_access.feature_dim(
            modality_in, int(config.get("classification_backbone_dim",
                                        hf_access.BACKBONE_DIM)))
        return classification.Head(path, feature_dim=dim, log_fn=log_fn), dim

    @staticmethod
    def _download_head(repo, task, projection, modality_in, destination,
                       token, log_fn=None):
        """Fetch a published head into the shared models folder.

        Kept as a thin wrapper: tests patch it, and the class-mapping dialog
        shares the implementation in :func:`core.hf_access.download_head`.
        """
        from .core import hf_access

        return hf_access.download_head(
            repo, task, projection, modality_in, destination, token,
            log_fn=log_fn)

    @staticmethod
    def _stored_occlusion(target_folder: str, modality: str) -> Dict[int, Any]:
        """Occlusion values already on the detections.

        This is what the labelling tool writes, and it is the second source of
        frame selection: a hand annotation outranks a 78 %-accurate head.
        """
        from .core import store

        path = store.stage_path(target_folder, store.DETECTIONS, modality)
        if not os.path.isfile(path):
            return {}
        conn = store.open_store(path, store.DETECTIONS, modality)
        try:
            found = {}
            for row in conn.execute(
                    "SELECT detection_id, attributes FROM detections "
                    "WHERE attributes IS NOT NULL AND attributes <> ''"):
                try:
                    attributes = json.loads(row["attributes"])
                except (ValueError, TypeError):
                    continue
                if isinstance(attributes, dict) and "occlusion" in attributes:
                    found[int(row["detection_id"])] = attributes["occlusion"]
            return found
        finally:
            conn.close()

    def _thermal_anchor_sizes(self, config: Dict[str, Any],
                              target_folder: str, camera_suffix: str,
                              log_fn=None) -> Dict[int, tuple]:
        """RGB crop sizes taken from each detection's thermal partner.

        The thermal box is the looser of the two and so more reliably encloses
        the whole animal, antlers included. Only the *crop* is affected -
        nothing rewrites the stored detections, so geo-referencing and tracking
        stay valid.

        Empty unless this is the RGB modality, the option is on, and a matching
        run exists.
        """
        from .core import (classification, match_store, track_matching,
                           track_store)

        if camera_suffix != "w":
            return {}
        if not config.get("match_thermal_anchored", True):
            return {}

        run = match_store.active_run(target_folder)
        if run is None:
            return {}

        affine = track_matching.Affine.from_json(run.get("affine"))
        inverse = affine.inverse_scale()
        partners = match_store.partner_detections(target_folder, "w")
        if not partners:
            return {}

        thermal = {row["detection_id"]: row for row
                   in track_store.load_pixel_tracks(target_folder, "t")}

        sizes = {}
        for detection_w, detection_t in partners.items():
            box = thermal.get(detection_t)
            if box is None:
                continue
            sizes[detection_w] = classification.anchored_size(
                (box["x1"], box["y1"], box["x2"], box["y2"]), inverse)

        if log_fn and sizes:
            log_fn(f"{len(sizes)} RGB crop(s) sized from their thermal partner")
        return sizes

    @staticmethod
    def _read_frame_image(frames_folder: str, imagefile: str, frame: int):
        """Read a frame image, or ``None`` when it is not on disk."""
        import cv2

        name = imagefile or f"frame_{frame:06d}.jpg"
        path = os.path.join(frames_folder, name)
        if not os.path.isfile(path):
            return None
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            return None
        # cv2 reads BGR; the backbone's processor expects RGB. cvtColor rather
        # than a ``[:, :, ::-1]`` slice, which leaves a negative stride that
        # cv2.resize then refuses.
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        return image

    @staticmethod
    def _load_pose_images(target_folder: str, camera_suffix: str) -> list:
        """The ``images`` array of a modality's poses file."""
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        if not os.path.exists(poses_file):
            raise FileNotFoundError(
                f"poses_{camera_suffix}.json not found - run frame extraction "
                f"for this camera first.")
        with open(poses_file, "r", encoding="utf-8") as handle:
            return json.load(handle).get("images", [])

    @staticmethod
    def _world_centres(target_folder: str, camera_suffix: str) -> dict:
        """``detection_id -> (x, y)`` ground centre of each geo-referenced box.

        Empty when the modality has not been geo-referenced, which is how
        cross-modal matching decides whether it can work in metres.
        """
        from .core import track_store

        centres = {}
        for row in track_store.load_georeferenced(target_folder, camera_suffix):
            centres[row["detection_id"]] = (
                (float(row["gx1"]) + float(row["gx2"])) / 2.0,
                (float(row["gy1"]) + float(row["gy2"])) / 2.0)
        return centres

    @staticmethod
    def _frame_size(images: list):
        """``(width, height)`` of the first pose image that reports one."""
        for image in images:
            width = image.get("width") or image.get("imagewidth")
            height = image.get("height") or image.get("imageheight")
            if width and height:
                return (float(width), float(height))
        return None

    def run_track_perpendicular(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Calculate perpendicular distances from the last bounding box of each track to the flight route.

        For each track, finds the last detection (highest frame number), computes its
        center, and finds the nearest point on the AirData flight route LineString.
        Results are saved to:
          flight_route_{fr}/perpendicular_tracks_{trk}.json          (flat list, used by QGIS layer)
          flight_route_{fr}/perpendicular_tracks_by_track_{trk}.json (keyed by track_id)
        Both are suffixed with the tracking camera the distances were computed for.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        :param cancel_check: Optional function that returns True if cancelled
        """
        target_folder = config["target_folder"]
        target_epsg = config.get("target_epsg", 32633)
        fr_camera = config.get("flight_route_camera", "T")
        fr_suffix = "t" if fr_camera == "T" else "w"
        trk_camera = config.get("tracking_camera", "T")
        trk_suffix = "t" if trk_camera == "T" else "w"

        if log_fn:
            log_fn("Calculating perpendicular distances for tracks to flight route...")

        if progress_fn:
            progress_fn(5)

        # Load flight route LineString (camera-specific folder)
        route_line_file = os.path.join(target_folder, f"flight_route_{fr_suffix}", "flight_route.geojson")
        if not os.path.exists(route_line_file):
            raise FileNotFoundError(
                "flight_route.geojson not found. Please run 'Generate Flight Route' first."
            )

        with open(route_line_file, 'r') as f:
            route_geojson = json.load(f)

        route_coords = None
        for feature in route_geojson.get("features", []):
            geom = feature.get("geometry", {})
            if geom.get("type") == "LineString":
                route_coords = geom["coordinates"]
                break

        if not route_coords or len(route_coords) < 2:
            raise RuntimeError(
                "Flight route does not contain a valid LineString. "
                "Need at least 2 GPS points in the AirData file."
            )

        if log_fn:
            log_fn(f"Flight route loaded: {len(route_coords)} GPS points")

        if progress_fn:
            progress_fn(15)

        # Load DEM coordinate offset so poses locations can be converted to world CRS
        x_offset, y_offset = 0.0, 0.0
        dem_path = config.get("dem_path", "")
        if dem_path:
            dem_meta_path = config.get("alfs_dem_metadata_path") or \
                dem_path.replace(".gltf", ".json").replace(".glb", ".json")
            if os.path.exists(dem_meta_path):
                try:
                    with open(dem_meta_path, 'r') as f:
                        dem_meta = json.load(f)
                    origin = dem_meta.get("origin", [0, 0, 0])
                    x_offset, y_offset = float(origin[0]), float(origin[1])
                except Exception:
                    quiet.problem(
                        f"The DEM metadata {dem_meta_path} could not be read: distances are computed "
                        f"without the DEM's origin")

        # The frames of the camera the tracks are from.
        poses_images, frame_to_image = _camera_frames(
            target_folder, trk_suffix, log_fn)

        if progress_fn:
            progress_fn(20)

        # Load all georeferenced track CSV files from tracks folder (camera-specific)
        # Collect all entries: {track_id: [rows...]}
        from collections import defaultdict
        all_tracks: Dict[int, list] = defaultdict(list)

        # From the store: its track ids are the ones every other consumer uses,
        # and it applies the population filter - so false positives never
        # reach the distance sampling that reads these distances; the
        # survey's species filter is applied there, by class. The CSVs know nothing of either.
        from .core import analytics_source, store as _store

        self._require_store(target_folder, _store.TRACKS, trk_suffix,
                            "Track Animals")
        try:
            rows, provenance = analytics_source.load_rows(
                target_folder, trk_suffix)
        except analytics_source.AnalyticsError:
            rows, provenance = [], {}
        for row in rows:
            if row.get("track_id") is None:
                continue
            all_tracks[row["track_id"]].append({
                "frame": row["frame"],
                "x1": row["gx1"], "y1": row["gy1"], "z1": row["gz1"],
                "x2": row["gx2"], "y2": row["gy2"], "z2": row["gz2"],
                "conf": row["confidence"] or 1.0,
                "cls": row["species_id"],
                "detection_id": row["detection_id"],
            })
        if all_tracks and log_fn:
            summary = analytics_source.describe_filter(provenance)
            log_fn(f"Loaded {len(all_tracks)} track(s) from the store - "
                   f"{summary}")

        if not all_tracks:
            raise RuntimeError(
                "No geo-referenced tracks in the store. Run 'Track Animals' "
                "first.")

        if progress_fn:
            progress_fn(40)

        # FOV polygon cache: computed once per unique frame, reused across tracks
        # that share the same last-detection frame.
        fov_cache: Dict[int, list] = {}
        cam_pos_cache: Dict[int, tuple] = {}

        # For each track, take the last detection and compute perpendicular
        results = []
        by_track: Dict[str, dict] = {}

        for i, (track_id, rows) in enumerate(sorted(all_tracks.items())):
            if cancel_check and cancel_check():
                raise CancelledException("Track perpendicular calculation cancelled")

            # Last detection = highest frame number
            last = max(rows, key=lambda r: r['frame'])
            cx = (last['x1'] + last['x2']) / 2.0
            cy = (last['y1'] + last['y2']) / 2.0
            cz = (last['z1'] + last['z2']) / 2.0

            frame_idx = last['frame']
            if frame_idx not in fov_cache:
                if poses_images and frame_idx < len(poses_images):
                    img_meta = poses_images[frame_idx]
                    fov_cache[frame_idx] = self._compute_frame_fov_polygon(
                        img_meta, x_offset, y_offset)
                    location = img_meta.get("location", [0, 0, 0])
                    cam_pos_cache[frame_idx] = (
                        float(location[0]) + x_offset,
                        float(location[1]) + y_offset
                    )
                else:
                    fov_cache[frame_idx] = None

            fov_poly = fov_cache[frame_idx]
            cam_pos = cam_pos_cache.get(frame_idx)
            if fov_poly and cam_pos:
                best_fx, best_fy, best_dist = self._nearest_on_fov_linestring(
                    route_coords, fov_poly, cx, cy, cam_pos[0], cam_pos[1])
            elif fov_poly:
                best_fx, best_fy, best_dist = self._nearest_on_fov_linestring(
                    route_coords, fov_poly, cx, cy)
            else:
                best_fx, best_fy, best_dist = self._nearest_on_linestring(
                    route_coords, cx, cy)

            last_image = frame_to_image.get(frame_idx, f"frame_{frame_idx:06d}")

            results.append({
                'track_id': track_id,
                # Which detection the distance was measured from, so the row
                # can be traced back rather than re-derived.
                'detection_id': last.get('detection_id'),
                'last_frame': frame_idx,
                'last_image': last_image,
                'confidence': last['conf'],
                'class_id': last['cls'],
                'detection_center': [cx, cy, cz],
                'foot_point': [best_fx, best_fy],
                'distance_m': round(best_dist, 4)
            })

            by_track[str(track_id)] = {
                'detection_id': last.get('detection_id'),
                'last_frame': frame_idx,
                'last_image': last_image,
                'center': [cx, cy, cz],
                'perpendicular': [best_fx, best_fy, cz],
                'distance': round(best_dist, 4)
            }

            if progress_fn:
                progress_fn(40 + int((i / len(all_tracks)) * 55))

        if log_fn:
            log_fn(f"FOV polygons computed for {len(fov_cache)} unique frames")

        if progress_fn:
            progress_fn(97)

        route_folder = os.path.join(target_folder, f"flight_route_{fr_suffix}")
        os.makedirs(route_folder, exist_ok=True)

        # Flat list for QGIS layer
        flat_output = {
            'crs': f"EPSG:{target_epsg}",
            'total_tracks': len(results),
            'tracks': results
        }
        flat_file = os.path.join(route_folder, f"perpendicular_tracks_{trk_suffix}.json")
        with open(flat_file, 'w', encoding='utf-8') as f:
            json.dump(flat_output, f, indent=2)

        # Per-track keyed output
        by_track_file = os.path.join(route_folder, f"perpendicular_tracks_by_track_{trk_suffix}.json")
        with open(by_track_file, 'w', encoding='utf-8') as f:
            json.dump(by_track, f, indent=2)

        if log_fn:
            log_fn(f"Track perpendicular saved to: {flat_file}")
            log_fn(f"Per-track summary saved to: {by_track_file}")
            distances = [r['distance_m'] for r in results]
            log_fn(f"Distance stats: min={min(distances):.1f}m, "
                   f"max={max(distances):.1f}m, "
                   f"mean={sum(distances) / len(distances):.1f}m")

        if progress_fn:
            progress_fn(100)

    # ------------------------------------------------------------------ #
    # Survey analytics: density heatmap + distance sampling
    # ------------------------------------------------------------------ #

    @staticmethod
    def _require_store(target_folder: str, kind: str, modality: str,
                       step: str) -> str:
        """The path of a stage store, or an error naming the step that makes it.

        Every step reads its input from the store. The 5.x text files are no
        longer read - they are written for external scripts, and a project can
        turn that off - so "the text file is there" says nothing about whether
        the step can run.
        """
        from .core import store as _store

        path = _store.stage_path(target_folder, kind, modality)
        if not os.path.isfile(path):
            camera = "thermal" if modality == "t" else "RGB"
            raise FileNotFoundError(
                f"No {kind} results for the {camera} camera in "
                f"{target_folder}. Run '{step}' first. (A 5.x project needs "
                "'Migrate 5.x…' on the Input tab once; the text files "
                "themselves are no longer read.)")
        return path

    @staticmethod
    def species_slug(name: str) -> str:
        """A species name as a filename fragment: 'roe deer' → 'roe-deer'."""
        keep = [c.lower() if c.isalnum() else "-" for c in (name or "")]
        slug = "".join(keep).strip("-")
        while "--" in slug:
            slug = slug.replace("--", "-")
        return slug or "species"

    @staticmethod
    def _raster_source(config, target_folder: str, suffix: str,
                       projection: str):
        """The georeferenced rasters behind a projection setting
        (core.raster_sources): per-frame GeoTIFFs or ALFS integrals; None
        for the perspective frames."""
        from .core import raster_sources

        kind = raster_sources.kind_of(projection)
        if kind == raster_sources.PERSPECTIVE:
            return None
        # An ALFS integral stands in for the frames within one sampling
        # step of its central frame.
        max_gap = None
        if kind == raster_sources.ALFS:
            max_gap = max(1, int(config.get("alfs_sampling_rate") or 1))
        return raster_sources.RasterSource(
            target_folder, suffix, kind, max_gap=max_gap)

    def _pose_lookup(self, config, target_folder: str, images):
        """``frame index -> custom_models.Pose``: the camera extrinsics a
        custom implementation is given, with this flight's correction
        factors applied (the camera the plugin itself works with). Cached
        per frame; never fails a run - without the camera stack the
        rotation is simply left out."""
        from .core import agl_profile, custom_models
        from .core.camera_pose import corrected_pose

        try:
            origin = agl_profile.dem_origin(
                config.get("dem_path") or "",
                config.get("alfs_dem_metadata_path") or "", target_folder)
        except Exception:  # noqa: BLE001  # nosec B110 - world stays None
            origin = None
        cache: Dict[int, Any] = {}

        def pose_of(frame_idx: int):
            if frame_idx in cache:
                return cache[frame_idx]
            if not 0 <= frame_idx < len(images):
                return None
            meta = images[frame_idx]
            try:
                correction = self.get_correction_for_frame(frame_idx, config)
            except Exception:  # noqa: BLE001 - no correction configured
                correction = {}
            try:
                corrected = corrected_pose(
                    meta, correction.get("translation"),
                    correction.get("rotation"))
            except Exception:  # noqa: BLE001 - no alfspy / pyrr
                corrected = None
            cache[frame_idx] = custom_models.make_pose(
                meta, correction, origin, corrected)
            return cache[frame_idx]

        return pose_of

    def _custom_context(self, config, kind: str, camera: str, log_fn=None,
                        task: str = "", min_confidence: float = 0.0,
                        progress=None):
        from .core import custom_models, raster_sources
        projection = raster_sources.context_name(config.get(
            "detection_projection" if kind == custom_models.DETECTOR
            else "classification_projection"))
        context = self._custom_context_for(
            config, kind, camera, log_fn, task, min_confidence, projection)
        if progress is not None:
            def report(fraction):
                try:
                    progress(min(1.0, max(0.0, float(fraction))))
                except (TypeError, ValueError):
                    pass            # not a number: ignore, never fail a run
            context.progress = report
        return context

    def _custom_context_for(self, config, kind, camera, log_fn, task,
                            min_confidence, projection):
        """What a custom implementation's ``setup`` is handed
        (core.custom_models). *camera* is t / w or thermal / rgb / matched."""
        from .core import classification, custom_models

        camera = {"t": "thermal", "w": "rgb"}.get(camera, camera)
        try:
            device = classification.resolve_device(
                config.get("classification_device", "auto"))
        except Exception:  # noqa: BLE001 - no torch: the code decides
            device = "cpu"
        return custom_models.Context(
            kind=kind, camera=camera, task=task, device=device,
            model_dir=self._get_default_model_dir(),
            min_confidence=min_confidence, projection=projection,
            target_folder=config.get("target_folder", ""),
            log=(log_fn or (lambda message: None)))

    def _raster_boxes_to_frame(self, config, target_folder, camera_suffix,
                               images, frames_folder):
        """``(frame, transform, raster boxes) -> frame boxes`` for
        detection on GeoTIFFs (core.ortho_detection): the DEM gives the
        ground height under each corner, the frame's corrected camera
        projects it into the extracted frame."""
        import cv2

        from .core import agl_profile, ortho_detection
        from .core.camera_pose import build_camera, world_to_pixel

        dem_path = config.get("dem_path") or ""
        if not dem_path or not os.path.isfile(dem_path):
            raise RuntimeError(
                "Detection on the GeoTIFFs needs the DEM (Input tab) to "
                "bring the boxes back into the camera frames.")
        origin = agl_profile.dem_origin(
            dem_path, config.get("alfs_dem_metadata_path") or "",
            target_folder)
        if origin is None:
            raise RuntimeError(
                "The DEM origin could not be found (DEM metadata JSON), so "
                "the GeoTIFFs cannot be related to the camera poses.")

        # size of the extracted frames: the boxes are stored in their pixels
        size = None
        for image in images:
            path = os.path.join(frames_folder, image.get("imagefile") or "")
            if os.path.isfile(path):
                first = cv2.imread(path)
                if first is not None:
                    size = (first.shape[1], first.shape[0])
                    break
        if size is None:
            raise RuntimeError(
                "No extracted frame could be read to get the frame size.")
        width, height = size
        cameras: Dict[int, Any] = {}

        def heights(points):
            import numpy as np
            return agl_profile.ground_heights(
                dem_path, [(float(x), float(y)) for x, y in np.asarray(points)])

        def to_frame(frame_idx, transform, boxes):
            import numpy as np

            if frame_idx not in cameras:
                correction = self.get_correction_for_frame(frame_idx, config)
                cameras[frame_idx] = build_camera(
                    images[frame_idx], correction["translation"],
                    correction["rotation"], aspect_ratio=width / height)
            camera = cameras[frame_idx]

            def project(points):
                return world_to_pixel(
                    np.asarray(points, dtype=np.float64), width, height,
                    camera)

            return ortho_detection.boxes_to_frame(
                boxes, transform, (origin[0], origin[1]), heights, project,
                width, height)

        return to_frame

    def run_detection(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Run animal detection on extracted frames.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        import cv2

        camera = config.get("detection_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        target_folder = config["target_folder"]
        # Pick the model matching the selected modality; fall back to the
        # legacy single-model key for old configs.
        if camera == "T":
            model_path = config.get("thermal_model_path") or config.get("model_path")
        else:
            model_path = config.get("rgb_model_path") or config.get("model_path")
        min_confidence = config.get("min_confidence", 0.5)

        # Frame filter options (use start/end frame like alfs)
        use_all_frames = config.get("detect_use_all_frames", True)
        start_frame = config.get("detect_start_frame", 0)
        end_frame = config.get("detect_end_frame", 999999)
        sample_rate = config.get("detect_sample_rate", 1)

        # Set frames folder based on camera selection
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        if log_fn:
            log_fn(f"Running detection on {camera_name} frames...")

        # A custom implementation (core.custom_models) replaces the
        # Ultralytics detector; frame selection, storage and everything
        # downstream stay the same.
        from .core import custom_models
        custom_spec = (config.get("custom_implementations") or {}).get(
            f"detector_{camera_suffix}")
        use_custom = custom_models.is_custom(custom_spec)

        if not use_custom:
            # Download default model if not specified
            if not model_path:
                if log_fn:
                    log_fn(f"No {camera_name} model specified, downloading default model...")
                model_path = self.download_default_model(log_fn, camera=camera)

            # Verify model exists
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")

            if log_fn:
                log_fn(f"Using model: {model_path}")

        # Load poses to get frame list
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        with open(poses_file, 'r') as f:
            poses = json.load(f)

        images = poses.get("images", [])
        total_frames = len(images)

        if total_frames == 0:
            raise RuntimeError(f"No frames found in poses_{camera_suffix}.json")

        if log_fn:
            log_fn(f"Found {total_frames} extracted {camera_name} frames")

        # Apply frame filters (start/end frame, then sample rate)
        if use_all_frames:
            frame_indices = list(range(total_frames))
            if log_fn:
                log_fn("Frame range: All frames")
        else:
            # Clamp end_frame to valid range
            end_frame = min(end_frame, total_frames - 1)
            frame_indices = list(range(start_frame, end_frame + 1))
            if log_fn:
                log_fn(f"Frame range: {start_frame} to {end_frame}")

        # Apply sample rate
        if sample_rate > 1:
            frame_indices = frame_indices[::sample_rate]
            if log_fn:
                log_fn(f"Sampling every {sample_rate}th frame")

        # A frozen frame would repeat the previous frame's boxes, which
        # reads as an animal standing still. The gap is closed by the
        # track interpolation, like any other missed frame.
        frame_indices = _drop_duplicated(frame_indices, images, log_fn)

        if len(frame_indices) == 0:
            raise RuntimeError("No frames to process after applying filters")

        if log_fn:
            log_fn(f"Processing {len(frame_indices)} frames after filtering")

        # Create output folder (camera-specific)
        detections_folder = os.path.join(target_folder, f"detections_{camera_suffix}")
        os.makedirs(detections_folder, exist_ok=True)

        # Initialize detector
        custom = None
        detector = None
        if use_custom:
            custom = custom_models.open_implementation(
                custom_spec, custom_models.DETECTOR,
                self._custom_context(config, custom_models.DETECTOR,
                                     camera_suffix, log_fn,
                                     min_confidence=float(min_confidence)))
            model_path = custom.label
            if log_fn:
                names = ", ".join(custom.class_names) or "none declared"
                log_fn(f"Using custom detector {custom.label} "
                       f"(classes: {names})")
        else:
            from bambi.ai.models.ultralytics_yolo_detector import UltralyticsYoloDetector
            from bambi.ai.output.yolo_writer import YoloWriter

            detector = UltralyticsYoloDetector(
                model_path=model_path,
                labels=['animal'],
                detection_writer=YoloWriter(),
                min_confidence=min_confidence,
                verbose=False
            )

        pose_of = self._pose_lookup(config, target_folder, images)

        # Perspective frames, or the orthorectified per-frame GeoTIFFs.
        # (core.raster_sources) or the ALFS light-field integrals.
        from .core import raster_sources
        rasters = self._raster_source(
            config, target_folder, camera_suffix,
            config.get("detection_projection", raster_sources.PERSPECTIVE))
        on_geotiffs = rasters is not None
        to_frame = None
        missing_rasters = 0
        outside_frame = 0
        if on_geotiffs:
            if not rasters.frames():
                raise RuntimeError(raster_sources.missing_message(
                    rasters.kind, camera_name, "Detection"))
            to_frame = self._raster_boxes_to_frame(
                config, target_folder, camera_suffix, images, frames_folder)
            if log_fn:
                log_fn(f"Detecting on the {raster_sources.LABELS[rasters.kind]} "
                       f"({len(rasters.frames())} frame(s) have one); boxes "
                       "are stored in the camera frame")

        # Process filtered frames
        detection_results = 0
        processed = 0

        # Rows for the 6.0 store, collected alongside the legacy text output so
        # both paths see exactly the same boxes: the text file and the store
        # are written from one list, and compared afterwards.
        store_rows = []

        # Write detection results
        output_file = os.path.join(detections_folder, "detections.txt")
        with ExitStack() as _stack:
            f = _legacy_text_writer(config, output_file, _stack)
            f.write("# frame x1 y1 x2 y2 confidence class_id\n")
            for position, idx in enumerate(frame_indices):
                # Check for cancellation
                if cancel_check and cancel_check():
                    if log_fn:
                        log_fn("Detection cancelled by user")
                    raise CancelledException("Detection cancelled")

                # Progress counts every frame visited - also the ones
                # skipped (no image, no raster of their own) - so the bar
                # moves evenly whichever imagery the detector looks at.
                if progress_fn and position % 10 == 0:
                    progress_fn(min(
                        int(position / len(frame_indices) * 100), 99))

                image_info = images[idx]
                imagefile = image_info.get("imagefile")
                if not imagefile:
                    continue

                # (image the detector sees, its file, its geotransform)
                views = []
                if on_geotiffs:
                    # The frame's raster(s) - its GeoTIFF, or the tiles of
                    # the ALFS integral it is the central frame of. The
                    # detector sees the raster, and its boxes are brought
                    # into the camera frame below (core.ortho_detection).
                    for raster_path in rasters.paths(idx):
                        raster, transform = rasters.read(raster_path)
                        if raster is not None:
                            views.append((cv2.cvtColor(
                                raster, cv2.COLOR_RGB2BGR), raster_path,
                                transform))
                    if not views:
                        missing_rasters += 1
                        continue
                    if log_fn:
                        log_fn(f"Detecting frame {idx} / {total_frames}: "
                               f"{views[0][1]}")
                else:
                    image_path = os.path.join(frames_folder, imagefile)
                    if log_fn:
                        log_fn(f"Detecting frame {idx} / {total_frames}: {image_path}")

                    if not os.path.exists(image_path):
                        if log_fn:
                            log_fn(f"Warning: Image not found: {image_path}")
                        continue

                    # Load and detect
                    frame = cv2.imread(image_path)
                    if frame is None:
                        continue
                    views.append((frame, image_path, None))

                # one pass per view: the frame, or each raster tile of it
                for frame, image_path, transform in views:
                    # One list of boxes whichever detector ran: x1 y1 x2 y2,
                    # confidence, class - in pixels of the image it was given.
                    if custom is not None:
                        found = [
                            (det["x1"], det["y1"], det["x2"], det["y2"],
                             det["confidence"],
                             # one token, as the text file is space separated
                             "_".join(str(det["class_name"]).split()) or "0")
                            for det in custom.detect(frame, custom_models.Frame(
                                index=idx, path=image_path,
                                camera=_modality_name(camera_suffix),
                                timestamp=image_info.get("timestamp", "") or "",
                                pose=pose_of(idx)))]
                    else:
                        found = [
                            (float(box.start_x), float(box.start_y),
                             float(box.end_x), float(box.end_y),
                             float(box.propability), str(box.label))
                            for box in detector.detect_frame(idx, frame)]

                    if on_geotiffs and found:
                        in_frame = to_frame(idx, transform,
                                            [det[:4] for det in found])
                        kept = []
                        for det, box in zip(found, in_frame):
                            if box is None:
                                outside_frame += 1
                                continue
                            kept.append(box + det[4:])
                        found = kept

                    for x1, y1, x2, y2, confidence, source_class in found:
                        detection_results += 1
                        f.write(f"{idx} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                                f"{confidence:.4f} {source_class}\n")
                        store_rows.append({
                            "frame": idx,
                            "x1": round(float(x1), 2),
                            "y1": round(float(y1), 2),
                            "x2": round(float(x2), 2),
                            "y2": round(float(y2), 2),
                            "confidence": round(float(confidence), 4),
                            "source_class": source_class,
                        })

                processed += 1

        if custom is not None:
            custom.close()
        if on_geotiffs and log_fn:
            if missing_rasters:
                why = (" - ALFS integrals exist for the central frames "
                       "of sampling mode only"
                       if rasters.kind == raster_sources.ALFS else
                       " - export them to include them")
                log_fn(f"{missing_rasters} selected frame(s) have no raster "
                       f"of their own and were skipped{why}")
            if outside_frame:
                log_fn(f"{outside_frame} box(es) could not be placed in "
                       "their camera frame (outside the DEM or the frame) "
                       "and were dropped")

        # Mirror the detections into the 6.0 store. Only this producer's rows
        # are replaced, so manual labels and TRex imports survive a re-run.
        from .core import detection_store

        detection_store.record_detections(
            target_folder, camera_suffix, store_rows,
            kind=detection_store.DETECTOR,
            model=os.path.basename(model_path or ""),
            log_fn=log_fn)

        mismatch = detection_store.compare_with_legacy_text(
            target_folder, camera_suffix, output_file)
        if mismatch and log_fn:
            log_fn(f"Warning: store/text mismatch - {mismatch}")

        _record_stage(config, "detection", camera_suffix,
                      row_count=detection_results, log_fn=log_fn)

        if log_fn:
            log_fn(f"Detection complete: {detection_results} detections in {processed} frames")

        if progress_fn:
            progress_fn(100)

    @staticmethod
    def _classify_projection_miss(camera, label_coords, input_resolution, mesh_bounds):
        """Explain why a detection's rays failed to intersect the DEM mesh.

        Re-creates the same rays ``pixel_to_world_coord`` casts (camera looks
        along -Z, NDC scaled by ``tan(fovy/2)``) and tests them against the
        mesh's mean-height plane.

        :param camera: alfspy ``Camera`` used for the failed projection
        :param label_coords: flat ``[x1, y1, x2, y1, ...]`` pixel corner list
        :param input_resolution: ``Resolution`` the pixel coords refer to
        :param mesh_bounds: ``(x0, x1, y0, y1, z_mean)`` of the mesh
        :return: Tuple of (reason key, ground range in metres or ``None``)
        """
        import numpy as np

        x0, x1, y0, y1, z_mean = mesh_bounds
        width, height = input_resolution.width, input_resolution.height

        rot = np.asarray(camera.transform.rotation.matrix33, dtype=float)
        pos = np.asarray(camera.transform.position, dtype=float)
        tan_fov_y = np.tan(np.deg2rad(camera.fovy) / 2.0)

        corners = list(zip(label_coords[0::2], label_coords[1::2]))
        saw_up = False
        best_range = None
        for px, py in corners:
            ndc_x = (2.0 * float(px) / width) - 1.0
            ndc_y = 1.0 - (2.0 * float(py) / height)
            direction = rot @ np.array([
                ndc_x * camera.aspect_ratio * tan_fov_y,
                ndc_y * tan_fov_y,
                -1.0,
            ])
            if direction[2] >= -1e-9:
                # Ray is level or rising - it can never reach the terrain.
                saw_up = True
                continue
            t = (z_mean - pos[2]) / direction[2]
            gx = pos[0] + t * direction[0]
            gy = pos[1] + t * direction[1]
            ground_range = float(np.hypot(gx - pos[0], gy - pos[1]))
            if x0 <= gx <= x1 and y0 <= gy <= y1:
                # Lands inside the footprint: grazing angle, occlusion or a
                # gap between the flat reference plane and the real surface.
                return "other", ground_range
            if best_range is None or ground_range < best_range:
                best_range = ground_range

        if best_range is not None:
            return "beyond_mesh", best_range
        return ("above_horizon", None) if saw_up else ("other", None)

    @staticmethod
    def _apply_render_selection(config, log_fn=None):
        """Export the project's alfspy engine and ray caster.

        alfspy reads ``$ALFS_ENGINE`` and ``$ALFS_RAYCASTER`` on every
        ``make_context`` / ``create_raycaster`` call rather than once at
        import, so this only has to run before the first render of a step -
        not before alfspy is imported. Every step that renders or casts rays
        calls it, because a step run on its own must not inherit whatever the
        previous one happened to leave in the environment.
        """
        from .core import alfs_runtime

        return alfs_runtime.apply_selection(config, log_fn=log_fn)

    @staticmethod
    def _headings_to_the_map(poses_path, config, log_fn=None) -> None:
        """After an extraction: give every pose the angle between the map's
        north and true north where it was taken, so that its heading -
        measured from true north - is used as what it is (core.grid_north).

        Off with ``correct_grid_convergence`` unticked: the headings are
        then used as bearings on the map, as up to 9.0.
        """
        from .core import grid_north

        if not config.get("correct_grid_convergence", True):
            if log_fn:
                log_fn("Headings are used as bearings on the map (grid "
                       "convergence not taken into account).")
            return
        epsg = config.get("target_epsg", 32633)
        try:
            angle = grid_north.record(poses_path, epsg)
        except Exception as exc:  # noqa: BLE001 - the poses stay as they are
            if log_fn:
                log_fn(f"Warning: the grid convergence could not be worked "
                       f"out ({exc}); headings are used as bearings on the "
                       "map.")
            return
        if log_fn is None:
            return
        if angle is None:
            log_fn("The frames carry no geographic position: headings are "
                   "used as bearings on the map.")
            return
        log_fn(f"{grid_north.describe(angle, epsg)}; the headings are "
               "turned accordingly.")
        z = (config.get("rotation") or {}).get("z", 0.0)
        hint = grid_north.correction_hint(z, angle)
        if hint:
            log_fn(hint)

    @staticmethod
    def _say_if_headings_are_true_north(poses, config, log_fn=None) -> None:
        """One line in the log for poses extracted before headings were
        turned to the map's north."""
        from .core import grid_north

        if log_fn is None:
            return
        note = grid_north.note_for_older_poses(
            poses, config.get("target_epsg", 32633))
        if note:
            log_fn(note)

    @staticmethod
    def _say_if_the_mesh_is_shifted(dem_json, log_fn=None) -> None:
        """One line in the log for an elevation mesh made before its
        heights were put at the cell centres (core.dem_mesh)."""
        from .core import dem_mesh

        note = dem_mesh.stale_note(dem_json)
        if note and log_fn:
            log_fn(note)

    def run_georeference(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Geo-reference detections using DEM.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        self._apply_render_selection(config, log_fn)
        import numpy as np

        from trimesh import Trimesh

        from alfspy.core.rendering import Resolution
        from alfspy.render.render import read_gltf, process_render_data, release_all
        from bambi.util.projection_util import label_to_world_coordinates

        # Camera selection for dual-input mode
        camera = config.get("georeference_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        target_folder = config["target_folder"]
        dem_path = config["dem_path"]

        # Set frames folder based on camera selection
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        if log_fn:
            log_fn(f"Loading DEM and {camera_name} poses data...")

        # Load DEM metadata
        dem_json_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
        with open(dem_json_path, 'r') as f:
            dem_json = json.load(f)
        self._say_if_the_mesh_is_shifted(dem_json, log_fn)

        x_offset = dem_json["origin"][0]
        y_offset = dem_json["origin"][1]
        z_offset = dem_json["origin"][2]

        # Detect a common DJI DEM export issue: geographic (degree) coordinates mislabeled
        # as a UTM projected CRS.  When the mesh was built from such a file the origin is
        # in degrees (< 180) instead of UTM metres (> 1000), and mesh vertices are also in
        # degree units - ray casting from UTM camera positions will never intersect the mesh.
        if abs(x_offset) <= 180 and abs(y_offset) <= 90:
            raise RuntimeError(
                "DEM metadata 'origin' appears to be in WGS84 geographic coordinates "
                f"(origin=[{x_offset:.5f}, {y_offset:.5f}, {z_offset:.3f}]) rather than "
                "projected UTM metres.\n\n"
                "This typically means the DEM GeoTIFF was exported by DJI drone software "
                "with geographic (degree) coordinates but incorrectly tagged as a UTM CRS.\n\n"
                "To fix:\n"
                "  1. Delete the existing DEM mesh files (.glb / .json) in the project folder.\n"
                "  2. Set the correct target EPSG in the plugin Parameters tab.\n"
                "  3. Re-run 'Load/Generate DEM' - the plugin now auto-detects WGS84 source "
                "DEMs and reprojects them to UTM before building the mesh.\n"
                "  4. Re-run 'Extract RGB/Thermal Frames' so camera positions are re-computed "
                "relative to the corrected DEM origin.\n"
                "  5. Re-run 'Generate Flight Route' and 'Geo-Reference Detections'."
            )

        # Load poses for selected camera
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        with open(poses_file, 'r') as f:
            poses = json.load(f)
        self._say_if_headings_are_true_north(poses, config, log_fn)

        # Get input resolution from first extracted frame
        input_resolution = None
        first_image = poses["images"][0]
        first_image_file = first_image.get("imagefile", "")
        if first_image_file:
            first_image_path = os.path.join(frames_folder, first_image_file)
            if os.path.exists(first_image_path):
                import cv2
                img = cv2.imread(first_image_path)
                if img is not None:
                    input_resolution = Resolution(img.shape[1], img.shape[0])
                    if log_fn:
                        log_fn(f"Input resolution from frame: {img.shape[1]}x{img.shape[0]}")

        # Fallback to config or default
        if input_resolution is None:
            res_width = config.get("input_resolution_width", 640)
            res_height = config.get("input_resolution_height", 512)
            input_resolution = Resolution(res_width, res_height)
            if log_fn:
                log_fn(f"Using configured resolution: {res_width}x{res_height}")

        # Detections come from the store: its rows carry a detection_id, so the
        # results are keyed on it instead of relying on two files staying in
        # step. A detections.txt that never went through the 6.0 detection
        # stage is adopted first, which is the one place the text is still
        # read - and it reads it into the store rather than into this step.
        from .core import detection_store, store as _store_module, track_store

        detection_store.adopt_legacy_detections(
            target_folder, camera_suffix, log_fn=log_fn)
        self._require_store(target_folder, _store_module.DETECTIONS,
                            camera_suffix, "Detect Animals")

        detections = [{
            "detection_id": row["detection_id"],
            "frame": row["frame"],
            "x1": row["x1"], "y1": row["y1"],
            "x2": row["x2"], "y2": row["y2"],
            "confidence": row["confidence"],
            "class_id": _store_class_id(row),
        } for row in track_store.load_detections(target_folder, camera_suffix)]

        if not detections:
            raise RuntimeError(
                "No detections to geo-reference. Run 'Detect Animals' first.")

        if log_fn:
            log_fn(f"Loaded {len(detections)} detections to geo-reference")

        if progress_fn:
            progress_fn(10)

        # Create output folder (camera-specific)
        georef_folder = os.path.join(target_folder, f"georeferenced_{camera_suffix}")
        os.makedirs(georef_folder, exist_ok=True)

        # Load DEM mesh
        if log_fn:
            log_fn("Loading DEM mesh...")

        ctx = None
        mesh_data = None
        texture_data = None
        tri_mesh = None

        try:
            mesh_data, texture_data = read_gltf(dem_path)
            tri_mesh = Trimesh(vertices=mesh_data.vertices, faces=mesh_data.indices)
            n_faces = len(tri_mesh.faces)
            if n_faces > 20_000_000:
                if log_fn:
                    log_fn(
                        f"Warning: DEM mesh has {n_faces:,} triangles. "
                        f"Ray casting may fail with an out-of-memory error. "
                        f"Delete the .glb/.json and regenerate the DEM with a higher "
                        f"simplification factor (recommended: 4 or more) to reduce mesh size."
                    )
            mesh_data, texture_data = process_render_data(mesh_data, texture_data)

            if progress_fn:
                progress_fn(30)

            # Process each detection
            georeferenced = []
            # Detections that could not be placed, with the reason: these become
            # georef_failures rows so nothing goes missing silently.
            georef_failures = []
            total_dets = len(detections)

            # Diagnostics for detections whose rays never reach the DEM.  Without
            # this the step just reports a smaller number with no explanation.
            miss_stats = {"above_horizon": 0, "beyond_mesh": 0, "other": 0,
                          "no_pose": 0}
            miss_ranges = []
            _mv = np.asarray(tri_mesh.vertices)
            _mesh_x0, _mesh_x1 = float(_mv[:, 0].min()), float(_mv[:, 0].max())
            _mesh_y0, _mesh_y1 = float(_mv[:, 1].min()), float(_mv[:, 1].max())
            _mesh_z = float(_mv[:, 2].mean())

            for idx, det in enumerate(detections):
                # Check for cancellation
                if cancel_check and cancel_check():
                    if log_fn:
                        log_fn("Geo-referencing cancelled by user")
                    raise CancelledException("Geo-referencing cancelled")

                frame_idx = det["frame"]

                if frame_idx >= len(poses["images"]):
                    miss_stats["no_pose"] += 1
                    georef_failures.append(
                        {"detection_id": det.get("detection_id"),
                         "reason": "no_pose"})
                    continue

                # Get frame-specific correction factors
                correction = self.get_correction_for_frame(frame_idx, config)
                translation = correction["translation"]
                rotation = correction["rotation"]

                image_metadata = poses["images"][frame_idx]

                # Get camera for this frame - build_camera owns the rotation
                # convention, which depends on the installed alfspy version.
                from .core.camera_pose import build_camera
                aspect_ratio = input_resolution.width / input_resolution.height
                camera = build_camera(image_metadata, translation, rotation,
                                      aspect_ratio=aspect_ratio)

                # Project bounding box corners
                x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                label_coords = [x1, y1, x2, y1, x2, y2, x1, y2]

                try:
                    world_coords = label_to_world_coordinates(
                        label_coords, input_resolution, tri_mesh, camera
                    )

                    if len(world_coords) > 0:
                        xx = world_coords[:, 0] + x_offset
                        yy = world_coords[:, 1] + y_offset
                        zz = world_coords[:, 2] + z_offset

                        georeferenced.append({
                            "detection_id": det.get("detection_id"),
                            "frame": frame_idx,
                            "x1": min(xx), "y1": min(yy), "z1": min(zz),
                            "x2": max(xx), "y2": max(yy), "z2": max(zz),
                            "confidence": det["confidence"],
                            "class_id": det["class_id"]
                        })
                    else:
                        reason, ground_range = self._classify_projection_miss(
                            camera, label_coords, input_resolution,
                            (_mesh_x0, _mesh_x1, _mesh_y0, _mesh_y1, _mesh_z),
                        )
                        miss_stats[reason] += 1
                        georef_failures.append(
                            {"detection_id": det.get("detection_id"),
                             "reason": reason})
                        if ground_range is not None:
                            miss_ranges.append(ground_range)
                except Exception as e:
                    if log_fn:
                        log_fn(f"Warning: Could not geo-reference detection at frame {frame_idx}: {e}")
                    georef_failures.append(
                        {"detection_id": det.get("detection_id"),
                         "reason": "projection_error"})
                    continue

                if progress_fn and idx % 50 == 0:
                    progress = 30 + int((idx / total_dets) * 60)
                    progress_fn(min(progress, 95))
                if log_fn and total_dets >= 10 and (idx + 1) % max(1, total_dets // 10) == 0:
                    log_fn(f"Geo-referenced {idx + 1} / {total_dets} detections "
                           f"({len(georeferenced)} placed, up to frame {frame_idx})")

        finally:
            if ctx:
                release_all(ctx)
            if mesh_data is not None:
                del mesh_data
            if texture_data is not None:
                del texture_data
            if tri_mesh is not None:
                del tri_mesh

        # Write georeferenced results
        output_file = os.path.join(georef_folder, "georeferenced.txt")

        with ExitStack() as _stack:
            f = _legacy_text_writer(config, output_file, _stack)
            f.write("# idx frame min_x min_y min_z max_x max_y max_z confidence class_id\n")
            for idx, det in enumerate(georeferenced):
                f.write(f"{idx} {det['frame']} {det['x1']:.6f} {det['y1']:.6f} {det['z1']:.6f} "
                        f"{det['x2']:.6f} {det['y2']:.6f} {det['z2']:.6f} "
                        f"{det['confidence']:.4f} {det['class_id']}\n")

        # Mirror into the store, keyed on detection_id. A detection that could
        # not be placed is recorded as a failure rather than dropped, so every
        # detection stays accounted for.
        if any(det.get("detection_id") for det in detections):
            track_store.record_georeference(
                target_folder, camera_suffix,
                [{"detection_id": row["detection_id"],
                  "gx1": row["x1"], "gy1": row["y1"], "gz1": row["z1"],
                  "gx2": row["x2"], "gy2": row["y2"], "gz2": row["z2"]}
                 for row in georeferenced if row.get("detection_id")],
                [row for row in georef_failures if row.get("detection_id")],
                log_fn=log_fn)
            report = track_store.accounting(target_folder, camera_suffix)
            if report["unaccounted"] and log_fn:
                log_fn(f"Warning: {len(report['unaccounted'])} detection(s) "
                       "neither geo-referenced nor recorded as failures")

        _record_stage(config, "georeference", camera_suffix,
                      row_count=len(georeferenced), log_fn=log_fn)

        if log_fn:
            log_fn(f"Geo-referencing complete: {len(georeferenced)} detections")
            self._log_projection_miss_summary(
                miss_stats, miss_ranges, len(detections), log_fn)

        if progress_fn:
            progress_fn(100)

    @staticmethod
    def _log_projection_miss_summary(miss_stats, miss_ranges, total_dets, log_fn):
        """Report how many detections could not be placed on the DEM, and why."""
        import numpy as np

        dropped = sum(miss_stats.values())
        if not dropped or not total_dets:
            return

        log_fn(f"{dropped} of {total_dets} detections "
               f"({100.0 * dropped / total_dets:.1f}%) could not be placed on the DEM:")

        if miss_stats["above_horizon"]:
            log_fn(f"  - {miss_stats['above_horizon']} above the horizon - the camera "
                   f"was near-horizontal, so these pixels show sky and can never be "
                   f"geo-referenced.")
        if miss_stats["beyond_mesh"]:
            msg = (f"  - {miss_stats['beyond_mesh']} beyond the DEM edge - the view "
                   f"reached ground that the DEM does not cover.")
            if miss_ranges:
                msg += (f" Ground range: median "
                        f"{float(np.median(miss_ranges)):.0f} m, 90th pct "
                        f"{float(np.percentile(miss_ranges, 90)):.0f} m.")
            log_fn(msg)
            log_fn("    Re-download the DEM with a larger 'Padding' value "
                   "(Parameters tab) to cover the oblique field of view.")
        if miss_stats["other"]:
            log_fn(f"  - {miss_stats['other']} at grazing angles or hidden behind "
                   f"terrain.")
        if miss_stats["no_pose"]:
            log_fn(f"  - {miss_stats['no_pose']} reference frames that have no pose "
                   f"entry (detection ran on more frames than were extracted).")

    def run_trex_import(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Import TRex ``.npz`` tracklets: boxes, tracks and their positions.

        A tracklet becomes a track and each of its frames a box, recorded in
        the store like any other flight's: the boxes under their own source,
        in the pixel space of the extracted frames (labels made on the raw
        video are undistorted first); one track per tracklet; and the
        positions by the Geo-Reference step itself, which places every box
        of the camera.

        Up to 9.0 the import projected the boxes itself and wrote the
        positions only to ``georeferenced.txt`` and ``tracks.csv``. Nothing
        reads those since 6.0, so imported tracklets had no position: they
        could not be added to the map and counted for no analysis. The boxes
        were stored as TRex gave them - on the raw video - where every reader
        expects the extracted frame.
        """
        from .core import detection_store, poses as poses_core, trex_tracklets

        camera = config.get("tracking_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"
        already_undistorted = config.get("trex_already_undistorted", False)
        npz_dir = config.get("trex_npz_dir", "")
        target_folder = config["target_folder"]

        # ---- Step 1: read the tracklets ---------------------------------
        if log_fn:
            log_fn(f"Reading TRex tracklets from: {npz_dir}")
        detections, raw_size = trex_tracklets.read_tracklets(npz_dir, log_fn)
        if log_fn:
            log_fn(f"Total: {len(detections)} detections, raw video size: {raw_size}")

        # TRex numbers frames as the video does, and its number is used as
        # the index into the poses. That only holds when the extraction kept
        # the duplicated (frozen) frames - dropping them moves every later
        # frame up, so each box would land on a later pose (core.poses).
        if camera_suffix == "t":
            if poses_core.flag_setting(target_folder, "t") is False:
                if log_fn:
                    log_fn(
                        "WARNING: the thermal frames were extracted with "
                        "duplicated (frozen) frames dropped, so the frame "
                        "numbers of the poses do not match the video's from "
                        "the first frozen frame on - TRex boxes after it are "
                        "placed with the wrong pose. Re-extract with 'Keep "
                        "duplicated thermal frames' ticked (Configuration → "
                        "Extraction), without skip or sampling, and import "
                        "again.")
        frozen = poses_core.flagged(target_folder, camera_suffix)
        if frozen:
            n_all = len(detections)
            detections = [d for d in detections if d["frame"] not in frozen]
            if log_fn and n_all != len(detections):
                log_fn(f"Left out {n_all - len(detections)} TRex box(es) on "
                       "duplicated (frozen thermal) frames")
        if not detections:
            raise RuntimeError(
                "The TRex tracklets hold no box to import - no pose point on "
                "any frame that was extracted.")

        if progress_fn:
            progress_fn(10)

        # ---- Step 2: into the pixel space of the extracted frames --------
        # TRex boxes made on the raw video are in another pixel space than
        # the frames the poses were built for: the extraction undistorts,
        # and crops square unless the aspect ratio is preserved.
        extraction_size = self._extracted_frame_size(
            target_folder, camera_suffix)
        if extraction_size is not None and log_fn:
            log_fn(f"Extracted-frame resolution: {extraction_size[0]}x{extraction_size[1]}")

        undistorter = None
        if not already_undistorted:
            if raw_size is None or raw_size == (0, 0):
                raise ValueError(
                    "Raw video size unknown - cannot undistort.  "
                    "Ensure the .npz files contain a 'video_size' field, or enable "
                    "'Labels already in undistorted frame space'."
                )
            calibration = self._calibration_for(config, camera, camera_name)
            frame_size = trex_tracklets.frame_size_for(
                raw_size, extraction_size,
                config.get("preserve_aspect_ratio", False))
            undistorter = trex_tracklets.Undistorter(
                calibration["mtx"], calibration["dist"], raw_size, frame_size)
            if log_fn:
                log_fn(f"Undistorter ready: {raw_size} → {frame_size}")
        else:
            frame_size = extraction_size
            if frame_size is None:
                raise ValueError(
                    "Could not determine the extracted-frame resolution from frames or mask.  "
                    "Ensure frame extraction has been completed (frames_{suffix}/ or mask present)."
                )
            if log_fn:
                log_fn(f"Input resolution from extracted frames: {frame_size[0]}x{frame_size[1]}")
        in_frames = trex_tracklets.to_frames(detections, undistorter)

        if progress_fn:
            progress_fn(20)

        # ---- Step 3: boxes and tracks into the store ----------------------
        # Under this producer's own source, so a later detector run cannot
        # silently discard the imported tracklets.
        detection_store.record_detections(
            target_folder, camera_suffix,
            [{"frame": d["frame"],
              "x1": round(d["x1"], 2), "y1": round(d["y1"], 2),
              "x2": round(d["x2"], 2), "y2": round(d["y2"], 2),
              "confidence": round(d["confidence"], 4),
              "source_class": str(d["class_id"])} for d in in_frames],
            kind=detection_store.TREX, log_fn=log_fn)
        detection_ids = self._record_trex_tracks(
            target_folder, camera_suffix, in_frames, log_fn)
        _record_stage(config, "detection", camera_suffix,
                      row_count=len(in_frames), log_fn=log_fn)

        self._write_trex_text_outputs(
            config, camera_suffix, detections, in_frames, log_fn)

        if progress_fn:
            progress_fn(30)

        # ---- Step 4: positions ---------------------------------------------
        # By the step that places every other box - one projection, one
        # record of what could not be placed and why.
        def placing(percent):
            if progress_fn:
                progress_fn(30 + int(percent * 0.65))

        self.run_georeference(
            dict(config, georeference_camera=camera,
                 input_resolution_width=frame_size[0],
                 input_resolution_height=frame_size[1]),
            placing, log_fn, cancel_check)

        # Last: the tracklets are the tracks of these boxes whatever their
        # positions, so placing them does not leave the tracking out of date.
        _record_stage(config, "tracking", camera_suffix,
                      row_count=len({d["track_id"] for d in in_frames}),
                      log_fn=log_fn)

        self._write_trex_geo_tracks(
            config, camera_suffix, in_frames, detection_ids, log_fn)

        if progress_fn:
            progress_fn(100)

    def run_custom_import(self, config: Dict[str, Any], progress_fn=None,
                          log_fn=None, cancel_check=None):
        """Import detections - or whole tracks - made by another tool,
        read by the user's own importer (core.custom_models, kind
        "importer"): what the TRex import does for TRex, for any format.

        The boxes are recorded under a source of their own, in the pixel
        space of the extracted frames (boxes given on the raw video are
        undistorted first); with track ids on them, the tracks as a run of
        their own, which becomes the flight's active one; and the positions
        by the Geo-Reference step itself.
        """
        from .core import (custom_models, detection_store,
                           poses as poses_core, track_store, trex_tracklets)

        camera = config.get("tracking_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"
        target_folder = config["target_folder"]
        source = (config.get("custom_import_source") or "").strip()
        spec = (config.get("custom_implementations") or {}).get("importer")
        if not spec or not (spec.get("path") or "").strip():
            raise ValueError(
                "No importer is chosen. Select the .py file with your "
                "importer under Configuration - Tracking - Custom import.")
        if source and not os.path.exists(source):
            raise FileNotFoundError(
                f"The file or folder to import does not exist: {source}")

        images = poses_core.load_images(target_folder, camera_suffix)
        if not images:
            raise RuntimeError(
                f"No {camera_name} frames have been extracted. Run "
                "'Extract Frames' for this camera first - imported boxes "
                "are placed with the frames' poses.")
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")
        pose_of = self._pose_lookup(config, target_folder, images)
        frames = [custom_models.Frame(
            index=i,
            path=os.path.join(frames_folder, img.get("imagefile") or ""),
            camera=_modality_name(camera_suffix),
            timestamp=img.get("timestamp", "") or "",
            duplicated=bool(img.get("duplicated")),
            pose=pose_of(i))
            for i, img in enumerate(images)]

        # ---- Step 1: the user's code reads what the other tool wrote ----
        def reading(fraction):
            if progress_fn:
                progress_fn(int(15 * fraction))

        importer = custom_models.open_implementation(
            dict(spec, source=custom_models.SOURCE), custom_models.IMPORTER,
            self._custom_context(config, custom_models.IMPORTER,
                                 camera_suffix, log_fn, progress=reading))
        try:
            if log_fn:
                origin = f" from: {source}" if source else ""
                log_fn(f"Importing with {importer.label}{origin}")
            found = importer.import_rows(source, frames)
        finally:
            importer.close()
        rows = found["rows"]
        if log_fn:
            log_fn(f"Read {len(rows)} box(es)")
            if found["left_out"]:
                log_fn(f"Left out {found['left_out']} box(es) on frames "
                       f"beyond the {len(frames)} that were extracted")
            if found["empty"]:
                log_fn(f"Left out {found['empty']} box(es) without area")
        frozen = poses_core.flagged(target_folder, camera_suffix)
        if frozen:
            n_all = len(rows)
            rows = [row for row in rows if row["frame"] not in frozen]
            if log_fn and n_all != len(rows):
                log_fn(f"Left out {n_all - len(rows)} box(es) on "
                       "duplicated (frozen thermal) frames")
        if not rows:
            raise RuntimeError(
                "The importer returned no box to import - none at all, or "
                "none on a frame that was extracted.")
        if cancel_check and cancel_check():
            raise CancelledException("Import cancelled")
        if progress_fn:
            progress_fn(15)

        # ---- Step 2: into the pixel space of the extracted frames --------
        extraction_size = self._extracted_frame_size(
            target_folder, camera_suffix)
        if importer.import_space == custom_models.IMPORT_RAW:
            raw_size = found["raw_size"]
            if raw_size is None:
                raise ValueError(
                    f"{importer.label} gives its boxes on the raw video "
                    "(space 'raw') but did not say how large that is. "
                    "Return {'detections': rows, 'raw_size': (width, "
                    "height)} from run().")
            calibration = self._calibration_for(config, camera, camera_name)
            frame_size = trex_tracklets.frame_size_for(
                raw_size, extraction_size,
                config.get("preserve_aspect_ratio", False))
            undistorter = trex_tracklets.Undistorter(
                calibration["mtx"], calibration["dist"], raw_size, frame_size)
            if log_fn:
                log_fn(f"Undistorting the boxes: {raw_size} -> {frame_size}")
            rows = trex_tracklets.to_frames(rows, undistorter)
        else:
            frame_size = extraction_size
            if frame_size is None:
                raise ValueError(
                    "Could not determine the extracted-frame resolution "
                    "from frames or mask. Ensure frame extraction has been "
                    "completed.")
        if progress_fn:
            progress_fn(20)

        # ---- Step 3: boxes and tracks into the store ----------------------
        self._map_imported_classes(
            target_folder, importer.label, {row["class"] for row in rows},
            log_fn)
        detection_store.record_detections(
            target_folder, camera_suffix,
            [{"frame": row["frame"],
              "x1": round(row["x1"], 2), "y1": round(row["y1"], 2),
              "x2": round(row["x2"], 2), "y2": round(row["y2"], 2),
              "confidence": round(row["confidence"], 4),
              "source_class": row["class"]} for row in rows],
            kind=detection_store.IMPORT, model=importer.label, log_fn=log_fn)
        _record_stage(config, "detection", camera_suffix,
                      row_count=len(rows), log_fn=log_fn)

        ids = detection_store.detection_ids(
            target_folder, camera_suffix, detection_store.IMPORT)
        if len(ids) != len(rows):
            raise RuntimeError(
                f"The store holds {len(ids)} imported detection(s), the "
                f"import produced {len(rows)} - the tracks cannot be "
                "recorded.")
        members = [{"track_id": row["track_id"], "detection_id": detection_id}
                   for row, detection_id in zip(rows, ids)
                   if row["track_id"] is not None]
        if members:
            track_store.record_tracks(
                target_folder, camera_suffix, members,
                kind=detection_store.IMPORT, tracker=importer.label,
                log_fn=log_fn)
        elif log_fn:
            log_fn("The boxes carry no track ids: only detections were "
                   "imported. Run 'Track Animals' to track them.")
        if progress_fn:
            progress_fn(30)

        # ---- Step 4: positions ---------------------------------------------
        def placing(percent):
            if progress_fn:
                progress_fn(30 + int(percent * 0.7))

        self.run_georeference(
            dict(config, georeference_camera=camera,
                 input_resolution_width=frame_size[0],
                 input_resolution_height=frame_size[1]),
            placing, log_fn, cancel_check)

        if members:
            # Last, as for TRex: the imported tracks are the tracks of
            # these boxes whatever their positions.
            _record_stage(config, "tracking", camera_suffix,
                          row_count=len({m["track_id"] for m in members}),
                          log_fn=log_fn)
        if progress_fn:
            progress_fn(100)

    @staticmethod
    def _map_imported_classes(target_folder: str, model: str, names,
                              log_fn=None) -> None:
        """Connect an importer's class names to the project's species
        where a species has that very name (whatever its case) and the
        class is not mapped yet - "roe deer" need not be mapped by hand.
        Anything else stays ``animal`` until it is mapped in the class
        mapping."""
        from .core import detection_store, store

        project = store.open_store(
            store.project_path(target_folder), store.PROJECT)
        try:
            with store.transaction(project):
                source_id = detection_store.ensure_source(
                    project, detection_store.IMPORT, model)
                species = {str(row["name"]).strip().lower():
                           int(row["species_id"]) for row in project.execute(
                               "SELECT species_id, name FROM species")}
                mapped = {str(row["source_class"]) for row in project.execute(
                    "SELECT source_class FROM class_mapping "
                    "WHERE source_id = ?", (source_id,))}
                added = []
                for name in sorted(names):
                    key = str(name).strip().lower()
                    if name in mapped or key not in species:
                        continue
                    project.execute(
                        "INSERT INTO class_mapping (source_id, source_class, "
                        "species_id) VALUES (?, ?, ?)",
                        (source_id, str(name), species[key]))
                    added.append(str(name))
        finally:
            project.close()
        if added and log_fn:
            names = ", ".join(added)
            log_fn(f"Classes that are species of the project by name: {names}")

    @staticmethod
    def _extracted_frame_size(target_folder: str, camera_suffix: str):
        """``(width, height)`` of the camera's extracted frames: read off a
        frame, else off the undistortion mask (it has the frames' size);
        ``None`` when neither is there."""
        from .core import poses as poses_core

        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")
        if os.path.isdir(frames_folder):
            for name in sorted(os.listdir(frames_folder)):
                if name.lower().endswith(
                        (".jpg", ".jpeg", ".png", ".tif", ".tiff")):
                    size = poses_core.image_size(
                        os.path.join(frames_folder, name))
                    if size is not None:
                        return size

        candidates = []
        try:
            with open(os.path.join(target_folder,
                                   f"poses_{camera_suffix}.json"), "r",
                      encoding="utf-8") as f:
                candidates.append(json.load(f).get("mask"))
        except (OSError, ValueError):
            pass   # no poses file, or not one that names a mask
        candidates += [f"mask_{camera_suffix.upper()}.png", "mask.png"]
        for name in candidates:
            if not name:
                continue
            path = name if os.path.isabs(name) else os.path.join(
                target_folder, name)
            size = poses_core.image_size(path)
            if size is not None:
                return size
        return None

    @staticmethod
    def _calibration_for(config: Dict[str, Any], camera: str,
                         camera_name: str) -> dict:
        """The calibration of *camera*: the preset's data, else the file."""
        if camera == "T":
            data = config.get("thermal_calibration_data") or config.get("thermal_photo_calibration_data")
            path = config.get("thermal_calibration_path") or config.get("thermal_photo_calibration_path", "")
        else:
            data = config.get("rgb_calibration_data") or config.get("rgb_photo_calibration_data")
            path = config.get("rgb_calibration_path") or config.get("rgb_photo_calibration_path", "")
        if data is not None:
            return data
        if not path or not os.path.isfile(path):
            raise ValueError(
                f"No {camera_name} calibration provided.  "
                "Select a preset or specify a calibration file path in the Input tab."
            )
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _record_trex_tracks(target_folder: str, camera_suffix: str,
                            detections: List[dict], log_fn=None) -> List[int]:
        """Group imported TRex detections into a ``kind='trex'`` track run.

        The tracklet id travels on each detection, so membership is read
        straight off the import - nothing is matched back by coordinates.
        The rows were written to the store in this order, under the TRex
        source: its ids, in the order they were handed out, are these
        detections'. (Every detection of the camera used to be counted here,
        so beside a detector run or hand labels no track was recorded.)

        Returns the detection ids, in the order of *detections*.
        """
        from .core import detection_store, track_store

        if not detections:
            return []
        ids = detection_store.detection_ids(
            target_folder, camera_suffix, detection_store.TREX)
        if len(ids) != len(detections):
            raise RuntimeError(
                f"The store holds {len(ids)} TRex detection(s), the import "
                f"produced {len(detections)} - the tracks cannot be recorded.")

        track_store.record_tracks(
            target_folder, camera_suffix,
            [{"track_id": source["track_id"], "detection_id": detection_id}
             for source, detection_id in zip(detections, ids)],
            kind="trex", tracker="TRex tracklet import", log_fn=log_fn)
        return ids

    @staticmethod
    def _write_trex_text_outputs(config: Dict[str, Any], camera_suffix: str,
                                 as_given: List[dict], in_frames: List[dict],
                                 log_fn=None) -> None:
        """The import's legacy text files (while that switch is on).

        ``detections.txt`` and ``tracks_pixel_undistorted.csv`` are in the
        pixel space of the extracted frames, like the store;
        ``tracks_pixel.csv`` keeps the boxes as TRex gave them.
        """
        if not config.get("write_legacy_text_outputs", True):
            return
        target_folder = config["target_folder"]

        det_folder = os.path.join(target_folder, f"detections_{camera_suffix}")
        os.makedirs(det_folder, exist_ok=True)
        with open(os.path.join(det_folder, "detections.txt"), "w",
                  encoding="utf-8") as f:
            f.write("# frame x1 y1 x2 y2 confidence class_id\n")
            for d in in_frames:
                f.write(f"{d['frame']} {d['x1']:.2f} {d['y1']:.2f} {d['x2']:.2f} {d['y2']:.2f} "
                        f"{d['confidence']:.4f} {d['class_id']}\n")

        pixel_folder = os.path.join(
            target_folder, f"tracks_pixel_{camera_suffix}")
        os.makedirs(pixel_folder, exist_ok=True)
        for name, rows in (("tracks_pixel.csv", as_given),
                           ("tracks_pixel_undistorted.csv", in_frames)):
            with open(os.path.join(pixel_folder, name), "w",
                      encoding="utf-8") as f:
                for d in rows:
                    f.write(f"{d['frame']:08d},{d['track_id']},{d['x1']:.6f},{d['y1']:.6f},"
                            f"{d['x2']:.6f},{d['y2']:.6f},{d['confidence']:.6f},{d['class_id']},0\n")
        if log_fn:
            log_fn(f"Wrote detections.txt and the pixel-space tracks "
                   f"({len(in_frames)} rows)")

    @staticmethod
    def _write_trex_geo_tracks(config: Dict[str, Any], camera_suffix: str,
                               detections: List[dict],
                               detection_ids: List[int], log_fn=None) -> None:
        """The legacy ``tracks.csv`` - the tracklets' boxes on the ground -
        from what the store now holds (while that switch is on)."""
        if not config.get("write_legacy_text_outputs", True):
            return
        from .core import track_store

        target_folder = config["target_folder"]
        placed = {row["detection_id"]: row for row in
                  track_store.load_georeferenced(target_folder, camera_suffix)}
        tracks_folder = os.path.join(target_folder, f"tracks_{camera_suffix}")
        os.makedirs(tracks_folder, exist_ok=True)
        written = 0
        with open(os.path.join(tracks_folder, "tracks.csv"), "w",
                  encoding="utf-8") as f:
            for d, detection_id in zip(detections, detection_ids):
                row = placed.get(detection_id)
                if row is None:
                    continue
                f.write(f"{d['frame']:08d},{d['track_id']},"
                        f"{row['gx1']:.6f},{row['gy1']:.6f},{row['gz1']:.6f},"
                        f"{row['gx2']:.6f},{row['gy2']:.6f},{row['gz2']:.6f},"
                        f"{d['confidence']:.6f},{d['class_id']},0\n")
                written += 1
        if log_fn:
            log_fn(f"Wrote tracks.csv ({written} rows)")

    def run_calculate_fov(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Calculate and save Field of View (FoV) polygons for each frame.

        This geo-references the image corners for each frame to create a polygon
        showing the camera's field of view on the ground.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        self._apply_render_selection(config, log_fn)
        import cv2

        from trimesh import Trimesh

        from alfspy.core.rendering import Resolution
        from alfspy.render.render import read_gltf, process_render_data, release_all

        camera = config.get("fov_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        target_folder = config["target_folder"]
        dem_path = config["dem_path"]

        # FoV mask options
        use_fov_mask = config.get("use_fov_mask", False)
        mask_path = config.get("fov_mask_path", "")
        mask_simplify_epsilon = config.get("mask_simplify_epsilon", 2.0)

        # Frame filter options (use start/end frame like alfs)
        use_all_frames = config.get("fov_use_all_frames", True)
        start_frame = config.get("fov_start_frame", 0)
        end_frame = config.get("fov_end_frame", 999999)
        sample_rate = config.get("fov_sample_rate", 1)

        # Set frames folder based on camera selection
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        if log_fn:
            log_fn(f"Starting FoV calculation for {camera_name} frames...")
            log_fn("Loading DEM and poses data...")

        # Load DEM metadata
        dem_json_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
        with open(dem_json_path, 'r') as f:
            dem_json = json.load(f)
        self._say_if_the_mesh_is_shifted(dem_json, log_fn)

        x_offset = dem_json["origin"][0]
        y_offset = dem_json["origin"][1]
        z_offset = dem_json["origin"][2]

        # Load poses for selected camera
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        with open(poses_file, 'r') as f:
            poses = json.load(f)
        self._say_if_headings_are_true_north(poses, config, log_fn)

        # Get input resolution from first extracted frame
        input_resolution = None
        first_image_file = poses["images"][0].get("imagefile", "")
        if first_image_file:
            first_image_path = os.path.join(frames_folder, first_image_file)
            if os.path.exists(first_image_path):
                img = cv2.imread(first_image_path)
                if img is not None:
                    input_resolution = Resolution(img.shape[1], img.shape[0])

        # Fallback to config or default
        if input_resolution is None:
            res_width = config.get("input_resolution_width", 640)
            res_height = config.get("input_resolution_height", 512)
            input_resolution = Resolution(res_width, res_height)
        aspect_ratio = input_resolution.width / input_resolution.height

        if log_fn:
            log_fn(f"Input resolution: {input_resolution.width}x{input_resolution.height}")

        if progress_fn:
            progress_fn(10)

        # Create output folder (camera-specific)
        fov_folder = os.path.join(target_folder, f"fov_{camera_suffix}")
        os.makedirs(fov_folder, exist_ok=True)

        # Load or create FoV mask polygon
        mask_polygon = None
        if use_fov_mask and mask_path and os.path.exists(mask_path):
            if log_fn:
                log_fn(f"Loading FoV mask from {mask_path}...")
            mask_polygon = self._extract_mask_polygon(mask_path, mask_simplify_epsilon, log_fn)
            if mask_polygon:
                if log_fn:
                    log_fn(f"Loaded mask with {len(mask_polygon)} polygon points")

        # Fall back to the same mask the alfs / GeoTIFF export use so the
        # FoV footprint matches the rendered products.  Those pipelines always
        # constrain the frame to mask_<CAM>.png (or the poses "mask"); projecting
        # the full frame corners here instead made the FoV polygons overhang the
        # rendered content (the mask trims the invalid border of undistorted
        # frames).  Set use_fov_mask + fov_mask_path to override with a custom mask.
        if not mask_polygon:
            camera_specific_mask = os.path.join(target_folder, f"mask_{camera}.png")
            mask_filename = poses.get("mask")
            poses_mask = os.path.join(target_folder, mask_filename) if mask_filename else None
            default_mask = None
            if os.path.exists(camera_specific_mask):
                default_mask = camera_specific_mask
            elif poses_mask and os.path.exists(poses_mask):
                default_mask = poses_mask
            if default_mask:
                if log_fn:
                    log_fn(f"Using render mask for FoV footprint: {os.path.basename(default_mask)}")
                mask_polygon = self._extract_mask_polygon(default_mask, mask_simplify_epsilon, log_fn)

        # If still no mask, use image corners
        if not mask_polygon:
            if log_fn:
                log_fn("Using image corners as FoV polygon...")
            w, h = input_resolution.width, input_resolution.height
            # Define corners with more points for better ground projection
            mask_polygon = [
                (0, 0), (w / 2, 0), (w, 0),
                (w, h / 2), (w, h),
                (w / 2, h), (0, h),
                (0, h / 2)
            ]

        if log_fn:
            log_fn("Loading DEM mesh...")

        # Load DEM mesh
        ctx = None
        mesh_data = None
        texture_data = None
        tri_mesh = None
        try:
            mesh_data, texture_data = read_gltf(dem_path)
            tri_mesh = Trimesh(vertices=mesh_data.vertices, faces=mesh_data.indices)
            mesh_data, texture_data = process_render_data(mesh_data, texture_data)

            if progress_fn:
                progress_fn(20)

            # Process each frame
            total_frames = len(poses["images"])

            # Apply frame filters (start/end frame, then sample rate)
            if use_all_frames:
                frame_indices = list(range(total_frames))
                if log_fn:
                    log_fn("Frame range: All frames")
            else:
                # Clamp end_frame to valid range
                end_frame_clamped = min(end_frame, total_frames - 1)
                frame_indices = list(range(start_frame, end_frame_clamped + 1))
                if log_fn:
                    log_fn(f"Frame range: {start_frame} to {end_frame_clamped}")

            # Apply sample rate
            if sample_rate > 1:
                frame_indices = frame_indices[::sample_rate]
                if log_fn:
                    log_fn(f"Sampling every {sample_rate}th frame")

            # Nothing was seen while the shutter was closed, so a frozen
            # frame has no footprint (coverage, transect area, click tool).
            frame_indices = _drop_duplicated(
                frame_indices, poses["images"], log_fn)

            if log_fn:
                log_fn(f"Calculating FoV for {len(frame_indices)} frames...")

            # Output file for FoV polygons
            output_file = os.path.join(fov_folder, "fov_polygons.txt")
            stored_polygons = {}

            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("# FoV polygon georeferenced data\n")
                f.write("# Format: frame_idx num_points x1 y1 z1 x2 y2 z2 ...\n")

                for i, frame_idx in enumerate(frame_indices):
                    # Check for cancellation
                    if cancel_check and cancel_check():
                        if log_fn:
                            log_fn("FoV calculation cancelled by user")
                        raise CancelledException("FoV calculation cancelled")

                    # Get frame-specific correction factors
                    correction = self.get_correction_for_frame(frame_idx, config)
                    translation = correction["translation"]
                    rotation = correction["rotation"]

                    image_metadata = poses["images"][frame_idx]
                    # Get camera for this frame.  The rotation correction is
                    # applied at 1× - the same amount alfspy's renderer applies
                    # via CtxShot.get_correction() - so the FoV footprint matches
                    # the rendered alfs and GeoTIFF content.
                    from .core.camera_pose import build_camera
                    camera = build_camera(image_metadata, translation, rotation,
                                          aspect_ratio=aspect_ratio)

                    # Georeference the mask polygon points
                    georef_points = self._georeference_polygon(
                        mask_polygon, input_resolution, tri_mesh, camera,
                        x_offset, y_offset, z_offset
                    )

                    # Filter out None points
                    valid_points = [p for p in georef_points if p is not None]

                    stored_polygons[frame_idx] = valid_points
                    if len(valid_points) > 0:
                        coords_str = " ".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in valid_points)
                        f.write(f"{frame_idx} {len(valid_points)} {coords_str}\n")
                    else:
                        f.write(f"{frame_idx} 0\n")

                    if progress_fn and i % 50 == 0:
                        progress = 20 + int((i / len(frame_indices)) * 75)
                        progress_fn(min(progress, 95))

                    if log_fn and (i + 1) % 100 == 0:
                        log_fn(f"Processed {i + 1}/{len(frame_indices)} frames...")

        finally:
            if ctx:
                release_all(ctx)
            if mesh_data is not None:
                del mesh_data
            if texture_data is not None:
                del texture_data
            if tri_mesh is not None:
                del tri_mesh

        # Into the store, which is what every consumer reads: the coverage map,
        # the transect areas a population estimate divides by, and the layers.
        from .core import fov_store

        fov_store.record_fov(target_folder, camera_suffix, stored_polygons,
                             log_fn=log_fn)

        _record_stage(config, "calculate_fov", camera_suffix, log_fn=log_fn)

        if log_fn:
            log_fn(f"FoV calculation complete. Output: {output_file}")

        if progress_fn:
            progress_fn(100)

    def _extract_mask_polygon(self, mask_path: str, simplify_epsilon: float = 2.0, log_fn=None) -> Optional[List]:
        """Extract polygon from binary mask image.

        :param mask_path: Path to binary mask PNG image
        :param simplify_epsilon: Epsilon for polygon simplification
        :param log_fn: Logging callback function
        :return: List of (x, y) pixel coordinates or None
        """
        import cv2

        try:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                if log_fn:
                    log_fn(f"Warning: Could not load mask image: {mask_path}")
                return None

            # Threshold to ensure binary mask
            _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if len(contours) == 0:
                return None

            # Get the largest contour
            largest_contour = max(contours, key=cv2.contourArea)

            # Simplify the polygon
            if simplify_epsilon > 0:
                largest_contour = cv2.approxPolyDP(largest_contour, simplify_epsilon, True)

            # Convert to list of (x, y) tuples
            polygon_points = [(float(pt[0][0]), float(pt[0][1])) for pt in largest_contour]

            return polygon_points

        except Exception as e:
            if log_fn:
                log_fn(f"Warning: Error extracting mask polygon: {e}")
            return None

    def _georeference_polygon(
            self,
            polygon_points: List,
            input_resolution,
            tri_mesh,
            camera,
            x_offset: float,
            y_offset: float,
            z_offset: float
    ) -> List:
        """Georeference polygon points from pixel to world coordinates.

        :param polygon_points: List of (x, y) pixel coordinates
        :param input_resolution: Resolution object for input images
        :param tri_mesh: Trimesh object for ray casting
        :param camera: Camera object for the current frame
        :param x_offset, y_offset, z_offset: DEM origin offsets
        :return: List of (x, y, z) world coordinates or None for failed points
        """
        import numpy as np
        from bambi.util.projection_util import label_to_world_coordinates

        georeferenced_points = []

        for px, py in polygon_points:
            # Create a small bounding box around the point
            point_coords = [px, py, px + 1, py, px + 1, py + 1, px, py + 1]

            try:
                world_coordinates = label_to_world_coordinates(
                    point_coords, input_resolution, tri_mesh, camera
                )

                if len(world_coordinates) == 0:
                    georeferenced_points.append(None)
                    continue

                # Take the mean of projected points
                xx = world_coordinates[:, 0] + x_offset
                yy = world_coordinates[:, 1] + y_offset
                zz = world_coordinates[:, 2] + z_offset

                georeferenced_points.append((float(np.mean(xx)), float(np.mean(yy)), float(np.mean(zz))))

            except Exception:
                georeferenced_points.append(None)

        return georeferenced_points

    def run_tracking(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Run tracking on geo-referenced detections.

        Supports multiple tracking backends:
        - Built-in: Default Hungarian IoU tracker
        - BoxMOT: Standard BoxMOT trackers (DeepOCSORT, BoTSORT, etc.)
        - GeoRef: Geo-referenced trackers (GeoNative, GeoHybrid)

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        from .tracker_manager import get_tracker_manager

        # A configured TRex tracklet folder means the tracks already exist and
        # were computed elsewhere. Running a tracker over them as well would
        # produce a second, competing set for the same animals, so the step
        # imports and stops. The dock widget routes around this too; the guard
        # lives here so every caller - worker, script, test - behaves the same.
        from .core import custom_models
        custom_spec = (config.get("custom_implementations") or {}).get(
            "tracker")
        use_custom = custom_models.is_custom(custom_spec)
        if config.get("trex_npz_dir", "").strip() and not use_custom:
            if log_fn:
                log_fn("TRex tracklet folder configured - importing tracklets "
                       "instead of running a tracker.")
            self.run_trex_import(config, progress_fn, log_fn, cancel_check)
            return

        tracker_id = config.get("tracker_id", "builtin")

        if log_fn:
            log_fn(f"Starting tracking with backend: {tracker_id}")

        # Use the shared global model dir so Re-ID weights are downloaded once
        # and reused across projects.
        tracker_manager = get_tracker_manager(self._get_default_model_dir())

        # Check which backend to use
        camera_suffix = "t" if config.get("tracking_camera", "T") == "T" else "w"
        if use_custom:
            self._run_custom_tracking(config, custom_spec, camera_suffix,
                                      progress_fn, log_fn, cancel_check)
        elif tracker_id == "builtin":
            # Use existing built-in tracking implementation
            self._run_builtin_tracking(config, progress_fn, log_fn,
                                       cancel_check)
        else:
            # Use advanced tracker (BoxMOT or GeoRef)
            self._run_advanced_tracking(config, tracker_manager, progress_fn,
                                        log_fn, cancel_check)

        # Ensure a pixel-space tracks file exists regardless of backend, so
        # downstream tools (e.g. the Video Creator) have a consistent
        # tracks_pixel.csv like the advanced / TRex pipelines produce.
        camera = config.get("tracking_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        try:
            self._write_pixel_tracks(config, camera_suffix, log_fn)
        except Exception as e:  # noqa: BLE001 - best-effort, never fail tracking
            if log_fn:
                log_fn(f"Warning: could not create pixel tracks file: {e}")

    def _run_custom_tracking(self, config: Dict[str, Any], spec: dict,
                             camera_suffix: str, progress_fn=None,
                             log_fn=None, cancel_check=None):
        """Track with a custom implementation (core.custom_models).

        The class is handed every detection of the camera in frame order
        and returns which track each belongs to; recording the run, the
        pixel tracks file and everything downstream are the plugin's.
        """
        from .core import custom_models, track_store
        from .core import poses as poses_core

        target_folder = config["target_folder"]
        camera_name = _modality_label(camera_suffix)
        # The tracker gets everything in one call, so the bar between
        # loading (10 %) and writing (85 %) is its own to move.
        tracker = custom_models.open_implementation(
            spec, custom_models.TRACKER,
            self._custom_context(
                config, custom_models.TRACKER, camera_suffix, log_fn,
                progress=(None if progress_fn is None else
                          lambda f: progress_fn(10 + int(75 * f)))))
        if log_fn:
            log_fn(f"Tracking {camera_name} detections with custom tracker "
                   f"{tracker.label} ({tracker.space} space, "
                   f"{'frame by frame' if tracker.online else 'one call'})")

        pixel = track_store.load_detections(target_folder, camera_suffix)
        if not pixel:
            raise RuntimeError(
                f"No {camera_name} detections in the store. Run detection "
                "first.")
        world = {row["detection_id"]: row for row in
                 track_store.load_georeferenced(target_folder, camera_suffix)}
        if tracker.space == custom_models.SPACE_GEO and not world:
            raise RuntimeError(
                "No geo-referenced detections in the store. Run "
                "'Geo-Reference Detections' first - this tracker works in "
                "geo space.")

        detections = []
        for row in sorted(pixel, key=lambda r: (r["frame"],
                                                r["detection_id"])):
            geo = world.get(row["detection_id"])
            if geo is None and tracker.space == custom_models.SPACE_GEO:
                continue        # could not be geo-referenced
            detections.append({
                "detection_id": row["detection_id"], "frame": row["frame"],
                "x1": row["x1"], "y1": row["y1"],
                "x2": row["x2"], "y2": row["y2"],
                "confidence": (row["confidence"]
                               if row["confidence"] is not None else 1.0),
                "class": row.get("source_class") or "",
                "species_id": row.get("species_id"),
                "world": (None if geo is None else (
                    geo["gx1"], geo["gy1"], geo["gz1"],
                    geo["gx2"], geo["gy2"], geo["gz2"])),
            })

        images = poses_core.load_images(target_folder, camera_suffix)
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")
        pose_of = self._pose_lookup(config, target_folder, images)
        frames = [custom_models.Frame(
            index=i,
            path=os.path.join(frames_folder, img.get("imagefile") or ""),
            camera=_modality_name(camera_suffix),
            timestamp=img.get("timestamp", "") or "",
            duplicated=bool(img.get("duplicated")),
            pose=pose_of(i))
            for i, img in enumerate(images)]
        if progress_fn:
            progress_fn(10)

        try:
            if tracker.online:
                # Frame by frame: the loop is the plugin's, so progress,
                # cancelling and loading the images are too.
                by_frame: Dict[int, List[dict]] = {}
                for detection in detections:
                    by_frame.setdefault(detection["frame"], []).append(
                        detection)
                assignment = {}
                for position, frame in enumerate(frames):
                    if cancel_check and cancel_check():
                        raise CancelledException("Tracking cancelled")
                    if progress_fn and position % 10 == 0:
                        progress_fn(10 + int(75 * position / len(frames)))
                    if tracker.wants_images and os.path.isfile(frame.path):
                        import cv2
                        frame.image = cv2.imread(frame.path)
                    try:
                        assignment.update(tracker.track_frame(
                            frame, by_frame.get(frame.index, [])))
                    finally:
                        frame.image = None      # one image in memory
                final, untracked = tracker.track_finish(
                    [d["detection_id"] for d in detections])
                assignment.update(final)
                for detection_id in untracked:
                    assignment.pop(detection_id, None)
            else:
                assignment = tracker.track(detections, frames)
        finally:
            tracker.close()
        if progress_fn:
            progress_fn(85)
        if not assignment:
            raise RuntimeError(
                f"{tracker.label} assigned no detection to a track.")

        by_id = {d["detection_id"]: d for d in detections}
        tracks_folder = os.path.join(target_folder, f"tracks_{camera_suffix}")
        os.makedirs(tracks_folder, exist_ok=True)

        # Gaps are filled where that makes sense for this tracker (its
        # setup() says so) and the configuration asks for it. As with the
        # other backends, interpolated boxes exist in the track files only:
        # no detection was made on those frames.
        interpolate = tracker.interpolate and bool(
            spec.get("interpolate", config.get("interpolate", True)))
        members = [dict(by_id[detection_id], track_id=track_id)
                   for detection_id, track_id in assignment.items()]
        pixel_rows = sorted(members, key=lambda r: (r["frame"],
                                                    r["track_id"]))
        world_rows = [dict(m, gx1=m["world"][0], gy1=m["world"][1],
                           gz1=m["world"][2], gx2=m["world"][3],
                           gy2=m["world"][4], gz2=m["world"][5])
                      for m in pixel_rows if m["world"] is not None]
        n_filled = 0
        if interpolate:
            pixel_rows = custom_models.interpolate_gaps(
                pixel_rows, ("x1", "y1", "x2", "y2"))
            world_rows = custom_models.interpolate_gaps(
                world_rows, ("gx1", "gy1", "gz1", "gx2", "gy2", "gz2"))
            n_filled = sum(1 for r in pixel_rows if r.get("interpolated"))

        with ExitStack() as _stack:
            f = _legacy_text_writer(
                config, os.path.join(tracks_folder, "tracks.csv"), _stack)
            for r in world_rows:        # the legacy file is in world coords
                f.write(f"{r['frame']:08d},{r['track_id']},{r['gx1']:.6f},"
                        f"{r['gy1']:.6f},{r['gz1']:.6f},{r['gx2']:.6f},"
                        f"{r['gy2']:.6f},{r['gz2']:.6f},"
                        f"{r['confidence']:.6f},{r['species_id'] or 0},"
                        f"{int(r.get('interpolated', 0))}\n")
        pixel_file = os.path.join(tracks_folder, "tracks_pixel.csv")
        if os.path.exists(pixel_file):
            os.remove(pixel_file)
        if interpolate and config.get("write_legacy_text_outputs", True):
            # written here, with the interpolated boxes; otherwise it is
            # derived from the store after the step
            with open(pixel_file, "w", encoding="utf-8") as f:
                f.write("# frame,track_id,x1,y1,x2,y2,conf,cls,interpolated\n")
                for r in pixel_rows:
                    f.write(f"{r['frame']},{r['track_id']},{r['x1']:.2f},"
                            f"{r['y1']:.2f},{r['x2']:.2f},{r['y2']:.2f},"
                            f"{r['confidence']:.4f},{r['species_id'] or 0},"
                            f"{int(r.get('interpolated', 0))}\n")

        track_store.record_tracks(
            target_folder, camera_suffix,
            [{"track_id": track_id, "detection_id": detection_id,
              "interpolated": 0}
             for detection_id, track_id in assignment.items()],
            kind="custom", tracker=tracker.label, log_fn=log_fn)

        n_tracks = len(set(assignment.values()))
        _record_stage(config, "tracking", camera_suffix,
                      row_count=n_tracks, log_fn=log_fn)
        if log_fn:
            left = len(detections) - len(assignment)
            untracked = f" ({left} left untracked)" if left else ""
            filled = (f", {n_filled} gap frame(s) interpolated"
                      if n_filled else "")
            no_gaps = ("" if tracker.interpolate else
                       " - no interpolation: not applicable to this tracker")
            log_fn(f"Tracking complete: {n_tracks} tracks, "
                   f"{len(assignment)} detections{untracked}{filled}{no_gaps}")

    def _write_pixel_tracks(self, config: Dict[str, Any], camera_suffix: str,
                            log_fn=None):
        """Write ``tracks_{cam}/tracks_pixel.csv`` from the store.

        This used to reconstruct the pixel/track linkage by rounding each
        geo-referenced box to three decimals and hashing it, relying on
        ``detections.txt`` and ``georeferenced.txt`` keeping the same per-frame
        order - and discarding a whole frame whenever they did not
        (``core/track_export.py``, removed in 6.0). Track membership is now
        recorded as (track_id, detection_id) pairs, so this is a join.

        No-op when a pixel tracks file already exists (advanced backend).
        """
        from .core import track_store

        if not config.get("write_legacy_text_outputs", True):
            return ""   # the membership lives in the store; this is the export

        target_folder = config["target_folder"]
        tracks_folder = os.path.join(target_folder, f"tracks_{camera_suffix}")
        pixel_file = os.path.join(tracks_folder, "tracks_pixel.csv")
        if os.path.exists(pixel_file):
            return ""

        rows = track_store.load_pixel_tracks(target_folder, camera_suffix)
        if not rows:
            # Reachable when a 5.x project is tracked without ever passing
            # through a 6.0 stage - say so, because the video creator, click
            # tool and labelling tool all read this file.
            if log_fn and os.path.isfile(os.path.join(
                    target_folder, f"tracks_{camera_suffix}", "tracks.csv")):
                log_fn("No pixel tracks written: this project has no 6.0 "
                       "store, so track membership cannot be resolved. Use "
                       "'Migrate 5.x…' on the Input tab, then re-run tracking.")
            return ""

        os.makedirs(tracks_folder, exist_ok=True)
        with open(pixel_file, "w", encoding="utf-8") as f:
            f.write("# frame,track_id,x1,y1,x2,y2,conf,cls,interpolated\n")
            for row in sorted(rows, key=lambda r: (r["frame"], r["track_id"])):
                f.write(f"{row['frame']},{row['track_id']},"
                        f"{row['x1']:.2f},{row['y1']:.2f},"
                        f"{row['x2']:.2f},{row['y2']:.2f},"
                        f"{(row['confidence'] or 1.0):.4f},"
                        f"{row['species_id']},{row['interpolated']}\n")
        if log_fn:
            log_fn(f"Wrote pixel-space tracks: {pixel_file} ({len(rows)} rows)")
        return pixel_file

    def _run_builtin_tracking(self, config: Dict[str, Any], progress_fn=None,
                              log_fn=None, cancel_check=None):
        """Run the built-in tracker (core.builtin_tracker) on the
        geo-referenced boxes of the selected camera."""
        from collections import defaultdict
        from dataclasses import dataclass
        from typing import List, Tuple

        from .core import builtin_tracker

        @dataclass
        class Detection:
            source_id: int
            frame: int
            x1: float
            y1: float
            z1: float
            x2: float
            y2: float
            z2: float
            conf: float
            cls: int
            interpolated: int = 0

        target_folder = config["target_folder"]

        # Get parameters. The mode and the centre distance used to be read
        # and then ignored: the tracker matched by overlap with the Hungarian
        # assignment whatever was selected.
        iou_threshold = config.get("iou_threshold", 0.3)
        max_age = config.get("max_age", -1)
        tracker_mode = builtin_tracker.normalise_mode(
            config.get("tracker_mode", builtin_tracker.DEFAULT_MODE))
        max_center_distance = float(config.get("max_center_distance", 2.0))
        class_aware = config.get("class_aware", True)
        interpolate = config.get("interpolate", True)
        camera = config.get("tracking_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"

        if log_fn:
            rules = []
            if tracker_mode in builtin_tracker.OVERLAP_MODES:
                rules.append(f"overlap of at least {iou_threshold:g}")
            if tracker_mode in builtin_tracker.CENTER_MODES:
                rules.append(f"centres within {max_center_distance:g} m")
            log_fn(f"Running built-in tracking with mode: {tracker_mode} "
                   f"({', then '.join(rules)})")

        frames: Dict[int, List[Detection]] = defaultdict(list)

        # From the store: ``source_id`` carries the real detection_id all the
        # way through the tracker, so membership needs no reconstruction.
        # georeferenced.txt has no such id, so a run built from it could not be
        # recorded - it would look like it worked (tracks.csv appears) while
        # MOT, GeoJSON, TRex and the analytics all saw nothing.
        from .core import store as _store, track_store

        self._require_store(target_folder, _store.GEOREFERENCED,
                            camera_suffix, "Geo-Reference Detections")
        stored_geo = track_store.load_georeferenced(
            target_folder, camera_suffix, for_tracking=True)
        if not stored_geo and not _only_labelled_boxes(
                target_folder, camera_suffix, log_fn):
            raise RuntimeError(
                "No geo-referenced detections in the store. Run "
                "'Geo-Reference Detections' again, then tracking.")

        for row in stored_geo:
            frames[row["frame"]].append(Detection(
                source_id=row["detection_id"],
                frame=row["frame"],
                x1=row["gx1"], y1=row["gy1"], z1=row["gz1"],
                x2=row["gx2"], y2=row["gy2"], z2=row["gz2"],
                conf=row["confidence"] if row["confidence"] is not None else 1.0,
                cls=row["species_id"],
            ))

        if log_fn:
            log_fn(f"Loaded {sum(len(v) for v in frames.values())} detections in {len(frames)} frames")
        if frames:
            _note_labelled_boxes(target_folder, camera_suffix, log_fn)

        if progress_fn:
            progress_fn(20)

        # Run tracking. Abort is asked for before every frame - and nothing
        # has been written yet, so an aborted run leaves the previous tracks.
        try:
            track_ids = builtin_tracker.track(
                {frame: [(d.x1, d.y1, d.x2, d.y2) for d in dets]
                 for frame, dets in frames.items()},
                {frame: [d.cls for d in dets]
                 for frame, dets in frames.items()},
                mode=tracker_mode, iou_threshold=iou_threshold,
                max_center_distance=max_center_distance, max_age=max_age,
                class_aware=class_aware, cancel_check=cancel_check,
                progress=(None if progress_fn is None else
                          lambda share: progress_fn(20 + int(share * 65))))
        except builtin_tracker.Cancelled as exc:
            raise CancelledException(str(exc)) from exc

        results: List[Tuple[int, int, Detection]] = [
            (frame, track_ids[frame][index], d)
            for frame in sorted(frames)
            for index, d in enumerate(frames[frame])]

        # Sort results
        results.sort(key=lambda r: (r[0], r[1]))

        # Interpolate missing frames if enabled
        if interpolate:
            if log_fn:
                log_fn("Interpolating missing frames...")
            results = self._interpolate_tracks(results, Detection)

        if cancel_check and cancel_check():
            raise CancelledException("Tracking cancelled")
        if progress_fn:
            progress_fn(90)

        # Create output folder and write results (camera-specific)
        tracks_folder = os.path.join(target_folder, f"tracks_{camera_suffix}")
        os.makedirs(tracks_folder, exist_ok=True)

        output_file = os.path.join(tracks_folder, "tracks.csv")

        with ExitStack() as _stack:
            f = _legacy_text_writer(config, output_file, _stack)
            for frame, tid, d in results:
                f.write(f"{frame:08d},{tid},{d.x1:.6f},{d.y1:.6f},{d.z1:.6f},"
                        f"{d.x2:.6f},{d.y2:.6f},{d.z2:.6f},"
                        f"{d.conf:.6f},{d.cls},{d.interpolated}\n")

        # Record the run in the store. Membership comes straight from the
        # tracker's own output - the detection_id travelled through as
        # ``source_id`` - so nothing is matched back by coordinates. A box
        # that was interpolated across a gap is no detection: it has no id
        # (-1), and recording it as a member gave every track one member
        # that refers to nothing.
        track_store.record_tracks(
            target_folder, camera_suffix,
            [{"track_id": tid, "detection_id": d.source_id,
              "interpolated": int(getattr(d, "interpolated", 0))}
             for _frame, tid, d in results
             if _is_detection_id(getattr(d, "source_id", None))],
            kind="builtin", tracker=tracker_mode, log_fn=log_fn)
        orphans = track_store.track_orphans(target_folder, camera_suffix)
        if orphans and log_fn:
            log_fn(f"Warning: {len(orphans)} track member(s) reference a "
                   "detection that no longer exists")

        # Count unique tracks
        unique_tracks = set(r[1] for r in results)

        _record_stage(config, "tracking", camera_suffix,
                      row_count=len(unique_tracks), log_fn=log_fn)

        if log_fn:
            log_fn(f"Tracking complete: {len(unique_tracks)} tracks, {len(results)} total detections")

        if progress_fn:
            progress_fn(100)

    def _run_advanced_tracking(self, config: Dict[str, Any], tracker_manager,
                               progress_fn=None, log_fn=None,
                               cancel_check=None):
        """Run advanced tracking with BoxMOT or GeoRef backends in pixel space.

        This method:
        1. Loads pixel-space detections from detections.txt
        2. Runs frame-by-frame tracking purely in pixel coordinates
        3. Outputs pixel-space tracks to tracks/tracks_pixel.csv
        4. Calls geo-referencing to convert tracks to world coordinates
        """
        from .tracker_manager import TrackerBackend, ReIDModel
        import numpy as np
        import cv2
        from collections import defaultdict
        from dataclasses import dataclass

        @dataclass
        class PixelTrack:
            frame: int
            track_id: int
            x1: float
            y1: float
            x2: float
            y2: float
            conf: float
            cls: int
            #: Store row this track box came from, when it is known. BoxMOT
            #: reports which input detection produced each output track, so
            #: membership travels through instead of being matched back by
            #: coordinates afterwards.
            source_id: Optional[int] = None

        target_folder = config["target_folder"]
        tracker_id = config.get("tracker_id", "builtin")
        reid_model_str = config.get("reid_model", "osnet")
        custom_reid_path = config.get("custom_reid_path", "")
        tracker_params_json = config.get("tracker_params_json", "")
        interpolate = config.get("interpolate", True)

        # Map ReID model string to enum
        reid_model_map = {
            "osnet": ReIDModel.OSNET,
            "bambi": ReIDModel.BAMBI,
            "custom": ReIDModel.CUSTOM
        }
        reid_model = reid_model_map.get(reid_model_str, ReIDModel.OSNET)

        if log_fn:
            log_fn(f"Creating tracker: {tracker_id}")
            log_fn(f"ReID model: {reid_model_str}")

        # Determine device
        device = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
                if log_fn:
                    log_fn("Using CUDA for tracking")
        except ImportError:
            pass

        # Create the tracker
        tracker, backend = tracker_manager.create_tracker(
            tracker_id=tracker_id,
            reid_model=reid_model,
            custom_reid_path=custom_reid_path,
            json_params=tracker_params_json,
            device=device,
            log_fn=log_fn
        )

        if log_fn:
            log_fn(f"Tracker created with backend: {backend.value}")

        # Camera selection for dual-input mode
        camera = config.get("tracking_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        # Load poses for selected camera
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        if not os.path.exists(poses_file):
            raise FileNotFoundError(f"poses_{camera_suffix}.json not found - run frame extraction first")

        with open(poses_file, 'r') as f:
            poses_data = json.load(f)

        images = poses_data.get("images", [])

        # Build frame index to image path mapping
        frame_to_path = {}
        for idx, img in enumerate(images):
            frame_idx = img.get("frame_index", idx)
            imagefile = img.get("imagefile", "")
            if imagefile:
                frame_to_path[frame_idx] = os.path.join(frames_folder, imagefile)

        frames_pixel: Dict[int, List] = defaultdict(list)

        # From the store for the same reason the built-in tracker uses it: the
        # rows carry a detection_id, so the run can be recorded and the exports
        # and analytics can see the tracks. detections.txt has no such id.
        from .core import store as _store, track_store

        self._require_store(target_folder, _store.DETECTIONS, camera_suffix,
                            "Detect Animals")
        stored_dets = track_store.load_detections(
            target_folder, camera_suffix, for_tracking=True)
        if not stored_dets and not _only_labelled_boxes(
                target_folder, camera_suffix, log_fn):
            raise RuntimeError(
                "No detections in the store. Run 'Detect Animals' first.")

        for row in stored_dets:
            frames_pixel[row["frame"]].append({
                'detection_id': row["detection_id"],
                'x1': row["x1"], 'y1': row["y1"],
                'x2': row["x2"], 'y2': row["y2"],
                'conf': row["confidence"] if row["confidence"] is not None else 1.0,
                'cls': _store_class_id(row),
            })

        if log_fn:
            log_fn(
                f"Loaded {sum(len(v) for v in frames_pixel.values())} pixel detections in {len(frames_pixel)} frames")
        if frames_pixel:
            _note_labelled_boxes(target_folder, camera_suffix, log_fn)

        # Check if this is a geo-referenced tracker that needs geodets
        is_geo_tracker = backend in [TrackerBackend.GEOREF_NATIVE, TrackerBackend.GEOREF_HYBRID]
        frames_geo: Dict[int, List] = defaultdict(list)

        if is_geo_tracker:
            # GeoNative/GeoHybrid also want the world coordinates. Same source
            # as everything else, so the ids line up with frames_pixel.
            for row in track_store.load_georeferenced(
                    target_folder, camera_suffix, for_tracking=True):
                frames_geo[row["frame"]].append({
                    'source_id': row["detection_id"],
                    'frame': row["frame"],
                    'x1': row["gx1"], 'y1': row["gy1"], 'z1': row["gz1"],
                    'x2': row["gx2"], 'y2': row["gy2"], 'z2': row["gz2"],
                    'conf': row["confidence"] if row["confidence"] is not None else 1.0,
                    'cls': row["species_id"],
                })
            if frames_geo:
                if log_fn:
                    log_fn(f"Loaded {sum(len(v) for v in frames_geo.values())} geo detections for geo-tracker")
            elif log_fn:
                log_fn("Warning: no geo-referenced detections in the store - "
                       "this tracker uses them, so run 'Geo-Reference "
                       "Detections' first for best results")

        if progress_fn:
            progress_fn(15)

        # Run tracking frame by frame
        all_frames = sorted(frames_pixel.keys())
        if not all_frames:
            # Every box is hand-labelled (checked above): record that the
            # tracker has no tracks, so its earlier run - of boxes that are
            # gone - stops being the one that is read.
            tracks_folder = os.path.join(
                target_folder, f"tracks_{camera_suffix}")
            os.makedirs(tracks_folder, exist_ok=True)
            with open(os.path.join(tracks_folder, "tracks_pixel.csv"), "w",
                      encoding="utf-8") as f:
                f.write("# frame,track_id,x1,y1,x2,y2,conf,cls,interpolated\n")
            stale_csv = os.path.join(tracks_folder, "tracks.csv")
            if os.path.isfile(stale_csv):
                open(stale_csv, "w", encoding="utf-8").close()
            track_store.record_tracks(
                target_folder, camera_suffix, [],
                kind="boxmot", tracker=tracker_id, log_fn=log_fn)
            _record_stage(config, "tracking", camera_suffix, row_count=0,
                          log_fn=log_fn)
            if log_fn:
                log_fn("Tracking complete: no tracker tracks; the "
                       "hand-labelled tracks stay as they are")
            if progress_fn:
                progress_fn(100)
            return

        pixel_tracks = []  # List of PixelTrack

        for fidx, frame_num in enumerate(all_frames):
            # Abort used not to reach the trackers at all: the run went on
            # to the end, was written, and only then reported as cancelled.
            # Nothing is written before this loop is through.
            if cancel_check and cancel_check():
                raise CancelledException("Tracking cancelled")

            # Load the frame image
            frame_path = frame_to_path.get(frame_num)
            img = None

            if frame_path and os.path.exists(frame_path):
                img = cv2.imread(frame_path)

            if img is None:
                # Create dummy image if we can't load the actual frame
                img = np.zeros((480, 640, 3), dtype=np.uint8)

            # Get pixel detections for this frame
            pixel_dets = frames_pixel.get(frame_num, [])

            if not pixel_dets:
                # No detections - still call tracker to age tracks
                dets = np.empty((0, 6))
            else:
                # Build detection array [x1, y1, x2, y2, conf, cls]
                dets = np.array([
                    [d['x1'], d['y1'], d['x2'], d['y2'], d['conf'], d['cls']]
                    for d in pixel_dets
                ])

            # Call the tracker's update method
            try:
                if is_geo_tracker:
                    # Build geodets array for GeoNative/GeoHybrid trackers
                    # Format: [source_id, frame_id, x1, y1, z1, x2, y2, z2, conf, cls]
                    geo_dets = frames_geo.get(frame_num, [])
                    if geo_dets:
                        geodets = np.array([
                            [d['source_id'], d['frame'], d['x1'], d['y1'], d['z1'],
                             d['x2'], d['y2'], d['z2'], d['conf'], d['cls']]
                            for d in geo_dets
                        ])
                    else:
                        geodets = None

                    # Forward geodets via instance attribute (BoxMOT decorator workaround)
                    tracker._current_frame_index = frame_num
                    tracker._current_geodets = geodets
                    tracks = tracker.update(dets, img)
                else:
                    # Standard BoxMOT tracker
                    tracks = tracker.update(dets, img)
            except Exception as e:
                if log_fn:
                    log_fn(f"Warning: Tracker update failed at frame {frame_num}: {e}")
                tracks = np.array([])

            # Process tracking results
            # BoxMOT returns: [x1, y1, x2, y2, track_id, conf, cls, det_ind]
            if len(tracks) > 0:
                for track in tracks:
                    if len(track) >= 7:
                        # BoxMOT's eighth column is the index of the detection
                        # this track box came from, which is what lets the
                        # store row be identified exactly.
                        source_id = None
                        if len(track) >= 8:
                            det_index = int(track[7])
                            if 0 <= det_index < len(pixel_dets):
                                source_id = pixel_dets[det_index].get(
                                    'detection_id')
                        pixel_tracks.append(PixelTrack(
                            frame=frame_num,
                            track_id=int(track[4]),
                            x1=float(track[0]),
                            y1=float(track[1]),
                            x2=float(track[2]),
                            y2=float(track[3]),
                            conf=float(track[5]),
                            cls=int(track[6]),
                            source_id=source_id
                        ))

            if progress_fn and fidx % 50 == 0:
                progress = 15 + int((fidx / len(all_frames)) * 50)
                progress_fn(min(progress, 65))

        # Sort by frame, then track_id
        pixel_tracks.sort(key=lambda t: (t.frame, t.track_id))

        # Interpolate missing frames if enabled
        if interpolate and pixel_tracks:
            if log_fn:
                log_fn("Interpolating missing frames...")
            pixel_tracks = self._interpolate_pixel_tracks(pixel_tracks, PixelTrack)

        if progress_fn:
            progress_fn(70)

        # Create output folder and write pixel-space tracks (camera-specific)
        tracks_folder = os.path.join(target_folder, f"tracks_{camera_suffix}")
        os.makedirs(tracks_folder, exist_ok=True)

        pixel_output_file = os.path.join(tracks_folder, "tracks_pixel.csv")

        with open(pixel_output_file, 'w', encoding='utf-8') as f:
            f.write("# frame,track_id,x1,y1,x2,y2,conf,cls,interpolated\n")
            for t in pixel_tracks:
                interp = getattr(t, 'interpolated', 0)
                f.write(f"{t.frame},{t.track_id},{t.x1:.2f},{t.y1:.2f},"
                        f"{t.x2:.2f},{t.y2:.2f},{t.conf:.4f},{t.cls},{interp}\n")

        # Record the run in the store. Without this the tracks exist only in
        # tracks_pixel.csv, and every export and analytic - which read the
        # store - reports the detections as untracked.
        members = [{"track_id": t.track_id, "detection_id": t.source_id,
                    "interpolated": int(getattr(t, "interpolated", 0))}
                   for t in pixel_tracks if t.source_id is not None]
        if members:
            track_store.record_tracks(
                target_folder, camera_suffix, members,
                kind="boxmot", tracker=tracker_id, log_fn=log_fn)
        elif log_fn:
            log_fn("Warning: this tracker did not report which detection each "
                   "track came from, so the run could not be recorded in the "
                   "store. tracks_pixel.csv is written, but the exports and "
                   "analytics will show the detections as untracked.")

        # Count unique tracks
        unique_tracks = set(t.track_id for t in pixel_tracks)

        if log_fn:
            log_fn(f"Pixel tracking complete: {len(unique_tracks)} tracks, {len(pixel_tracks)} detections")
            log_fn(f"Saved to: {pixel_output_file}")
            log_fn(f"Backend used: {backend.value}")

        if progress_fn:
            progress_fn(75)

        # Now geo-reference the tracks
        if log_fn:
            log_fn("Geo-referencing tracks...")

        self.run_georeference_tracks(config, progress_fn, log_fn, start_progress=75)

        # Without this the step was never on record, so what depends on the
        # tracks was not marked out of date when this tracker ran again -
        # and the tracks themselves never when detection did.
        _record_stage(config, "tracking", camera_suffix,
                      row_count=len(unique_tracks), log_fn=log_fn)

        if progress_fn:
            progress_fn(100)

    def _interpolate_pixel_tracks(self, tracks: List, track_class) -> List:
        """Interpolate missing frames within each pixel-space track."""
        from collections import defaultdict

        # Group by track_id
        track_dict: Dict[int, List] = defaultdict(list)
        for t in tracks:
            track_dict[t.track_id].append(t)

        # Sort each track by frame
        for tid in track_dict:
            track_dict[tid].sort(key=lambda x: x.frame)

        new_tracks = []

        for tid, seq in track_dict.items():
            if len(seq) < 2:
                new_tracks.extend(seq)
                continue

            for i in range(len(seq) - 1):
                new_tracks.append(seq[i])

                t1, t2 = seq[i], seq[i + 1]
                gap = t2.frame - t1.frame

                if gap > 1:
                    # Interpolate
                    for j in range(1, gap):
                        alpha = j / gap
                        interp_track = track_class(
                            frame=t1.frame + j,
                            track_id=tid,
                            x1=t1.x1 + alpha * (t2.x1 - t1.x1),
                            y1=t1.y1 + alpha * (t2.y1 - t1.y1),
                            x2=t1.x2 + alpha * (t2.x2 - t1.x2),
                            y2=t1.y2 + alpha * (t2.y2 - t1.y2),
                            conf=(t1.conf + t2.conf) / 2,
                            cls=t1.cls
                        )
                        interp_track.interpolated = 1
                        new_tracks.append(interp_track)

            # Add last track
            new_tracks.append(seq[-1])

        return new_tracks

    def run_georeference_tracks(self, config: Dict[str, Any], progress_fn=None, log_fn=None, start_progress: int = 0):
        """Geo-reference pixel-space tracks using DEM.

        This converts pixel bounding boxes in tracks to world coordinates using
        the same projection pipeline as detection geo-referencing.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        :param start_progress: Starting progress value (for integration with tracking)
        """
        self._apply_render_selection(config, log_fn)

        from trimesh import Trimesh

        from alfspy.core.rendering import Resolution
        from alfspy.render.render import read_gltf, process_render_data, release_all
        from bambi.util.projection_util import label_to_world_coordinates

        # Camera selection for dual-input mode
        camera = config.get("tracking_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        target_folder = config["target_folder"]
        dem_path = config["dem_path"]

        # Set frames folder based on camera selection
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        if log_fn:
            log_fn(f"Loading DEM and {camera_name} poses for track geo-referencing...")

        # Pixel tracks come from the store, where membership is a recorded
        # (track_id, detection_id) pair rather than a row position in a CSV.
        from .core import store as _store, track_store

        tracks_folder = os.path.join(target_folder, f"tracks_{camera_suffix}")
        self._require_store(target_folder, _store.TRACKS, camera_suffix,
                            "Track Animals")

        pixel_tracks = [{
            'frame': row["frame"],
            'track_id': row["track_id"],
            'x1': row["x1"], 'y1': row["y1"],
            'x2': row["x2"], 'y2': row["y2"],
            'conf': row["confidence"] if row["confidence"] is not None else 1.0,
            'cls': row["species_id"],
            'interpolated': row.get("interpolated", 0),
        } for row in track_store.load_pixel_tracks(
            target_folder, camera_suffix)]

        if not pixel_tracks:
            raise RuntimeError(
                "No tracks in the store to geo-reference. Run 'Track Animals' "
                "first.")

        if log_fn:
            log_fn(f"Loaded {len(pixel_tracks)} pixel track entries")

        # Load DEM metadata
        dem_json_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
        with open(dem_json_path, 'r') as f:
            dem_json = json.load(f)
        self._say_if_the_mesh_is_shifted(dem_json, log_fn)

        x_offset = dem_json["origin"][0]
        y_offset = dem_json["origin"][1]
        z_offset = dem_json["origin"][2]

        # Load poses for selected camera
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        with open(poses_file, 'r') as f:
            poses = json.load(f)
        self._say_if_headings_are_true_north(poses, config, log_fn)

        # Get input resolution from first extracted frame
        input_resolution = None
        first_image = poses["images"][0]
        first_image_file = first_image.get("imagefile", "")
        if first_image_file:
            first_image_path = os.path.join(frames_folder, first_image_file)
            if os.path.exists(first_image_path):
                import cv2
                img = cv2.imread(first_image_path)
                if img is not None:
                    input_resolution = Resolution(img.shape[1], img.shape[0])
                    if log_fn:
                        log_fn(f"Input resolution: {img.shape[1]}x{img.shape[0]}")

        if input_resolution is None:
            res_width = config.get("input_resolution_width", 640)
            res_height = config.get("input_resolution_height", 512)
            input_resolution = Resolution(res_width, res_height)
            if log_fn:
                log_fn(f"Using configured resolution: {res_width}x{res_height}")
        aspect_ratio = input_resolution.width / input_resolution.height

        if progress_fn:
            progress_fn(start_progress + 5)

        # Load DEM mesh
        ctx = None
        mesh_data = None
        texture_data = None
        tri_mesh = None
        georef_tracks = []

        try:
            mesh_data, texture_data = read_gltf(dem_path)
            tri_mesh = Trimesh(vertices=mesh_data.vertices, faces=mesh_data.indices)
            mesh_data, texture_data = process_render_data(mesh_data, texture_data)

            total_tracks = len(pixel_tracks)
            failed_count = 0

            for idx, pt in enumerate(pixel_tracks):
                frame_idx = pt['frame']

                if frame_idx >= len(poses["images"]):
                    failed_count += 1
                    continue

                # Get frame-specific correction factors
                correction = self.get_correction_for_frame(frame_idx, config)
                translation = correction["translation"]
                rotation = correction["rotation"]
                image_metadata = poses["images"][frame_idx]

                # Get camera for this frame - build_camera owns the rotation
                # convention, which depends on the installed alfspy version.
                from .core.camera_pose import build_camera
                camera = build_camera(image_metadata, translation, rotation,
                                      aspect_ratio=aspect_ratio)

                # Project bounding box corners to world coordinates
                x1, y1, x2, y2 = pt['x1'], pt['y1'], pt['x2'], pt['y2']
                label_coords = [x1, y1, x2, y1, x2, y2, x1, y2]

                try:
                    world_coords = label_to_world_coordinates(
                        label_coords, input_resolution, tri_mesh, camera
                    )

                    if len(world_coords) > 0:
                        xx = world_coords[:, 0] + x_offset
                        yy = world_coords[:, 1] + y_offset
                        zz = world_coords[:, 2] + z_offset

                        georef_tracks.append({
                            'frame': pt['frame'],
                            'track_id': pt['track_id'],
                            'x1': min(xx), 'y1': min(yy), 'z1': min(zz),
                            'x2': max(xx), 'y2': max(yy), 'z2': max(zz),
                            'conf': pt['conf'],
                            'cls': pt['cls'],
                            'interpolated': pt['interpolated']
                        })
                    else:
                        failed_count += 1
                except Exception:
                    failed_count += 1
                    continue

                if progress_fn and idx % 100 == 0:
                    progress = start_progress + 5 + int((idx / total_tracks) * 18)
                    progress_fn(min(progress, start_progress + 23))

        finally:
            if ctx:
                release_all(ctx)
            if mesh_data is not None:
                del mesh_data
            if texture_data is not None:
                del texture_data
            if tri_mesh is not None:
                del tri_mesh

        # Write geo-referenced tracks
        output_file = os.path.join(tracks_folder, "tracks.csv")

        with open(output_file, 'w', encoding='utf-8') as f:
            for gt in georef_tracks:
                f.write(f"{gt['frame']:08d},{gt['track_id']},{gt['x1']:.6f},{gt['y1']:.6f},{gt['z1']:.6f},"
                        f"{gt['x2']:.6f},{gt['y2']:.6f},{gt['z2']:.6f},"
                        f"{gt['conf']:.6f},{gt['cls']},{gt['interpolated']}\n")

        unique_tracks = set(gt['track_id'] for gt in georef_tracks)

        if log_fn:
            log_fn(f"Geo-referenced {len(georef_tracks)} track entries ({len(unique_tracks)} unique tracks)")
            if failed_count > 0:
                log_fn(f"Warning: Failed to geo-reference {failed_count} entries")
            log_fn(f"Saved to: {output_file}")

    def _interpolate_tracks(self, results: List, detection_class) -> List:
        """Interpolate missing frames within each track."""
        from collections import defaultdict

        tracks: Dict[int, List] = defaultdict(list)
        for frame, tid, det in results:
            tracks[tid].append((frame, det))

        for tid in tracks:
            tracks[tid].sort(key=lambda x: x[0])

        new_results = []

        for tid, seq in tracks.items():
            if len(seq) < 2:
                for f, d in seq:
                    new_results.append((f, tid, d))
                continue

            # Add first detection
            prev_frame, prev_det = seq[0]
            new_results.append((prev_frame, tid, prev_det))

            for i in range(1, len(seq)):
                curr_frame, curr_det = seq[i]
                gap = curr_frame - prev_frame

                if gap > 1:
                    # Interpolate
                    for j in range(1, gap):
                        t = j / gap
                        interp_det = detection_class(
                            source_id=-1,
                            frame=prev_frame + j,
                            x1=prev_det.x1 + t * (curr_det.x1 - prev_det.x1),
                            y1=prev_det.y1 + t * (curr_det.y1 - prev_det.y1),
                            z1=prev_det.z1 + t * (curr_det.z1 - prev_det.z1),
                            x2=prev_det.x2 + t * (curr_det.x2 - prev_det.x2),
                            y2=prev_det.y2 + t * (curr_det.y2 - prev_det.y2),
                            z2=prev_det.z2 + t * (curr_det.z2 - prev_det.z2),
                            conf=(prev_det.conf + curr_det.conf) / 2,
                            cls=curr_det.cls,
                            interpolated=1
                        )
                        new_results.append((prev_frame + j, tid, interp_det))

                new_results.append((curr_frame, tid, curr_det))
                prev_frame, prev_det = curr_frame, curr_det

        new_results.sort(key=lambda r: (r[0], r[1]))
        return new_results

    def run_alfs(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Generate an alfs from extracted frames and DEM.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        self._apply_render_selection(config, log_fn)
        camera = config.get("alfs_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        if log_fn:
            log_fn(f"Initializing alfs generation for {camera_name} frames...")

        # Check for required dependencies.  The rasteriser alfspy uses
        # (ModernGL or PyTorch) is alfspy's own concern - see core/render_context.
        from .core.render_context import require_render_stack
        require_render_stack()

        # Check for alfspy (specialized rendering library)
        try:
            from alfspy.core.geo.aabb import AABB  # noqa: F401
            from alfspy.core.geo.transform import Transform  # noqa: F401
            from alfspy.core.rendering import Resolution, Camera, CtxShot, RenderResultMode, TextureData  # noqa: F401
            from alfspy.core.rendering.renderer import Renderer  # noqa: F401
            from alfspy.core.util.geo import get_aabb  # noqa: F401
            from alfspy.core.util.pyrrs import quaternion_from_eulers  # noqa: F401
            from alfspy.render.render import (  # noqa: F401
                read_gltf, process_render_data,
                make_shot_loader, release_all
            )
            from .core.render_context import make_render_context  # noqa: F401
            HAS_ALFSPY = True
        except ImportError:
            HAS_ALFSPY = False
            if log_fn:
                log_fn("Warning: alfspy not available, using simplified alfs generation")

        # Get configuration parameters
        target_folder = config["target_folder"]
        dem_path = config["dem_path"]
        target_epsg = config.get("target_epsg", 32633)

        # Set frames folder based on camera selection
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        # ALFS specific settings
        ground_resolution = config.get("alfs_ground_resolution", 0.05)
        dem_metadata_path = config.get("alfs_dem_metadata_path")
        use_all_frames = config.get("alfs_use_all_frames", True)
        start_frame = config.get("alfs_start_frame")
        end_frame = config.get("alfs_end_frame")
        crop_to_content = config.get("alfs_crop_to_content", True)
        create_overviews = config.get("alfs_create_overviews", True)
        max_tile_size = config.get("alfs_max_tile_size", 8192)
        frame_step = config.get("alfs_frame_step", 1)

        from .core import render_size

        if log_fn:
            log_fn(render_size.describe(config, ground_resolution))
            if use_all_frames:
                log_fn("Frame range: All frames")
            else:
                log_fn(f"Frame range: {start_frame} to {end_frame}")
            if frame_step > 1:
                log_fn(f"Frame step: every {frame_step} frames")

        if progress_fn:
            progress_fn(5)

        # Load poses for selected camera
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        if not os.path.exists(poses_file):
            raise FileNotFoundError(f"poses_{camera_suffix}.json not found at {poses_file}")

        with open(poses_file, 'r') as f:
            poses = json.load(f)

        images = poses.get("images", [])
        total_images = len(images)

        if total_images == 0:
            raise RuntimeError("No images found in poses.json")

        if log_fn:
            log_fn(f"Found {total_images} images in poses.json")

        # Add original frame indices to each image info before filtering
        for i, img in enumerate(images):
            img["_original_frame_idx"] = i

        # Apply frame filter
        if not use_all_frames and start_frame is not None and end_frame is not None:
            images = [img for img in images if start_frame <= img["_original_frame_idx"] <= end_frame]
            if log_fn:
                log_fn(f"Filtered to {len(images)} images (frames {start_frame}-{end_frame})")

        # Apply frame step filter
        if frame_step > 1:
            images = images[::frame_step]
            if log_fn:
                log_fn(f"After frame step: {len(images)} images")

        # A frozen frame would be integrated at a position its image was
        # not taken from, smearing the light field (all three renderers).
        n_before = len(images)
        images = [img for img in images if not img.get("duplicated")]
        if len(images) < n_before and log_fn:
            log_fn(f"Skipping {n_before - len(images)} duplicated (frozen "
                   "thermal) frame(s)")

        if len(images) == 0:
            raise RuntimeError("No images remaining after filtering")

        if progress_fn:
            progress_fn(10)

        # Load DEM metadata if available
        dem_metadata = None
        coord_offset_x = 0.0
        coord_offset_y = 0.0

        if dem_metadata_path and os.path.exists(dem_metadata_path):
            if log_fn:
                log_fn(f"Loading DEM metadata from {dem_metadata_path}")
            try:
                with open(dem_metadata_path, 'r') as f:
                    dem_metadata = json.load(f)
                origin = dem_metadata.get("origin", [0, 0, 0])
                coord_offset_x = float(origin[0])
                coord_offset_y = float(origin[1])
                if log_fn:
                    log_fn(f"DEM origin offset: X={coord_offset_x:.2f}, Y={coord_offset_y:.2f}")
            except Exception as e:
                if log_fn:
                    log_fn(f"Warning: Could not load DEM metadata: {e}")
        else:
            # Try to find metadata in same folder as DEM
            auto_metadata_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
            if os.path.exists(auto_metadata_path):
                if log_fn:
                    log_fn(f"Found DEM metadata at {auto_metadata_path}")
                try:
                    with open(auto_metadata_path, 'r') as f:
                        dem_metadata = json.load(f)
                    origin = dem_metadata.get("origin", [0, 0, 0])
                    coord_offset_x = float(origin[0])
                    coord_offset_y = float(origin[1])
                except Exception as e:
                    if log_fn:
                        log_fn(f"Warning: Could not load auto-detected metadata: {e}")

        # Load mask if available.
        # During photo-mode extraction the mask is renamed to mask_T.png /
        # mask_W.png in target_folder, while poses.json still stores the
        # original basename "mask.png".  Check the camera-specific name first.
        camera_specific_mask = os.path.join(target_folder, f"mask_{camera}.png")
        mask_filename = poses.get("mask")
        poses_mask = os.path.join(target_folder, mask_filename) if mask_filename else None
        if os.path.exists(camera_specific_mask):
            mask_path = camera_specific_mask
        elif poses_mask and os.path.exists(poses_mask):
            mask_path = poses_mask
        else:
            mask_path = None

        if progress_fn:
            progress_fn(15)

        # Create output folder and determine output file
        # Check if a specific output file is requested (used by geotiff export)
        if config.get("alfs_output_file"):
            output_file = config["alfs_output_file"]
            alfs_folder = os.path.dirname(output_file)
            os.makedirs(alfs_folder, exist_ok=True)
        else:
            alfs_folder = os.path.join(target_folder, f"alfs_{camera_suffix}")
            os.makedirs(alfs_folder, exist_ok=True)
            output_file = os.path.join(alfs_folder, "alfs.tif")

        sampling_mode = config.get("alfs_sampling_mode", False)
        sampling_rate = config.get("alfs_sampling_rate", 10)
        sampling_range = config.get("alfs_sampling_range", 5)

        if HAS_ALFSPY and sampling_mode:
            self._run_alfs_sampling(
                config, images, dem_path, mask_path,
                alfs_folder, ground_resolution,
                coord_offset_x, coord_offset_y, target_epsg,
                crop_to_content, create_overviews, max_tile_size,
                frames_folder, sampling_rate, sampling_range,
                progress_fn, log_fn, cancel_check
            )
        elif HAS_ALFSPY:
            # Use full alfspy-based rendering pipeline
            self._run_alfs_alfspy(
                config, images, poses, dem_path, mask_path,
                output_file, ground_resolution,
                coord_offset_x, coord_offset_y, target_epsg,
                crop_to_content, create_overviews, max_tile_size,
                frames_folder, progress_fn, log_fn, cancel_check
            )
        else:
            # Use simplified alfs generation (projection without rendering)
            self._run_alfs_simple(
                config, images, poses, dem_path, mask_path,
                output_file, ground_resolution,
                coord_offset_x, coord_offset_y, target_epsg,
                crop_to_content, create_overviews,
                frames_folder, progress_fn, log_fn, cancel_check
            )

        if log_fn:
            log_fn(f"ALFS tiles saved to: {os.path.dirname(output_file)}")

        if progress_fn:
            progress_fn(100)

    def _create_tile_camera(self, global_camera, global_bounds, global_res,
                            tx, ty, tw, th, Vector3, Camera):
        """Create a sub-camera for tiling (core.ortho_tiling)."""
        from .core.ortho_tiling import create_tile_camera
        return create_tile_camera(
            global_camera, global_bounds, global_res,
            tx, ty, tw, th, Vector3, Camera)

    def _run_alfs_sampling(self, *args, **kwargs):
        """Sampling-mode alfs, on a render context that is given back
        however the step ends - finished, cancelled or failed. It used to be
        released on the way out of a run that got to its end only, so every
        run that did not left its context, and all that was on it, behind
        for as long as QGIS ran."""
        from .core.render_context import make_render_context
        from .core.render_resources import release_context

        ctx = make_render_context()
        try:
            return self._run_alfs_sampling_on(ctx, *args, **kwargs)
        finally:
            release_context(ctx)

    def _run_alfs_sampling_on(
            self, ctx, config, all_images, dem_path, mask_path,
            alfs_folder, ground_resolution,
            coord_offset_x, coord_offset_y, target_epsg,
            crop_to_content, create_overviews, max_tile_size,
            frames_folder, sampling_rate, sampling_range,
            progress_fn, log_fn, cancel_check=None
    ):
        """Sampling-mode alfs: render one small integral image per central frame.

        Central frames are picked every `sampling_rate` frames across the filtered image
        list.  Each central frame's alfs blends the frames within
        [central - sampling_range, central + sampling_range].  Results are saved as
        alfs/sample_XXXXXX/tile_RR_CC.tif.
        """
        import math
        import cv2
        import numpy as np
        from pyrr import Quaternion, Vector3

        from alfspy.core.rendering import Resolution, Camera, CtxShot, TextureData
        from alfspy.core.rendering.renderer import Renderer
        from alfspy.core.util.geo import get_aabb
        from alfspy.render.render import (
            read_gltf, process_render_data
        )
        from .core.camera_pose import shot_pose
        from .core.ortho_tiling import ShotReach
        from .core.render_resources import release_renderer
        from .core import render_size

        if log_fn:
            log_fn("Loading DEM mesh (sampling mode)...")

        mesh_data, texture_data = read_gltf(dem_path)
        mesh_data, texture_data = process_render_data(mesh_data, texture_data)
        mesh_aabb = get_aabb(mesh_data.vertices)

        mask = None
        if mask_path and os.path.exists(mask_path):
            mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask_img is not None:
                mask = TextureData(CtxShot._cvt_img(mask_img))

        # Derive aspect ratio from the first available frame
        frame_aspect_ratio = 1.0
        for img_probe in all_images:
            probe_path = os.path.join(frames_folder, img_probe.get("imagefile", ""))
            if os.path.exists(probe_path):
                probe_img = cv2.imread(probe_path)
                if probe_img is not None:
                    frame_aspect_ratio = probe_img.shape[1] / probe_img.shape[0]
                    break
        if log_fn:
            log_fn(f"Frame aspect ratio: {frame_aspect_ratio:.4f}")

        # Determine central frames from the available frame indices
        all_frame_indices = sorted(img["_original_frame_idx"] for img in all_images)
        if not all_frame_indices:
            if log_fn:
                log_fn("No frames available for sampling mode")
            return

        min_frame = all_frame_indices[0]
        max_frame = all_frame_indices[-1]
        central_frames = list(range(min_frame, max_frame + 1, sampling_rate))

        if log_fn:
            log_fn(
                f"Sampling mode: {len(central_frames)} central frame(s), "
                f"rate={sampling_rate}, range=±{sampling_range}"
            )

        total = len(central_frames)

        for sample_i, central_frame in enumerate(central_frames):
            if cancel_check and cancel_check():
                if log_fn:
                    log_fn("Sampling cancelled by user")
                break

            # Select images within the neighboring range
            sample_images = [
                img for img in all_images
                if central_frame - sampling_range <=  # noqa: W503, W504
                img["_original_frame_idx"] <=  # noqa: W503, W504
                central_frame + sampling_range
            ]

            if not sample_images:
                if log_fn:
                    log_fn(f"  Sample {sample_i + 1}/{total} (frame {central_frame}): no images in range, skipping")
                continue

            if log_fn:
                log_fn(
                    f"  Sample {sample_i + 1}/{total}: central frame {central_frame}, "
                    f"{len(sample_images)} frames"
                )

            # Load shots for this sample
            shots = []
            default_fovy = 50.0
            for img_info in sample_images:
                image_file = img_info.get("imagefile")
                image_path = os.path.join(frames_folder, image_file)
                if not os.path.exists(image_path):
                    continue

                frame_idx = img_info.get("_original_frame_idx", 0)
                correction_data = self.get_correction_for_frame(frame_idx, config)
                correction_translation = correction_data["translation"]
                correction_rotation = correction_data["rotation"]

                rotation = img_info.get("rotation", [0, 0, 0])
                if len(rotation) not in (3, 4):
                    continue
                fovy = img_info.get("fovy", [default_fovy])
                fov_value = fovy[0] if isinstance(fovy, (list, tuple)) else fovy

                # One camera model for rendering and geo-referencing: the
                # corrected pose of core.camera_pose, no shot correction.
                camera_position, camera_rotation = shot_pose(
                    img_info, correction_translation, correction_rotation)

                try:
                    shot = CtxShot(
                        ctx, image_path, camera_position, camera_rotation,
                        fov_value, frame_aspect_ratio, None, lazy=True
                    )
                    shots.append(shot)
                except Exception as e:
                    if log_fn:
                        log_fn(f"    Warning: failed to load shot {image_file}: {e}")

            if not shots:
                if log_fn:
                    log_fn(f"  Sample {sample_i + 1}/{total}: no valid shots, skipping")
                continue

            # Compute local bounds from shot positions only (not mesh AABB)
            shot_positions = np.array([shot.camera.transform.position for shot in shots])
            padding = 10.0
            min_x = shot_positions[:, 0].min() - padding
            min_y = shot_positions[:, 1].min() - padding
            max_x = shot_positions[:, 0].max() + padding
            max_y = shot_positions[:, 1].max() + padding
            global_bounds = (min_x, min_y, max_x, max_y)

            width_meters = max_x - min_x
            height_meters = max_y - min_y
            width_pixels, height_pixels = render_size.resolve_render_size(
                width_meters, height_meters, ground_resolution, config)
            global_resolution = Resolution(width_pixels, height_pixels)

            center_x = (min_x + max_x) / 2.0
            center_y = (min_y + max_y) / 2.0
            center_z = float(mesh_aabb.p_max.z) + 100.0
            global_camera = Camera(
                orthogonal=True,
                orthogonal_size=(max_x - min_x, -(max_y - min_y)),
                position=Vector3([center_x, center_y, center_z], dtype='f4'),
                rotation=Quaternion(),
                near=0.1,
                far=10000.0
            )

            # Tile and render
            pixel_size_x = (max_x - min_x) / width_pixels
            pixel_size_y = (max_y - min_y) / height_pixels
            n_cols = math.ceil(width_pixels / max_tile_size)
            n_rows = math.ceil(height_pixels / max_tile_size)

            sample_prefix = f"sample_{central_frame:06d}"

            tiles = []
            for row in range(n_rows):
                ty = row * max_tile_size
                th = min(max_tile_size, height_pixels - ty)
                for col in range(n_cols):
                    tx = col * max_tile_size
                    tw = min(max_tile_size, width_pixels - tx)
                    tiles.append((row, col, tx, ty, tw, th))

            reach = ShotReach(shots, ground_z=float(mesh_aabb.p_min.z))
            for tile_i, (row, col, tx, ty, tw, th) in enumerate(tiles):
                tile_geo_bounds = (
                    min_x + tx * pixel_size_x,
                    max_y - (ty + th) * pixel_size_y,
                    min_x + (tx + tw) * pixel_size_x,
                    max_y - ty * pixel_size_y,
                )

                # A tile none of the sample's frames can see stays empty:
                # it is not rendered.
                tile_shots = reach.for_tile(tile_geo_bounds, log_fn)
                if not tile_shots:
                    continue

                tile_camera = self._create_tile_camera(
                    global_camera, global_bounds, global_resolution,
                    tx, ty, tw, th, Vector3, Camera
                )
                tile_res = Resolution(tw, th)

                renderer = Renderer(tile_res, ctx, tile_camera, mesh_data, texture_data)

                try:
                    tile_img = renderer.render_integral(
                        tile_shots, mask=mask, save=False, release_shots=False,
                        auto_contrast=True, alpha_threshold=0.5
                    )
                finally:
                    # all of it: the renderer's own release leaves the
                    # framebuffer's textures, one set per sample
                    release_renderer(renderer, log_fn)

                if crop_to_content:
                    tile_img, tile_geo_bounds = self._crop_to_content(tile_img, tile_geo_bounds)

                geo_bounds = (
                    tile_geo_bounds[0] + coord_offset_x,
                    tile_geo_bounds[1] + coord_offset_y,
                    tile_geo_bounds[2] + coord_offset_x,
                    tile_geo_bounds[3] + coord_offset_y,
                )

                has_content = (
                    tile_img[:, :, 3].max() > 0
                    if tile_img.ndim == 3 and tile_img.shape[2] == 4
                    else tile_img.max() > 0
                )
                if not has_content:
                    del tile_img
                    for shot in tile_shots:
                        if shot.tex is not None:
                            shot.tex.release()
                            shot.tex = None
                    continue

                tile_path = os.path.join(alfs_folder, f"{sample_prefix}_tile_{row:02d}_{col:02d}.tif")
                self._save_alfs(tile_img, tile_path, geo_bounds, target_epsg, create_overviews, log_fn)

                del tile_img

                # Free GPU textures for tile_shots only; unfiltered shots never
                # had their textures loaded, so there's nothing to release there.
                for shot in tile_shots:
                    if shot.tex is not None:
                        shot.tex.release()
                        shot.tex = None

            # Release shots for this sample (including CPU tex_data)
            for shot in shots:
                try:
                    shot.release()
                except Exception:
                    quiet.detail("A frame's image could not be released")

            if progress_fn:
                progress_fn(10 + int(((sample_i + 1) / total) * 85))

    def _run_alfs_alfspy(
            self, config, images, poses, dem_path, mask_path,
            output_file, ground_resolution,
            coord_offset_x, coord_offset_y, target_epsg,
            crop_to_content, create_overviews, max_tile_size,
            frames_folder, progress_fn, log_fn, cancel_check=None
    ):
        """Run alfs generation using alfspy rendering pipeline with tiling support."""
        import math
        import cv2
        import numpy as np
        from pyrr import Quaternion, Vector3

        # Import alfspy components
        from alfspy.core.rendering import Resolution, Camera, CtxShot, TextureData
        from alfspy.core.rendering.renderer import Renderer
        from alfspy.core.util.geo import get_aabb
        from alfspy.render.render import (
            read_gltf, process_render_data,
            release_all
        )
        from .core.camera_pose import shot_pose
        from .core.ortho_tiling import ShotReach
        from .core.render_context import make_render_context
        from .core.render_resources import release_renderer

        if log_fn:
            log_fn("Loading DEM mesh...")

        # 1. Load Mesh
        mesh_data, texture_data = read_gltf(dem_path)
        mesh_data, texture_data = process_render_data(mesh_data, texture_data)
        mesh_aabb = get_aabb(mesh_data.vertices)

        # 2. Setup Context & Mask
        ctx = make_render_context()
        mask = None
        if mask_path and os.path.exists(mask_path):
            if log_fn:
                log_fn(f"Loading mask from {mask_path}")
            mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask_img is not None:
                mask = TextureData(CtxShot._cvt_img(mask_img))

        # Derive aspect ratio from the first available frame
        frame_aspect_ratio = 1.0
        for img_probe in images:
            probe_path = os.path.join(frames_folder, img_probe.get("imagefile", ""))
            if os.path.exists(probe_path):
                probe_img = cv2.imread(probe_path)
                if probe_img is not None:
                    frame_aspect_ratio = probe_img.shape[1] / probe_img.shape[0]
                    break
        if log_fn:
            log_fn(f"Frame aspect ratio: {frame_aspect_ratio:.4f}")

        # 3. Load Shots with per-frame corrections
        if log_fn:
            log_fn(f"Loading {len(images)} shots...")

        shots = []
        default_fovy = 50.0

        for i, img_info in enumerate(images):
            # Check for cancellation
            if cancel_check and cancel_check():
                if log_fn:
                    log_fn("ALFS generation cancelled by user")
                raise CancelledException("ALFS generation cancelled")

            image_file = img_info.get("imagefile")
            image_path = os.path.join(frames_folder, image_file)

            if not os.path.exists(image_path):
                continue

            # Get frame-specific correction factors using original frame index
            frame_idx = img_info.get("_original_frame_idx", i)
            correction_data = self.get_correction_for_frame(frame_idx, config)
            correction_translation = correction_data["translation"]
            correction_rotation = correction_data["rotation"]

            rotation = img_info.get("rotation", [0, 0, 0])
            if len(rotation) not in (3, 4):
                continue
            fovy = img_info.get("fovy", [default_fovy])
            fov_value = fovy[0] if isinstance(fovy, (list, tuple)) else fovy

            # One camera model for rendering and geo-referencing: the
            # corrected pose of core.camera_pose, no shot correction.
            camera_position, camera_rotation = shot_pose(
                img_info, correction_translation, correction_rotation)

            try:
                shot = CtxShot(
                    ctx, image_path, camera_position, camera_rotation,
                    fov_value, frame_aspect_ratio, None, lazy=True
                )
                shots.append(shot)
            except Exception as e:
                if log_fn:
                    log_fn(f"Warning: Failed to load shot {image_file}: {e}")

            if progress_fn and i % 50 == 0:
                progress_fn(10 + int((i / len(images)) * 10))

        if not shots:
            raise RuntimeError("No valid shots loaded")

        # 4. Compute Global Bounds (Merging Mesh AABB + Shot AABB)
        # Using the helper logic from orthomosaic.py
        shot_positions = np.array([shot.camera.transform.position for shot in shots])

        padding = 10.0
        min_x = min(shot_positions[:, 0].min(), float(mesh_aabb.p_min.x)) - padding
        min_y = min(shot_positions[:, 1].min(), float(mesh_aabb.p_min.y)) - padding
        max_x = max(shot_positions[:, 0].max(), float(mesh_aabb.p_max.x)) + padding
        max_y = max(shot_positions[:, 1].max(), float(mesh_aabb.p_max.y)) + padding

        global_bounds = (min_x, min_y, max_x, max_y)

        # 6. Compute Resolution & Camera
        from .core import render_size

        width_meters = max_x - min_x
        height_meters = max_y - min_y
        width_pixels, height_pixels = render_size.resolve_render_size(
            width_meters, height_meters, ground_resolution, config)

        global_resolution = Resolution(width_pixels, height_pixels)

        if log_fn:
            log_fn(f"Output resolution: {width_pixels} x {height_pixels}")
            log_fn(f"Global bounds: X[{min_x:.1f}, {max_x:.1f}] Y[{min_y:.1f}, {max_y:.1f}]")
            if render_size.uses_fixed_size(config):
                log_fn(f"Effective ground resolution: "
                       f"{width_meters / width_pixels:.4f} x "
                       f"{height_meters / height_pixels:.4f} m/px")

        # Create global camera (using logic from orthomosaic.py)
        center_x = (min_x + max_x) / 2.0
        center_y = (min_y + max_y) / 2.0
        center_z = float(mesh_aabb.p_max.z) + 100.0  # Height above terrain

        ortho_width = max_x - min_x
        ortho_height = -(max_y - min_y)  # Negative for GeoTIFF Y-axis orientation

        global_camera = Camera(
            orthogonal=True,
            orthogonal_size=(ortho_width, ortho_height),
            position=Vector3([center_x, center_y, center_z], dtype='f4'),
            rotation=Quaternion(),  # Looking down
            near=0.1,
            far=10000.0
        )

        # 7. Render tiles and save each as an individual GeoTIFF
        output_dir = os.path.dirname(output_file)
        pixel_size_x = (max_x - min_x) / width_pixels
        pixel_size_y = (max_y - min_y) / height_pixels

        n_cols = math.ceil(width_pixels / max_tile_size)
        n_rows = math.ceil(height_pixels / max_tile_size)

        tiles = []
        for row in range(n_rows):
            ty = row * max_tile_size
            th = min(max_tile_size, height_pixels - ty)
            for col in range(n_cols):
                tx = col * max_tile_size
                tw = min(max_tile_size, width_pixels - tx)
                tiles.append((row, col, tx, ty, tw, th))

        if log_fn:
            log_fn(f"Processing {len(tiles)} tile(s) ({n_rows}x{n_cols} grid)...")

        # Bounded LRU of shots whose CPU-side image (tex_data, a float32 RGBA
        # array - ~33 MB at 1080p, ~130 MB at 4K) is kept resident.  Previously
        # tex_data was retained for every shot ever touched, so RAM grew without
        # bound as tiles were processed and eventually OOM'd on large flights.
        # We now keep only the most-recently-used shots cached; overlapping
        # neighbour tiles still hit the cache, while distant shots are evicted
        # and re-read from disk on demand.
        from collections import OrderedDict
        cpu_cache_size = int(config.get("alfs_cpu_cache_size", 32))
        cpu_cache = OrderedDict()  # id(shot) -> shot, ordered oldest-first
        if log_fn:
            log_fn(f"CPU image cache: up to {cpu_cache_size} shots resident (alfs_cpu_cache_size)")

        def _reclaim_cpu(used_shots):
            """Release GPU textures for the tile's shots, then trim the CPU cache.

            GPU textures are always freed (VRAM is scarce).  Each shot with
            resident CPU data is marked most-recently-used; shots beyond
            cpu_cache_size are evicted and their tex_data freed.
            """
            for shot in used_shots:
                if shot.tex is not None:
                    shot.tex.release()
                    shot.tex = None
                if shot.tex_data is not None:
                    key = id(shot)
                    cpu_cache.pop(key, None)
                    cpu_cache[key] = shot  # re-insert as newest
            while len(cpu_cache) > cpu_cache_size:
                _, old = cpu_cache.popitem(last=False)
                # shot.release() permanently disables the shot, so free the
                # CPU-side buffers directly instead.
                old.tex_data = None
                old._tex_gen_input = None

        # Which frames can see which tile, worked out once. The mosaic
        # spans the whole DEM: away from the flight no frame sees a tile, and
        # such a tile is not rendered. It used to get every frame of the
        # flight - read, uploaded, rendered - to come out empty.
        reach = ShotReach(shots, ground_z=float(mesh_aabb.p_min.z))
        unseen = 0

        try:
            for i, (row, col, tx, ty, tw, th) in enumerate(tiles):
                if cancel_check and cancel_check():
                    break

                # Tile geo bounds (before coord offset)
                tile_geo_bounds = (
                    min_x + tx * pixel_size_x,
                    max_y - (ty + th) * pixel_size_y,
                    min_x + (tx + tw) * pixel_size_x,
                    max_y - ty * pixel_size_y,
                )

                # Only upload GPU textures for shots whose footprint overlaps
                # this tile - reduces peak VRAM from ~2.7 GB (all shots) to the
                # few shots that actually cover the tile (~2-6 typically).
                tile_shots = reach.for_tile(tile_geo_bounds, log_fn)
                if not tile_shots:
                    unseen += 1
                    if progress_fn:
                        progress_fn(20 + int(((i + 1) / len(tiles)) * 70))
                    continue

                tile_camera = self._create_tile_camera(
                    global_camera, global_bounds, global_resolution,
                    tx, ty, tw, th, Vector3, Camera
                )

                tile_res = Resolution(tw, th)

                renderer = Renderer(tile_res, ctx, tile_camera, mesh_data, texture_data)

                try:
                    # Pass tile_shots list directly - re-iterable across tiles and
                    # CtxShot.tex_use() handles lazy loading, so AsyncShotLoader
                    # (which spawns 12 threads and is one-shot) is not needed.
                    tile_img = renderer.render_integral(
                        tile_shots, mask=mask, save=False, release_shots=False,
                        auto_contrast=True, alpha_threshold=0.5
                    )
                finally:
                    # all of it: the renderer's own release leaves the
                    # framebuffer's textures - 24 bytes a pixel, per tile
                    release_renderer(renderer, log_fn)

                if crop_to_content:
                    tile_img, tile_geo_bounds = self._crop_to_content(tile_img, tile_geo_bounds)

                geo_bounds = (
                    tile_geo_bounds[0] + coord_offset_x,
                    tile_geo_bounds[1] + coord_offset_y,
                    tile_geo_bounds[2] + coord_offset_x,
                    tile_geo_bounds[3] + coord_offset_y,
                )

                has_content = (
                    tile_img[:, :, 3].max() > 0
                    if tile_img.ndim == 3 and tile_img.shape[2] == 4
                    else tile_img.max() > 0
                )
                if not has_content:
                    if log_fn:
                        log_fn(f"Skipping empty tile ({row}, {col})")
                    del tile_img
                    _reclaim_cpu(tile_shots)
                    if progress_fn:
                        progress_fn(20 + int(((i + 1) / len(tiles)) * 70))
                    continue

                tile_path = os.path.join(output_dir, f"tile_{row:02d}_{col:02d}.tif")
                if log_fn:
                    log_fn(f"Saving tile ({row}, {col}) to {os.path.basename(tile_path)}")

                self._save_alfs(tile_img, tile_path, geo_bounds, target_epsg, create_overviews, log_fn)

                if progress_fn:
                    progress_fn(20 + int(((i + 1) / len(tiles)) * 70))

                del tile_img

                # Free GPU textures for the shots used in this tile so VRAM is
                # released before the next Renderer (FBO + mesh re-upload) is
                # allocated, and trim the bounded CPU cache so RAM stays capped.
                _reclaim_cpu(tile_shots)

            if unseen and log_fn:
                log_fn(f"{unseen} of {len(tiles)} tile(s) lie where no frame "
                       "sees the ground: not rendered")
        finally:
            release_all(ctx, shots)

    def _run_alfs_simple(
            self, config, images, poses, dem_path, mask_path,
            output_file, ground_resolution,
            coord_offset_x, coord_offset_y, target_epsg,
            crop_to_content, create_overviews,
            frames_folder, progress_fn, log_fn, cancel_check=None
    ):
        """Simplified alfs generation without alfspy.

        This method creates a basic mosaic by projecting frames
        based on their GPS positions and orientations.
        """
        import cv2
        import numpy as np
        import math

        if log_fn:
            log_fn("Using simplified alfs generation...")

        # Collect all image positions (with corrections applied)
        positions = []
        valid_images = []

        for i, img_info in enumerate(images):
            location = list(img_info.get("location", [0, 0, 0]))

            # Apply frame-specific correction for bounds calculation
            frame_idx = img_info.get("_original_frame_idx", i)
            correction = self.get_correction_for_frame(frame_idx, config)
            cor_translation = correction["translation"]
            location[0] += cor_translation.get('x', 0)
            location[1] += cor_translation.get('y', 0)
            location[2] += cor_translation.get('z', 0)

            # Accept any location (even 0,0 might be valid for local coords)
            positions.append((location[0], location[1], location[2]))
            valid_images.append(img_info)

        if len(positions) == 0:
            raise RuntimeError("No valid image positions found")

        positions = np.array(positions)

        if log_fn:
            log_fn(f"Processing {len(valid_images)} images")
            log_fn(f"Position range: X=[{positions[:, 0].min():.2f}, {positions[:, 0].max():.2f}], "
                   f"Y=[{positions[:, 1].min():.2f}, {positions[:, 1].max():.2f}], "
                   f"Z=[{positions[:, 2].min():.2f}, {positions[:, 2].max():.2f}]")

        # Compute bounds with padding
        padding = 50.0  # meters
        min_x = positions[:, 0].min() - padding
        max_x = positions[:, 0].max() + padding
        min_y = positions[:, 1].min() - padding
        max_y = positions[:, 1].max() + padding

        if log_fn:
            log_fn(f"Canvas bounds: X=[{min_x:.2f}, {max_x:.2f}], Y=[{min_y:.2f}, {max_y:.2f}]")

        # Compute output size (memory-capped)
        from .core import render_size

        width_meters = max_x - min_x
        height_meters = max_y - min_y
        width_pixels, height_pixels = render_size.resolve_render_size(
            width_meters, height_meters, ground_resolution, config, max_dim=16384)

        # Frame placement below works in a single scalar m/px, so derive it back
        # from the resolved raster size: it is the authority once a fixed size
        # was requested or the memory cap kicked in, and in plain
        # ground-resolution mode this only undoes the rounding-up above.
        ground_resolution = max(width_meters / width_pixels,
                                height_meters / height_pixels)

        if log_fn:
            log_fn(f"Output size: {width_pixels} x {height_pixels} pixels "
                   f"({ground_resolution:.4f} m/px)")

        if progress_fn:
            progress_fn(30)

        # Create output canvas (use float for accumulation)
        canvas = np.zeros((height_pixels, width_pixels, 4), dtype=np.float32)
        count_map = np.zeros((height_pixels, width_pixels), dtype=np.float32)

        # Estimate footprint size based on altitude and FOV
        default_altitude = 50.0  # meters
        default_fov = 50.0  # degrees

        images_placed = 0

        for i, img_info in enumerate(valid_images):
            # Check for cancellation
            if cancel_check and cancel_check():
                if log_fn:
                    log_fn("ALFS generation cancelled by user")
                raise CancelledException("ALFS generation cancelled")

            image_file = img_info.get("imagefile")
            image_path = os.path.join(frames_folder, image_file)

            if not os.path.exists(image_path):
                if log_fn and i < 3:
                    log_fn(f"Warning: Image not found: {image_file}")
                continue

            # Load image
            img = cv2.imread(image_path)
            if img is None:
                if log_fn and i < 3:
                    log_fn(f"Warning: Could not read: {image_file}")
                continue

            # Convert from BGR to RGBA
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
            img[:, :, 3] = 255

            # Get position and apply frame-specific correction
            frame_idx = img_info.get("_original_frame_idx", i)
            correction = self.get_correction_for_frame(frame_idx, config)
            cor_translation = correction["translation"]

            location = list(img_info.get("location", [0, 0, 0]))
            location[0] += cor_translation.get('x', 0)
            location[1] += cor_translation.get('y', 0)
            location[2] += cor_translation.get('z', 0)
            altitude = abs(location[2]) if location[2] != 0 else default_altitude

            # Get FOV
            fovy = img_info.get("fovy", [default_fov])
            fov_value = fovy[0] if isinstance(fovy, (list, tuple)) else fovy

            # Estimate footprint size
            footprint_y = 2 * altitude * math.tan(math.radians(fov_value / 2))
            aspect = img.shape[1] / img.shape[0]
            footprint_x = footprint_y * aspect

            # Calculate pixel position (center of image)
            px = int((location[0] - min_x) / ground_resolution)
            py = int((max_y - location[1]) / ground_resolution)  # Flip Y

            # Calculate output size for this frame
            out_w = int(footprint_x / ground_resolution)
            out_h = int(footprint_y / ground_resolution)

            # Clamp to reasonable sizes
            out_w = max(10, min(out_w, width_pixels // 2))
            out_h = max(10, min(out_h, height_pixels // 2))

            # Resize image
            resized = cv2.resize(img, (out_w, out_h)).astype(np.float32)

            # Calculate placement bounds (centered on camera position)
            x1 = max(0, px - out_w // 2)
            y1 = max(0, py - out_h // 2)
            x2 = min(width_pixels, x1 + out_w)
            y2 = min(height_pixels, y1 + out_h)

            # Calculate source region (if clipped)
            sx1 = max(0, (out_w // 2) - px) if px < out_w // 2 else 0
            sy1 = max(0, (out_h // 2) - py) if py < out_h // 2 else 0
            sx2 = sx1 + (x2 - x1)
            sy2 = sy1 + (y2 - y1)

            if x1 < x2 and y1 < y2 and sx1 < sx2 and sy1 < sy2 and sx2 <= out_w and sy2 <= out_h:
                try:
                    region = resized[sy1:sy2, sx1:sx2]

                    # Integral: accumulate for averaging across overlapping frames
                    current_count = count_map[y1:y2, x1:x2]
                    for c in range(4):
                        canvas[y1:y2, x1:x2, c] = (
                            canvas[y1:y2, x1:x2, c] * current_count + region[:, :, c]
                        ) / (current_count + 1)
                    count_map[y1:y2, x1:x2] += 1

                    images_placed += 1
                except Exception as e:
                    if log_fn and images_placed < 3:
                        log_fn(f"Warning: Error placing image {i}: {e}")

            if progress_fn and i % 20 == 0:
                progress = 30 + int((i / len(valid_images)) * 50)
                progress_fn(min(progress, 80))

        if log_fn:
            log_fn(f"Placed {images_placed} images on canvas")

        if progress_fn:
            progress_fn(80)

        # Convert to uint8 if needed
        result = canvas.astype(np.uint8)

        # Diagnostic: check result
        if log_fn:
            log_fn(f"Result shape: {result.shape}, min={result.min()}, max={result.max()}")
            non_zero = np.sum(result[:, :, 3] > 0)
            log_fn(f"Non-transparent pixels: {non_zero} / {result.shape[0] * result.shape[1]}")

        global_bounds = (min_x, min_y, max_x, max_y)

        # Crop to content if requested
        if crop_to_content:
            if log_fn:
                log_fn("Cropping to content area...")
            result, global_bounds = self._crop_to_content(result, global_bounds)

        # Apply coordinate offsets
        geo_bounds = (
            global_bounds[0] + coord_offset_x,
            global_bounds[1] + coord_offset_y,
            global_bounds[2] + coord_offset_x,
            global_bounds[3] + coord_offset_y
        )

        if progress_fn:
            progress_fn(85)

        # Save output
        self._save_alfs(
            result, output_file, geo_bounds, target_epsg,
            create_overviews, log_fn
        )

        if progress_fn:
            progress_fn(95)

    def _crop_to_content(self, image, bounds):
        """Crop image to the non-empty bounding box (core.ortho_tiling)."""
        from .core.ortho_tiling import crop_to_content
        return crop_to_content(image, bounds)

    def _save_alfs(
            self, image, output_file, bounds, crs_epsg,
            create_overviews, log_fn
    ):
        """Save alfs image with georeferencing."""
        import numpy as np

        height, width = image.shape[:2]
        min_x, min_y, max_x, max_y = bounds

        # Ensure image is uint8
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        # Check if image has content
        if log_fn:
            log_fn(f"Saving image: {width}x{height}, dtype={image.dtype}")
            if len(image.shape) == 3:
                for i in range(min(4, image.shape[2])):
                    band = image[:, :, i]
                    log_fn(f"  Band {i}: min={band.min()}, max={band.max()}, mean={band.mean():.1f}")

        # Try to use rasterio for GeoTIFF
        try:
            import rasterio
            from rasterio.transform import from_bounds

            transform = from_bounds(min_x, min_y, max_x, max_y, width, height)

            # Determine number of bands
            if len(image.shape) == 2:
                count = 1
                image = image[:, :, np.newaxis]
            else:
                count = image.shape[2]

            profile = {
                'driver': 'GTiff',
                'dtype': image.dtype,
                'width': width,
                'height': height,
                'count': count,
                'transform': transform,
                'compress': 'lzw',
            }

            # Try to set CRS using pyproj first (avoids PROJ database conflicts in QGIS)
            try:
                from pyproj import CRS as PyprojCRS
                pyproj_crs = PyprojCRS.from_epsg(crs_epsg)
                # Use WKT string which is more portable
                from rasterio.crs import CRS as RasterioCRS
                profile['crs'] = RasterioCRS.from_wkt(pyproj_crs.to_wkt())
                if log_fn:
                    log_fn(f"CRS set using pyproj: EPSG:{crs_epsg}")
            except Exception as e1:
                if log_fn:
                    log_fn(f"Warning: pyproj CRS failed: {e1}")
                # Try rasterio directly as fallback
                try:
                    from rasterio.crs import CRS as RasterioCRS
                    profile['crs'] = RasterioCRS.from_epsg(crs_epsg)
                except Exception as e2:
                    if log_fn:
                        log_fn(f"Warning: rasterio CRS also failed: {e2}")
                        log_fn("GeoTIFF will be saved without embedded CRS - use .prj file")

            if width > 256 and height > 256:
                profile['tiled'] = True
                profile['blockxsize'] = 256
                profile['blockysize'] = 256

            if log_fn:
                log_fn(f"Saving GeoTIFF to {output_file}")

            with rasterio.open(output_file, 'w', **profile) as dst:
                for i in range(count):
                    dst.write(image[:, :, i], i + 1)

                if count == 4:
                    dst.descriptions = ('Red', 'Green', 'Blue', 'Alpha')
                elif count == 3:
                    dst.descriptions = ('Red', 'Green', 'Blue')

                if create_overviews:
                    if log_fn:
                        log_fn("Creating overviews...")
                    try:
                        overview_levels = [2, 4, 8, 16]
                        dst.build_overviews(overview_levels, rasterio.enums.Resampling.average)
                    except Exception as e:
                        if log_fn:
                            log_fn(f"Warning: Could not create overviews: {e}")

            # Always save world file as backup
            self._save_world_file(output_file, bounds, width, height)

            # Always save PRJ file for CRS (as backup and for compatibility)
            self._save_prj_file(output_file, crs_epsg, log_fn)

            if log_fn:
                log_fn("GeoTIFF saved successfully")

        except ImportError:
            # Fall back to OpenCV + world file
            if log_fn:
                log_fn("rasterio not available, saving with world file")

            self._save_with_worldfile(image, output_file, bounds, crs_epsg, log_fn)
        except Exception as e:
            if log_fn:
                log_fn(f"Warning: GeoTIFF save failed ({e}), falling back to world file")
            self._save_with_worldfile(image, output_file, bounds, crs_epsg, log_fn)

    def _save_with_worldfile(self, image, output_file, bounds, crs_epsg, log_fn):
        """Save image with world file (fallback method)."""
        import cv2

        height, width = image.shape[:2]
        min_x, min_y, max_x, max_y = bounds

        # Convert to BGR for OpenCV
        if len(image.shape) == 3 and image.shape[2] == 4:
            result_bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            result_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            result_bgr = image

        cv2.imwrite(output_file, result_bgr)

        # Save world file
        self._save_world_file(output_file, bounds, width, height)

        # Save PRJ file
        self._save_prj_file(output_file, crs_epsg, log_fn)

        if log_fn:
            log_fn("Image saved with world file")

    def _save_world_file(self, output_file, bounds, width, height):
        """Save a world file (.tfw) for georeferencing."""
        min_x, min_y, max_x, max_y = bounds

        # Determine world file extension
        if output_file.lower().endswith('.tif') or output_file.lower().endswith('.tiff'):
            world_file = output_file.rsplit('.', 1)[0] + '.tfw'
        elif output_file.lower().endswith('.png'):
            world_file = output_file.rsplit('.', 1)[0] + '.pgw'
        elif output_file.lower().endswith('.jpg') or output_file.lower().endswith('.jpeg'):
            world_file = output_file.rsplit('.', 1)[0] + '.jgw'
        else:
            world_file = output_file + '.wld'

        pixel_size_x = (max_x - min_x) / width
        pixel_size_y = -(max_y - min_y) / height  # Negative for Y

        with open(world_file, 'w') as f:
            f.write(f"{pixel_size_x:.10f}\n")
            f.write("0.0\n")
            f.write("0.0\n")
            f.write(f"{pixel_size_y:.10f}\n")
            f.write(f"{min_x + pixel_size_x / 2:.10f}\n")
            f.write(f"{max_y + pixel_size_y / 2:.10f}\n")

    def _save_prj_file(self, output_file, crs_epsg, log_fn):
        """Save a .prj file with CRS definition."""
        prj_file = output_file.rsplit('.', 1)[0] + '.prj'

        try:
            from pyproj import CRS
            crs = CRS.from_epsg(crs_epsg)
            with open(prj_file, 'w') as f:
                f.write(crs.to_wkt())
            if log_fn:
                log_fn(f"PRJ file saved: {prj_file}")
        except Exception as e:
            if log_fn:
                log_fn(f"Warning: Could not save PRJ file: {e}")

    @staticmethod
    def _collect_frame_geotiffs(geotiff_folder, use_all_frames=True,
                                start_frame=None, end_frame=None):
        """Collect exported frame GeoTIFFs ({idx:08d}.tiff), filtered by range.

        Non-frame rasters (e.g. a previous orthomosaic) are skipped because
        their file names are not plain frame indices.
        """
        candidates = []
        for f in sorted(os.listdir(geotiff_folder)):
            if not f.lower().endswith((".tif", ".tiff")):
                continue
            try:
                frame_idx = int(os.path.splitext(f)[0])
            except ValueError:
                continue
            if not use_all_frames:
                if start_frame is not None and frame_idx < start_frame:
                    continue
                if end_frame is not None and frame_idx > end_frame:
                    continue
            candidates.append(os.path.join(geotiff_folder, f))
        return candidates

    def run_orthomosaic(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Merge exported per-frame GeoTIFFs into a single true orthomosaic.

        Unlike the ALFS product (which renders an integral light-field image),
        this mosaics the individually orthorectified frame GeoTIFFs produced by
        :meth:`run_export_geotiffs`.  Overlapping pixels are resolved with the
        configured merge method (first/last/min/max/average).  Frames are
        selected by camera (thermal/RGB) and optionally restricted to a
        frame-index range.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        :param cancel_check: Callable returning True if the run was cancelled
        """
        try:
            # only asked for here, so that a missing rasterio is said at once
            import rasterio  # noqa: F401
            from rasterio.merge import merge as rio_merge  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"rasterio is required for orthomosaic generation.\n"
                f"Original error: {exc}"
            )

        camera_sel = config.get("ortho_camera", "T")
        camera_suffix = "t" if camera_sel == "T" else "w"
        camera_name = "Thermal" if camera_sel == "T" else "RGB"
        method = config.get("ortho_method", "first")
        use_all_frames = config.get("ortho_use_all_frames", True)
        start_frame = config.get("ortho_start_frame")
        end_frame = config.get("ortho_end_frame")
        nodata = config.get("ortho_nodata", 0)
        target_epsg = config.get("target_epsg", 32633)

        target_folder = config["target_folder"]
        geotiff_folder = os.path.join(target_folder, f"geotiffs_{camera_suffix}")

        if log_fn:
            log_fn(f"Building orthomosaic from {camera_name} frame GeoTIFFs...")
            log_fn(f"Merge mode: {method}")

        if not os.path.isdir(geotiff_folder):
            raise FileNotFoundError(
                f"GeoTIFF folder not found: {geotiff_folder}\n"
                f"Run 'Export Frames as GeoTIFF' for the {camera_name} camera first."
            )

        candidates = self._collect_frame_geotiffs(
            geotiff_folder, use_all_frames, start_frame, end_frame)

        if not candidates:
            raise RuntimeError(
                "No frame GeoTIFFs found for the selected range in "
                f"{geotiff_folder}."
            )

        out_folder = os.path.join(target_folder, f"orthomosaic_{camera_suffix}")
        self._write_orthomosaic(
            candidates, method, nodata, target_epsg,
            os.path.join(out_folder, "orthomosaic.tif"),
            progress_fn, log_fn, cancel_check)

    def _write_orthomosaic(self, candidates, method, nodata, target_epsg,
                           output_file, progress_fn=None, log_fn=None,
                           cancel_check=None):
        """Mosaic frame GeoTIFFs into *output_file* - the one implementation
        behind the flight's orthomosaic and the survey's (several flights).

        *candidates* are merged in the order given, which is what the
        ``first`` / ``last`` merge modes refer to.

        :return: ``(width, height, bands)`` of the mosaic
        """
        import rasterio
        from rasterio.merge import merge as rio_merge

        if log_fn:
            log_fn(f"Merging {len(candidates)} GeoTIFF(s)...")
        if progress_fn:
            progress_fn(10)

        # Open all datasets. The exports already share the target CRS, so no
        # reprojection is needed - we only capture a source CRS as a fallback.
        datasets = []
        source_crs = None
        try:
            for path in candidates:
                if cancel_check and cancel_check():
                    raise CancelledException("Orthomosaic generation cancelled")
                ds = rasterio.open(path)
                if source_crs is None and ds.crs is not None:
                    source_crs = ds.crs
                datasets.append(ds)

            if progress_fn:
                progress_fn(40)

            if method == "average":
                mosaic, out_transform = self._merge_orthomosaic_average(
                    datasets, nodata, rio_merge
                )
            else:
                mosaic, out_transform = rio_merge(datasets, method=method, nodata=nodata)
        finally:
            for d in datasets:
                d.close()

        if progress_fn:
            progress_fn(80)

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # Resolve the output CRS the same way the frame GeoTIFFs were written
        # (authoritatively from target_epsg), so the orthomosaic is tagged with
        # the exact CRS the pipeline georeferenced the frames in. Fall back to a
        # source raster's embedded CRS if target_epsg is missing/invalid.
        out_crs = None
        try:
            from pyproj import CRS as PyprojCRS
            from rasterio.crs import CRS as RasterioCRS
            if target_epsg:
                out_crs = RasterioCRS.from_wkt(PyprojCRS.from_epsg(target_epsg).to_wkt())
        except Exception:
            out_crs = None
        if out_crs is None:
            out_crs = source_crs
        if log_fn:
            log_fn(f"Output CRS: {out_crs.to_string() if out_crs else 'unknown'}")

        out_meta = {
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "count": mosaic.shape[0],
            "dtype": mosaic.dtype,
            "crs": out_crs,
            "transform": out_transform,
            "compress": "LZW",
            "tiled": True,
            "BIGTIFF": "IF_SAFER",
            "nodata": nodata,
        }
        with rasterio.open(output_file, "w", **out_meta) as dst:
            dst.write(mosaic)

        # Build overview pyramids for fast GIS rendering (non-fatal on failure).
        try:
            from rasterio.enums import Resampling as RioResampling
            with rasterio.open(output_file, "r+") as dst:
                dst.build_overviews([2, 4, 8, 16], RioResampling.average)
                dst.update_tags(ns="rio_overview", resampling="average")
        except Exception as exc:
            if log_fn:
                log_fn(f"Note: could not build overviews ({exc})")

        if log_fn:
            log_fn(
                f"Orthomosaic written to: {output_file} "
                f"({mosaic.shape[2]} x {mosaic.shape[1]} px, {mosaic.shape[0]} band(s))"
            )
        if progress_fn:
            progress_fn(100)
        return mosaic.shape[2], mosaic.shape[1], mosaic.shape[0]

    def _merge_orthomosaic_average(self, datasets, nodata, rio_merge):
        """Merge datasets by averaging overlapping pixels (core.ortho_tiling)."""
        from .core.ortho_tiling import merge_orthomosaic_average
        return merge_orthomosaic_average(datasets, nodata, rio_merge)

    def run_export_geotiffs(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Export each frame as an individual GeoTIFF.

        Uses the same alfspy projection pipeline as the alfs, with
        mask-polygon-derived bounds (like the FoV calculation) for accurate
        georeferencing.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """
        self._apply_render_selection(config, log_fn)
        import numpy as np
        import cv2

        from pyrr import Vector3, Quaternion

        try:
            from alfspy.core.rendering import Resolution, Camera, CtxShot, TextureData
            from alfspy.core.rendering.renderer import Renderer
            from alfspy.core.util.geo import get_aabb
            from alfspy.render.render import read_gltf, process_render_data, release_all
            from .core.render_context import make_render_context
            from .core.render_resources import release_renderer, release_shot
            from trimesh import Trimesh
        except ImportError as exc:
            raise ImportError(
                f"alfspy and trimesh are required for GeoTIFF export.\n"
                f"Original error: {exc}"
            )

        camera_sel = config.get("geotiff_camera", "T")
        camera_suffix = "t" if camera_sel == "T" else "w"
        camera_name = "Thermal" if camera_sel == "T" else "RGB"

        if log_fn:
            log_fn(f"Initializing GeoTIFF export for {camera_name} frames...")

        target_folder = config["target_folder"]
        dem_path = config["dem_path"]
        target_epsg = config.get("target_epsg", 32633)
        use_all_frames = config.get("alfs_use_all_frames", True)
        start_frame = config.get("alfs_start_frame") or 0
        end_frame_cfg = config.get("alfs_end_frame") or 999999
        ground_resolution = config.get("alfs_ground_resolution", 0.1)
        dem_metadata_path = config.get("alfs_dem_metadata_path")
        frame_step = config.get("alfs_frame_step", 1)
        mask_simplify_epsilon = config.get("geotiff_mask_simplify_epsilon", 2.0)
        # Shrink the valid footprint by this many pixels before saving. The
        # rendered footprint edge is an antialiased/interpolated fringe where
        # alpha > 0 but RGB has bled towards black, producing the dark rim
        # visible where frames overlap in the orthomosaic. Eroding the mask
        # drops that ring to nodata. 0 disables the erosion.
        edge_erosion_px = int(config.get("geotiff_edge_erosion_px", 2))

        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        from .core import render_size

        if log_fn:
            log_fn(render_size.describe(config, ground_resolution))

        if progress_fn:
            progress_fn(2)

        # Load poses
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        if not os.path.exists(poses_file):
            raise FileNotFoundError(f"poses_{camera_suffix}.json not found at {poses_file}")
        with open(poses_file, 'r') as f:
            poses = json.load(f)
        all_images = poses.get("images", [])
        if not all_images:
            raise RuntimeError("No images found in poses.json")
        if log_fn:
            log_fn(f"Found {len(all_images)} images in poses.json")

        # Build frame index list
        frame_indices = [
            i for i in range(len(all_images))
            if use_all_frames or (start_frame <= i <= end_frame_cfg)
        ]
        if frame_step > 1:
            frame_indices = frame_indices[::frame_step]
        # no GeoTIFF for a frozen frame - and so none in the orthomosaic
        # or the coverage map, which are built from these files
        frame_indices = _drop_duplicated(frame_indices, all_images, log_fn)
        if not frame_indices:
            raise RuntimeError("No frames to export after filtering")
        if log_fn:
            log_fn(f"Will export {len(frame_indices)} frames as GeoTIFF")

        if progress_fn:
            progress_fn(4)

        # Load DEM coordinate offset
        x_offset = y_offset = z_offset = 0.0
        dem_json_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
        if dem_metadata_path and os.path.exists(dem_metadata_path):
            dem_json_path = dem_metadata_path
        if os.path.exists(dem_json_path):
            with open(dem_json_path) as f:
                dem_json = json.load(f)
            origin = dem_json.get("origin", [0, 0, 0])
            x_offset, y_offset, z_offset = float(origin[0]), float(origin[1]), float(origin[2])
        if log_fn:
            log_fn(f"DEM origin: ({x_offset:.2f}, {y_offset:.2f}, {z_offset:.2f})")

        # Determine input resolution from first available frame
        input_resolution = None
        for img_info_probe in all_images:
            probe_path = os.path.join(frames_folder, img_info_probe.get("imagefile", ""))
            if os.path.exists(probe_path):
                probe_img = cv2.imread(probe_path)
                if probe_img is not None:
                    input_resolution = Resolution(probe_img.shape[1], probe_img.shape[0])
                    break
        if input_resolution is None:
            input_resolution = Resolution(1024, 1024)
        aspect_ratio = input_resolution.width / input_resolution.height
        if log_fn:
            log_fn(f"Input resolution: {input_resolution.width}x{input_resolution.height}")

        # Load mask polygon for bound calculation (same source as alfs mask)
        mask_filename = poses.get("mask")
        mask_file_path = os.path.join(target_folder, mask_filename) if mask_filename else None
        mask_polygon = None
        if mask_file_path and os.path.exists(mask_file_path):
            mask_polygon = self._extract_mask_polygon(mask_file_path, mask_simplify_epsilon, log_fn)
            if log_fn and mask_polygon:
                log_fn(f"Loaded mask polygon with {len(mask_polygon)} points")
        if not mask_polygon:
            w, h = input_resolution.width, input_resolution.height
            mask_polygon = [
                (0, 0), (w // 2, 0), (w, 0),
                (w, h // 2), (w, h),
                (w // 2, h), (0, h),
                (0, h // 2)
            ]
            if log_fn:
                log_fn("Using image corners as FoV polygon")

        # Create output folder (camera-specific)
        geotiff_folder = os.path.join(target_folder, f"geotiffs_{camera_suffix}")
        os.makedirs(geotiff_folder, exist_ok=True)

        if progress_fn:
            progress_fn(6)

        ctx = None
        try:
            # --- DEM mesh mode ---
            # Load DEM mesh
            if log_fn:
                log_fn(f"Loading DEM mesh from: {dem_path}")
            if not os.path.exists(dem_path):
                raise FileNotFoundError(f"DEM file not found: {dem_path}")

            mesh_data, texture_data = read_gltf(dem_path)
            # Build Trimesh for ray-casting before process_render_data modifies the data
            tri_mesh = Trimesh(vertices=mesh_data.vertices, faces=mesh_data.indices)
            mesh_data, texture_data = process_render_data(mesh_data, texture_data)
            mesh_aabb = get_aabb(mesh_data.vertices)

            if log_fn:
                log_fn(f"Mesh bounds: X[{mesh_aabb.p_min.x:.1f}, {mesh_aabb.p_max.x:.1f}] "
                       f"Y[{mesh_aabb.p_min.y:.1f}, {mesh_aabb.p_max.y:.1f}]")

            ctx = make_render_context()

            # Set up mask texture for rendering
            mask_texture = None
            if mask_file_path and os.path.exists(mask_file_path):
                mask_img_cv = cv2.imread(mask_file_path, cv2.IMREAD_UNCHANGED)
                if mask_img_cv is not None:
                    mask_texture = TextureData(CtxShot._cvt_img(mask_img_cv))

            # Orthographic camera Z: well above the highest terrain point
            ortho_cam_z = float(mesh_aabb.p_max.z) + 100.0

            if progress_fn:
                progress_fn(15)

            exported_count = 0
            total_frames = len(frame_indices)
            if log_fn:
                log_fn("Starting frame export...")

            for i, frame_idx in enumerate(frame_indices):
                if cancel_check and cancel_check():
                    if log_fn:
                        log_fn("GeoTIFF export cancelled by user")
                    raise CancelledException("GeoTIFF export cancelled")

                try:
                    img_info = all_images[frame_idx]
                    image_file = img_info.get("imagefile")
                    image_path = os.path.join(frames_folder, image_file)
                    if not os.path.exists(image_path):
                        if log_fn and i < 5:
                            log_fn(f"Warning: Image not found: {image_file}")
                        continue

                    fovy = img_info.get("fovy", [45.0])
                    if isinstance(fovy, (list, tuple)):
                        fovy = fovy[0]

                    # Per-frame corrections
                    correction_data = self.get_correction_for_frame(frame_idx, config)
                    cor_t = correction_data["translation"]
                    cor_r = correction_data["rotation"]
                    # One camera model for the footprint and the rendered
                    # texture: the corrected pose of core.camera_pose.
                    from .core.camera_pose import build_camera, shot_pose
                    proj_camera = build_camera(img_info, cor_t, cor_r,
                                               aspect_ratio=aspect_ratio)

                    # Project mask polygon → world coords → UTM bounds
                    georef_points = self._georeference_polygon(
                        mask_polygon, input_resolution, tri_mesh, proj_camera,
                        x_offset, y_offset, z_offset
                    )
                    valid_pts = [p for p in georef_points if p is not None]
                    if len(valid_pts) < 3:
                        if log_fn and i < 5:
                            log_fn(f"Warning: Insufficient mask hits for frame {frame_idx}")
                        continue

                    xs = [p[0] for p in valid_pts]
                    ys = [p[1] for p in valid_pts]
                    utm_min_x, utm_max_x = min(xs), max(xs)
                    utm_min_y, utm_max_y = min(ys), max(ys)
                    width_m = utm_max_x - utm_min_x
                    height_m = utm_max_y - utm_min_y
                    if width_m <= 0 or height_m <= 0:
                        continue

                    out_w, out_h = render_size.resolve_render_size(
                        width_m, height_m, ground_resolution, config,
                        max_dim=8000)

                    shot_position, shot_rotation = shot_pose(img_info, cor_t, cor_r)
                    shot = CtxShot(
                        ctx, image_path, shot_position, shot_rotation,
                        fovy, aspect_ratio, None, lazy=False
                    )

                    # Orthographic camera covering this frame's footprint (local DEM coords)
                    local_min_x = utm_min_x - x_offset
                    local_max_x = utm_max_x - x_offset
                    local_min_y = utm_min_y - y_offset
                    local_max_y = utm_max_y - y_offset
                    center_x = (local_min_x + local_max_x) / 2
                    center_y = (local_min_y + local_max_y) / 2
                    orthographic_camera = Camera(
                        orthogonal=True,
                        orthogonal_size=(local_max_x - local_min_x, local_max_y - local_min_y),
                        position=Vector3([center_x, center_y, ortho_cam_z], dtype='f4'),
                        rotation=Quaternion(),
                        near=0.1,
                        far=10000.0
                    )

                    # Render the frame as an orthophoto.
                    # Use ShotOnly mode so only pixels actually covered by this shot
                    # are returned - render_integral bleeds the DEM mesh texture into
                    # the background producing noise.
                    from alfspy.core.rendering import RenderResultMode
                    tile_res = Resolution(out_w, out_h)
                    renderer = Renderer(tile_res, ctx, orthographic_camera, mesh_data, texture_data)
                    try:
                        proj_results = list(renderer.project_shots_iter(
                            shot, RenderResultMode.ShotOnly,
                            release_shots=True, mask=mask_texture
                        ))
                    finally:
                        # One renderer per frame: released in full, and
                        # also when the frame fails. Its own release leaves
                        # the framebuffer's textures, which added up to the
                        # whole card over a flight.
                        release_renderer(renderer)
                        release_shot(shot)

                    if proj_results:
                        rendered = np.array(proj_results[0])  # copy: GPU buffer is read-only
                    else:
                        rendered = np.zeros((out_h, out_w, 4), dtype=np.uint8)

                    output_image = rendered[:, :, :3]
                    output_valid = rendered[:, :, 3] > 0

                    # Erode the valid footprint to remove the dark antialiased
                    # rim at the frame border (see geotiff_edge_erosion_px).
                    if edge_erosion_px > 0:
                        from .core.ortho_tiling import erode_valid_mask
                        output_valid = erode_valid_mask(output_valid, edge_erosion_px)

                    # Save GeoTIFF
                    utm_bounds = (utm_min_x, utm_min_y, utm_max_x, utm_max_y)
                    output_file = os.path.join(geotiff_folder, f"{frame_idx:08d}.tiff")
                    self._save_frame_geotiff(output_image, output_valid, utm_bounds, output_file, target_epsg)

                    if os.path.exists(output_file):
                        exported_count += 1

                except CancelledException:
                    raise
                except Exception as e:
                    if log_fn and i < 10:
                        import traceback
                        log_fn(f"Warning: Failed to export frame {frame_idx}: {e}")
                        if i < 3:
                            log_fn(traceback.format_exc())

                if progress_fn:
                    progress_fn(15 + int((i + 1) / total_frames * 80))

                if log_fn and (i + 1) % 50 == 0:
                    log_fn(f"Exported {exported_count}/{total_frames} frames so far...")

        finally:
            if ctx:
                release_all(ctx)

        if log_fn:
            log_fn(f"Frame export complete. {exported_count}/{total_frames} frames saved to: {geotiff_folder}")

        if progress_fn:
            progress_fn(100)

    def _save_frame_geotiff(self, image: 'np.ndarray', valid_mask: 'np.ndarray',  # noqa: F821
                            bounds: tuple, output_path: str, crs_epsg: int):
        """Save a single frame as a georeferenced GeoTIFF.

        :param image: Image array (H, W) or (H, W, C)
        :param valid_mask: Boolean mask for valid pixels
        :param bounds: (min_x, min_y, max_x, max_y) in CRS coordinates
        :param output_path: Output file path
        :param crs_epsg: EPSG code for coordinate reference system
        """
        import numpy as np

        min_x, min_y, max_x, max_y = bounds
        height, width = image.shape[:2]

        # Determine number of bands
        if len(image.shape) == 2:
            count = 1
            data = image[np.newaxis, :, :]
        else:
            count = image.shape[2]
            data = np.moveaxis(image, -1, 0)

        # Set nodata for invalid pixels
        nodata = 0
        for band in range(count):
            data[band][~valid_mask] = nodata

        # Try to use rasterio
        try:
            import rasterio
            from rasterio.transform import from_bounds

            transform = from_bounds(min_x, min_y, max_x, max_y, width, height)

            profile = {
                'driver': 'GTiff',
                'dtype': data.dtype,
                'width': width,
                'height': height,
                'count': count,
                'transform': transform,
                'compress': 'lzw',
                'nodata': nodata
            }

            # Set CRS
            try:
                from pyproj import CRS as PyprojCRS
                from rasterio.crs import CRS as RasterioCRS
                pyproj_crs = PyprojCRS.from_epsg(crs_epsg)
                profile['crs'] = RasterioCRS.from_wkt(pyproj_crs.to_wkt())
            except Exception:
                try:
                    from rasterio.crs import CRS as RasterioCRS
                    profile['crs'] = RasterioCRS.from_epsg(crs_epsg)
                except Exception:
                    quiet.problem(f"EPSG:{crs_epsg} could not be set as the GeoTIFF's CRS: it is written without one")

            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(data)

            # Save world file as backup
            self._save_world_file(output_path, bounds, width, height)

        except ImportError:
            # Fall back to OpenCV + world file
            import cv2

            if len(image.shape) == 3 and image.shape[2] == 3:
                result_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                result_bgr = image

            cv2.imwrite(output_path, result_bgr)
            self._save_world_file(output_path, bounds, width, height)
            self._save_prj_file(output_path, crs_epsg, None)

    # =========================================================================
    # SAM3 SEGMENTATION
    # =========================================================================

    def run_sam3_segmentation(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Run SAM3 text-prompt segmentation on the extracted frames.

        A thin, config-driven wrapper around :mod:`core.segmentation`, kept
        for scripts and tests that drive the pipeline by step name. The
        Segmentation tool in the toolbar is the interactive front end and
        adds point prompts and sequence tracking on top of the same core.

        Expects:
          config["target_folder"]
          config["sam3_local"] (bool, default False)
          config["sam3_api_key"] (Roboflow backend)
          config["hf_token"], config["sam3_model"], config["classification_device"]
              (local backend; the model defaults to facebook/sam3)
          config["sam3_prompts"] (list[str])
          config["sam3_confidence"] (float, default 0.5)

          Optional frame filters:
            sam3_use_all_frames, sam3_start_frame, sam3_end_frame, sam3_step
        """
        from .core import segmentation as seg

        camera = config.get("sam3_camera", "T")
        modality = "t" if camera == "T" else "w"
        target_folder = config["target_folder"]
        use_local = bool(config.get("sam3_local", False))
        api_key = config.get("sam3_api_key", "")
        prompts = [p for p in config.get("sam3_prompts", []) if p]

        if not use_local and not api_key:
            raise ValueError("Roboflow API key is required for SAM3 segmentation")
        if not prompts:
            raise ValueError("At least one text prompt is required for SAM3 segmentation")
        if int(config.get("sam3_step", 1)) < 1:
            raise ValueError("sam3_step must be >= 1")

        images = seg.pose_images(target_folder, modality)
        frames = seg.select_frames(
            len(images), bool(config.get("sam3_use_all_frames", True)),
            int(config.get("sam3_start_frame", 0)),
            int(config.get("sam3_end_frame", 999999)),
            int(config.get("sam3_step", 1)),
            exclude=seg.duplicated_frames(images))
        request = seg.SegmentationRequest(
            target_folder=target_folder, modality=modality,
            backend=seg.BACKEND_TRANSFORMERS if use_local else seg.BACKEND_ROBOFLOW,
            mode=seg.MODE_IMAGE, frames=frames, texts=prompts,
            confidence=float(config.get("sam3_confidence", 0.5)),
            model=config.get("sam3_model", ""), api_key=api_key,
            hf_token=config.get("hf_token", ""),
            device=config.get("classification_device", "auto"),
            models_dir=self._get_default_model_dir())

        try:
            results = seg.run_segmentation(
                request, progress_fn=progress_fn, log_fn=log_fn,
                cancel_check=cancel_check)
        except seg.CancelledError as exc:
            raise CancelledException(str(exc)) from exc

        output_file = seg.SegmentationStore(target_folder, modality).save_pixel(results)
        if log_fn:
            log_fn(f"Results saved to: {output_file}")

    def run_sam3_georeference(self, config: Dict[str, Any], progress_fn=None, log_fn=None, cancel_check=None):
        """Geo-reference SAM3 segmentation masks.

        Converts pixel polygon coordinates to world coordinates using the same
        projection pipeline as FoV calculation.

        :param config: Configuration dictionary
        :param progress_fn: Progress callback function
        :param log_fn: Logging callback function
        """

        from trimesh import Trimesh

        from alfspy.core.rendering import Resolution
        from alfspy.render.render import read_gltf, process_render_data, release_all
        from bambi.util.projection_util import label_to_world_coordinates

        # Camera selection for dual-input mode
        camera = config.get("sam3_camera", "T")
        camera_suffix = "t" if camera == "T" else "w"
        camera_name = "Thermal" if camera == "T" else "RGB"

        target_folder = config["target_folder"]
        dem_path = config["dem_path"]

        # Set frames folder based on camera selection
        frames_folder = os.path.join(target_folder, f"frames_{camera_suffix}")

        if log_fn:
            log_fn(f"Starting SAM3 geo-referencing for {camera_name} frames...")

        # Load pixel segmentation results (camera-specific folder)
        segmentation_folder = os.path.join(target_folder, f"segmentation_{camera_suffix}")
        pixel_file = os.path.join(segmentation_folder, "segmentation_pixel.json")

        if not os.path.exists(pixel_file):
            raise FileNotFoundError("Pixel segmentation not found - run SAM3 segmentation first")

        with open(pixel_file, 'r', encoding='utf-8') as f:
            pixel_results = json.load(f)

        if not pixel_results:
            raise ValueError("No segmentation results found")

        if log_fn:
            log_fn(f"Loaded {len(pixel_results)} frame results")

        # Load DEM metadata
        dem_json_path = dem_path.replace(".gltf", ".json").replace(".glb", ".json")
        with open(dem_json_path, 'r') as f:
            dem_json = json.load(f)
        self._say_if_the_mesh_is_shifted(dem_json, log_fn)

        x_offset = dem_json["origin"][0]
        y_offset = dem_json["origin"][1]
        z_offset = dem_json["origin"][2]

        # Load poses for selected camera
        poses_file = os.path.join(target_folder, f"poses_{camera_suffix}.json")
        with open(poses_file, 'r') as f:
            poses = json.load(f)
        self._say_if_headings_are_true_north(poses, config, log_fn)

        # Get input resolution from first extracted frame
        input_resolution = None
        first_image = poses["images"][0]
        first_image_file = first_image.get("imagefile", "")
        if first_image_file:
            first_image_path = os.path.join(frames_folder, first_image_file)
            if os.path.exists(first_image_path):
                import cv2
                img = cv2.imread(first_image_path)
                if img is not None:
                    input_resolution = Resolution(img.shape[1], img.shape[0])
                    if log_fn:
                        log_fn(f"Input resolution: {img.shape[1]}x{img.shape[0]}")

        if input_resolution is None:
            res_width = config.get("input_resolution_width", 640)
            res_height = config.get("input_resolution_height", 512)
            input_resolution = Resolution(res_width, res_height)
            if log_fn:
                log_fn(f"Using configured resolution: {res_width}x{res_height}")
        aspect_ratio = input_resolution.width / input_resolution.height

        if progress_fn:
            progress_fn(10)

        # Load DEM mesh
        ctx = None
        mesh_data = None
        texture_data = None
        tri_mesh = None
        georef_results = []
        failed_count = 0

        try:
            mesh_data, texture_data = read_gltf(dem_path)
            tri_mesh = Trimesh(vertices=mesh_data.vertices, faces=mesh_data.indices)
            mesh_data, texture_data = process_render_data(mesh_data, texture_data)

            total_frames = len(pixel_results)

            for idx, frame_result in enumerate(pixel_results):
                # Check for cancellation
                if cancel_check and cancel_check():
                    if log_fn:
                        log_fn("SAM3 geo-referencing cancelled by user")
                    raise CancelledException("SAM3 geo-referencing cancelled")

                frame_idx = frame_result['frame_idx']

                if frame_idx >= len(poses["images"]):
                    failed_count += 1
                    continue
                if poses["images"][frame_idx].get("duplicated"):
                    # masks of a frozen frame belong to an earlier position
                    failed_count += 1
                    continue

                # Get frame-specific correction factors
                correction = self.get_correction_for_frame(frame_idx, config)
                translation = correction["translation"]
                rotation = correction["rotation"]
                image_metadata = poses["images"][frame_idx]

                # Get camera for this frame - build_camera owns the rotation
                # convention, which depends on the installed alfspy version.
                from .core.camera_pose import build_camera
                camera = build_camera(image_metadata, translation, rotation,
                                      aspect_ratio=aspect_ratio)

                # Process each prompt's predictions
                georef_frame = {
                    'frame_idx': frame_idx,
                    'imagefile': frame_result.get('imagefile', ''),
                    'prompts': []
                }

                for prompt_data in frame_result.get('prompts', []):
                    georef_prompt = {
                        'prompt': prompt_data.get('prompt', ''),
                        'predictions': []
                    }
                    # The Segmentation tool tags each entry with its prompt
                    # kind and, for clicked or tracked objects, an id; both
                    # travel with the polygons so the layers can group by
                    # object rather than by frame.
                    for key in ('prompt_type', 'object_id'):
                        if key in prompt_data:
                            georef_prompt[key] = prompt_data[key]

                    for pred in prompt_data.get('predictions', []):
                        georef_pred = {
                            'confidence': pred.get('confidence', 0),
                            'world_polygons': []
                        }
                        if 'object_id' in pred:
                            georef_pred['object_id'] = pred['object_id']

                        # Process each polygon
                        for polygon in pred.get('polygons', []):
                            if not polygon:
                                continue

                            try:
                                # Flatten polygon points to label format [x1,y1,x2,y2,...]
                                if isinstance(polygon[0], (list, tuple)):
                                    # List of [x, y] points
                                    label_coords = []
                                    for pt in polygon:
                                        label_coords.extend([pt[0], pt[1]])
                                else:
                                    # Already flat
                                    label_coords = polygon

                                # Project to world coordinates
                                world_coords = label_to_world_coordinates(
                                    label_coords, input_resolution, tri_mesh, camera
                                )

                                if len(world_coords) > 0:
                                    # Apply offsets
                                    world_polygon = []
                                    for pt in world_coords:
                                        world_polygon.append([
                                            float(pt[0] + x_offset),
                                            float(pt[1] + y_offset),
                                            float(pt[2] + z_offset)
                                        ])
                                    georef_pred['world_polygons'].append(world_polygon)

                            except Exception:
                                failed_count += 1
                                continue

                        if georef_pred['world_polygons']:
                            georef_prompt['predictions'].append(georef_pred)

                    if georef_prompt['predictions']:
                        georef_frame['prompts'].append(georef_prompt)

                if georef_frame['prompts']:
                    georef_results.append(georef_frame)

                if progress_fn and idx % 10 == 0:
                    progress = 10 + int((idx / total_frames) * 85)
                    progress_fn(min(progress, 95))

        finally:
            if ctx:
                release_all(ctx)
            if mesh_data is not None:
                del mesh_data
            if texture_data is not None:
                del texture_data
            if tri_mesh is not None:
                del tri_mesh

        # Save geo-referenced results
        output_file = os.path.join(segmentation_folder, "segmentation_georef.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(georef_results, f, indent=2)

        # Count total predictions
        total_predictions = sum(
            len(p['predictions'])
            for r in georef_results
            for p in r['prompts']
        )

        if log_fn:
            log_fn(f"Geo-referenced {len(georef_results)} frames with {total_predictions} predictions")
            if failed_count > 0:
                log_fn(f"Warning: {failed_count} polygons failed to geo-reference")
            log_fn(f"Saved to: {output_file}")

        if progress_fn:
            progress_fn(100)
