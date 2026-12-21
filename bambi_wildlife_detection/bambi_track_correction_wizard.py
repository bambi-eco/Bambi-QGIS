# -*- coding: utf-8 -*-
"""
BAMBI Correction Wizard - the mode "Corresponding track positions"
==================================================================
A page of the Correction Wizard (``bambi_correction_wizard``), chosen on
its first view next to "Corresponding point" - where the user clicks the
same ground point on two frames. This mode needs no clicking: it uses
animals that stood still.

Each box of such an animal, sent from its frame's camera onto the terrain
model, should land on the one point where the animal stood. With a camera
recorded a little too high or turned a little, the boxes of one animal
land apart. The wizard finds the correction that brings them together
(``core.track_correction``):

1. **Tracks** - the tracks made in the picture (imported ones and hand
   labels; not those of a tracker that works on the ground, which agree
   with the present correction by construction), each with how far apart
   its boxes land. The user unticks the animals that walked.
2. **Find** - least squares over the ticked factors, for the whole flight
   or a frame range. The table then shows how far apart the boxes land
   with the correction found, and points at tracks that stay spread out.
3. **Refine** (optional) - the frames around each ticked animal are laid
   over each other as an ALFS integral, and the correction is searched
   that makes those integrals sharpest where the animals are
   (``core.sharpness_metrics``, after AutoCor). It reads the pictures
   instead of the boxes, so it can go beyond how well a box was drawn.
4. **Save** - into ``correction.json`` (with a backup), as the default
   correction or as a frame range.
"""

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from qgis.PyQt.QtCore import Qt, QPointF, QRectF, QThread, pyqtSignal
from qgis.PyQt.QtGui import QColor, QPainter, QPen
from qgis.PyQt.QtWidgets import (
    QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .core import flight_corrections as fc
from .core import quiet
from .core import sharpness_metrics as sm
from .core import track_correction as tc

COLUMNS = ("", "Track", "Species", "Source", "Boxes", "Frames",
           "Spread now (m)", "Spread found (m)", "Drift found (m)",
           "Sharper (x)", "")
(COL_USE, COL_TRACK, COL_SPECIES, COL_SOURCE, COL_BOXES, COL_FRAMES,
 COL_NOW, COL_FOUND, COL_DRIFT, COL_SHARPER, COL_NOTE) = range(len(COLUMNS))
_FLAG = Qt.ItemFlag
USE_FLAGS = _FLAG.ItemIsEnabled | _FLAG.ItemIsUserCheckable | _FLAG.ItemIsSelectable
#: What each factor is called next to its tick box.
FACTOR_LABELS = {"tx": "Shift x", "ty": "Shift y", "tz": "Height (z)",
                 "rx": "Pitch", "ry": "Roll", "rz": "Heading (yaw)"}
FACTOR_TIPS = {
    "tx": "A shift of the whole flight east-west. Animals that stood still "
          "cannot tell it: every box moves with the flight.",
    "ty": "A shift of the whole flight north-south. Animals that stood "
          "still cannot tell it: every box moves with the flight.",
    "tz": "How much higher or lower the camera really was. Too high a "
          "camera spreads an animal's boxes along the flight.",
    "rx": "A tilt of the camera forwards or backwards. Shows only where "
          "the flight turns - on one straight leg it looks like a shift.",
    "ry": "A tilt of the camera to the side. Shows only where the flight "
          "turns - on one straight leg it looks like a shift.",
    "rz": "A turn of the camera about the vertical: the compass's error.",
}


def _number(value: float, digits: int = 2) -> str:
    return "" if value is None or not math.isfinite(value) else \
        f"{value:.{digits}f}"


class _NumberItem(QTableWidgetItem):
    """A cell that sorts by its number."""

    def __init__(self, value, digits: int = 2):
        super().__init__(_number(value, digits) if isinstance(value, float)
                         else str(value))
        self.value = value if value is not None else float("nan")
        self.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        mine = self.value if isinstance(self.value, (int, float)) else 0
        theirs = getattr(other, "value", 0)
        if isinstance(mine, float) and math.isnan(mine):
            return False
        if isinstance(theirs, float) and math.isnan(theirs):
            return True
        return mine < theirs


# ---------------------------------------------------------------------------
# Where the boxes of one animal land
# ---------------------------------------------------------------------------

class GroundPlot(QWidget):
    """The boxes of one animal on the ground: where they land now (grey)
    and with the correction found (blue), joined in frame order. An animal
    that stood still is a small knot; one that walked is a line."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 220)
        self._now: Optional[np.ndarray] = None
        self._found: Optional[np.ndarray] = None
        self._title = ""

    def show_track(self, title: str, now, found) -> None:
        self._title = title
        self._now = None if now is None or not len(now) else np.asarray(now)
        self._found = None if found is None or not len(found) \
            else np.asarray(found)
        self.update()

    def clear(self) -> None:
        self.show_track("", None, None)

    def span(self) -> float:
        """The side of the square of ground that is drawn, in metres."""
        sets = [points[:, :2] - points[:, :2].mean(axis=0)
                for points in (self._now, self._found) if points is not None]
        if not sets:
            return 0.0
        reach = max(float(np.abs(points).max()) for points in sets)
        return 2.0 * max(reach * 1.15, 1.0)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(250, 250, 250))
        side = min(self.width(), self.height()) - 16
        left = (self.width() - side) / 2.0
        top = (self.height() - side) / 2.0
        painter.setPen(QPen(QColor(200, 200, 200)))
        painter.drawRect(QRectF(left, top, side, side))
        span = self.span()
        if span <= 0.0:
            painter.setPen(QColor(130, 130, 130))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Select a track")
            return
        scale = side / span
        centre = QPointF(left + side / 2.0, top + side / 2.0)

        # every set about its own middle: what matters is how far apart
        # the boxes of the animal are, not where the animal is
        for points, colour in ((self._now, QColor(150, 150, 150)),
                               (self._found, QColor(40, 110, 200))):
            if points is None:
                continue
            offsets = points[:, :2] - points[:, :2].mean(axis=0)
            screen = [QPointF(centre.x() + x * scale, centre.y() - y * scale)
                      for x, y in offsets]
            painter.setPen(QPen(colour, 1.2))
            for a, b in zip(screen, screen[1:]):
                painter.drawLine(a, b)
            painter.setBrush(colour)
            for point in screen:
                painter.drawEllipse(point, 3.0, 3.0)

        # a metre, for scale
        metres = 1.0 if span < 15 else (5.0 if span < 60 else 20.0)
        painter.setPen(QPen(QColor(60, 60, 60), 2.0))
        y = top + side - 10.0
        painter.drawLine(QPointF(left + 10.0, y),
                         QPointF(left + 10.0 + metres * scale, y))
        painter.setPen(QColor(60, 60, 60))
        painter.drawText(QPointF(left + 10.0, y - 4.0), f"{metres:g} m")
        painter.drawText(QPointF(left + 8.0, top + 16.0), self._title)


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

class _SolveWorker(QThread):
    """Runs ``track_correction.solve`` off the GUI thread."""

    solved = pyqtSignal(object)             # Solution
    failed = pyqtSignal(str)
    step = pyqtSignal(int, float)

    def __init__(self, job: dict, parent=None):
        super().__init__(parent)
        self.job = job
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        job = self.job
        try:
            self.solved.emit(tc.solve(
                job["tracks"], job["projector"], job["correction"],
                entry=job["entry"], active=job["active"],
                frames=job["frames"], should_stop=lambda: self._stop,
                progress=self.step.emit))
        except tc.TrackCorrectionError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - told to the user
            quiet.problem("Finding the correction from the tracks failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

class TrackCorrectionPage(QWidget):
    """Finds a flight's correction from animals that stood still.

    The wizard hands over the terrain model once it has loaded it
    (:meth:`set_terrain`) and calls :meth:`activate` when the mode is
    chosen; the tracks are read then, not before.
    """

    #: path of the correction file that was written
    correctionFileSaved = pyqtSignal(str)
    #: the user wants to go back to choosing the mode
    backRequested = pyqtSignal()
    #: the user is done with the wizard
    closeRequested = pyqtSignal()

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self._config = dict(config or {})
        self._target = (self._config.get("target_folder") or "").strip()
        self._projector = None
        self._dem = None
        self._caster = None
        self._tracks: List[tc.Track] = []
        self._now: Dict[int, tc.TrackFit] = {}
        self._found: Dict[int, tc.TrackFit] = {}
        #: how many times sharper each animal's integral became in the
        #: last sharpness search
        self._sharper: Dict[int, float] = {}
        self._solution: Optional[tc.Solution] = None
        #: the correction as it is on file (or in the panel), and the one
        #: with what was found - saved only when the user says so
        self._correction = self._read_correction()
        self._proposal: Optional[dict] = None
        self._entry: Optional[int] = None
        self._workers: List[QThread] = []
        self._solver = None
        self._refiner = None
        self._filling = False
        self._activated = False
        self._build()

    # ------------------------------------------------------------------
    # Set-up
    # ------------------------------------------------------------------

    def activate(self) -> None:
        """The mode was chosen: read the flight's tracks (once)."""
        if self._activated:
            return
        self._activated = True
        self._load_tracks()
        if self._dem is not None:
            self._make_projector()

    def _read_correction(self) -> dict:
        """The correction to start from: the file's, else the panel's."""
        import json
        from .core import flight_viewer as fv

        path = fc.correction_path(self._config)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    return fc.normalized(json.load(handle))
            except (OSError, ValueError):
                quiet.problem(f"The correction file {path} could not be "
                              "read; the wizard starts from the panel's "
                              "values")
        return fc.normalized(fv.correction_from_config(self._config))

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        intro = QLabel(
            "An animal that stood still is one point on the ground: each "
            "of its boxes, sent from its frame's camera onto the terrain "
            "model, should land there. Tick the animals that <b>did not "
            "move</b> - the correction is the one that brings the boxes of "
            "each of them together. An animal that walked spoils it: "
            "untick it.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        top = QHBoxLayout()
        top.addWidget(QLabel("Camera:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItem("Thermal", "t")
        self.camera_combo.addItem("RGB", "w")
        self.camera_combo.currentIndexChanged.connect(self._on_camera)
        top.addWidget(self.camera_combo)
        self.notes_label = QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet("color: gray;")
        top.addWidget(self.notes_label, 1)
        layout.addLayout(top)

        # ----- 1: the tracks -----
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        header = self.table.horizontalHeaderItem
        header(COL_NOW).setToolTip(
            "How far the animal's boxes land from their common middle with "
            "the correction as it is now (RMS, metres).")
        header(COL_FOUND).setToolTip(
            "The same with the correction that was found. An animal that "
            "stood still comes down to a metre or less.")
        header(COL_DRIFT).setToolTip(
            "How far the animal's last boxes are from its first ones with "
            "the correction found: an animal that walked went somewhere.")
        header(COL_SHARPER).setToolTip(
            "After 'Refine by ALFS sharpness': how many times sharper the "
            "integral of the animal's frames became where the animal is. "
            "An animal that stays blurred (about 1 or less) while the "
            "others sharpen probably moved.")
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._show_selected)
        splitter.addWidget(self.table)
        self.plot = GroundPlot()
        splitter.addWidget(self.plot)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        ticks = QHBoxLayout()
        self.all_btn = QPushButton("Tick all")
        self.all_btn.clicked.connect(lambda: self._tick_all(True))
        self.none_btn = QPushButton("Untick all")
        self.none_btn.clicked.connect(lambda: self._tick_all(False))
        self.movers_btn = QPushButton("Untick suspected movers")
        self.movers_btn.setToolTip(
            "Untick the tracks marked 'moved?': those whose boxes stay "
            "spread out with the correction found, where the others' come "
            "together. Then find the correction again.")
        self.movers_btn.clicked.connect(self.untick_suspected)
        self.movers_btn.setEnabled(False)
        self.count_label = QLabel("")
        for widget in (self.all_btn, self.none_btn, self.movers_btn):
            ticks.addWidget(widget)
        ticks.addWidget(self.count_label, 1)
        layout.addLayout(ticks)

        # ----- 2: what to find, and for which frames -----
        find_group = QGroupBox("Find the correction")
        find_layout = QVBoxLayout(find_group)
        factors = QHBoxLayout()
        factors.addWidget(QLabel("Find:"))
        self.factor_checks = {}
        for name, on in zip(tc.PARAMS, tc.DEFAULT_ACTIVE):
            check = QCheckBox(FACTOR_LABELS[name])
            check.setChecked(on)
            check.setToolTip(FACTOR_TIPS[name])
            self.factor_checks[name] = check
        for name in ("tz", "rz", "rx", "ry", "tx", "ty"):
            factors.addWidget(self.factor_checks[name])
        factors.addStretch()
        find_layout.addLayout(factors)

        scope = QHBoxLayout()
        scope.addWidget(QLabel("For:"))
        self.scope_combo = QComboBox()
        self.scope_combo.addItem("The whole flight (default correction)")
        self.scope_combo.addItem("A frame range")
        self.scope_combo.setToolTip(
            "A frame range gets a correction of its own, found from the "
            "boxes on those frames only - for a flight whose compass "
            "drifts, or whose height changes with the terrain.")
        self.scope_combo.currentIndexChanged.connect(self._on_scope)
        scope.addWidget(self.scope_combo)
        self.start_spin = QSpinBox()
        self.end_spin = QSpinBox()
        for spin, label in ((self.start_spin, "from frame"),
                            (self.end_spin, "to")):
            spin.setRange(0, 9999999)
            scope.addWidget(QLabel(label))
            scope.addWidget(spin)
        scope.addStretch()
        find_layout.addLayout(scope)

        run = QHBoxLayout()
        self.solve_btn = QPushButton("Find from the tracks")
        self.solve_btn.setToolTip(
            "Least squares on how far the boxes of each ticked animal land "
            "from their common middle.")
        self.solve_btn.clicked.connect(self.find)
        self.refine_btn = QPushButton("Refine by ALFS sharpness")
        self.refine_btn.setToolTip(
            "Lay the frames around each ticked animal over each other on "
            "the terrain (an ALFS integral) and search the correction that "
            "makes those integrals sharpest, starting from what is found. "
            "Reads the pictures instead of the boxes; takes a few minutes. "
            "An animal that moved is blurred whatever the correction - "
            "untick it first.")
        self.refine_btn.clicked.connect(self.refine)
        run.addWidget(self.solve_btn)
        run.addWidget(self.refine_btn)
        run.addWidget(QLabel("by"))
        self.metric_combo = QComboBox()
        for key, (label, _measure) in sm.METRICS.items():
            self.metric_combo.addItem(label, key)
        self.metric_combo.setToolTip(
            "How the sharpness of an animal's integral is measured, where "
            "the animal is.\n"
            "Laplacian variance + acutance: fine detail and steep edges "
            "together, weighted 1.5 : 1 (AutoCor's measure).\n"
            "Laplacian variance: fine detail alone - the measure of the 3D "
            "Flight Viewer's auto-refine.\n"
            "Acutance: the mean squared gradient - steady on noisy "
            "pictures.\n"
            "Brenner gradient: differences two pixels apart - forgiving "
            "when the integral is far from sharp.")
        run.addWidget(self.metric_combo)
        run.addWidget(QLabel("over the animals as"))
        self.aggregation_combo = QComboBox()
        for key, (label, _aggregate) in sm.AGGREGATIONS.items():
            self.aggregation_combo.addItem(label, key)
        self.aggregation_combo.setToolTip(
            "How the animals' gains in sharpness - each against its own "
            "start - become the one number that is searched.\n"
            "Huber mean: a mean that an animal far from the others cannot "
            "pull along - one that moved after all, say.\n"
            "Trimmed mean: without the best and the worst 15 in a "
            "hundred.\nMedian: the animal in the middle decides.\n"
            "Mean: every animal counts alike, the odd one too.")
        run.addWidget(self.aggregation_combo)
        run.addStretch()
        find_layout.addLayout(run)
        self.result_label = QLabel("Loading the terrain model...")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        find_layout.addWidget(self.result_label)
        layout.addWidget(find_group)

        # ----- 3: save -----
        bottom = QHBoxLayout()
        self.save_btn = QPushButton("Save to correction.json")
        self.save_btn.setToolTip(
            "Write what was found into the flight's correction file - as "
            "the default correction, or as the frame range - keeping a "
            "backup of the file as it was. Results that were computed with "
            "the old correction are marked out of date.")
        self.save_btn.clicked.connect(self.save)
        self.save_btn.setEnabled(False)
        back = QPushButton("←  Mode")
        back.setToolTip("Back to choosing how the correction is found.")
        back.clicked.connect(self.backRequested.emit)
        close = QPushButton("Close")
        close.clicked.connect(self.closeRequested.emit)
        bottom.addWidget(back)
        bottom.addWidget(self.save_btn)
        bottom.addStretch()
        bottom.addWidget(close)
        layout.addLayout(bottom)
        self._on_scope()
        self._set_busy(True)

    # ------------------------------------------------------------------
    # Tracks
    # ------------------------------------------------------------------

    def modality(self) -> str:
        return self.camera_combo.currentData() or "t"

    def _on_camera(self) -> None:
        self._projector = None
        self._proposal = self._solution = None
        self._found = {}
        self._load_tracks()
        if self._dem is not None:
            self._make_projector()

    def _load_tracks(self) -> None:
        try:
            self._tracks, notes = tc.load_tracks(self._target, self.modality())
        except Exception as exc:  # noqa: BLE001 - a flight without a store
            quiet.problem("The tracks could not be read for the wizard")
            self._tracks, notes = [], [f"The tracks could not be read: {exc}"]
        if not self._tracks and not notes:
            notes = ["No track of this camera was made in the picture. "
                     "Import tracks (TRex, custom import) or label animals "
                     "by hand."]
        self.notes_label.setText(" ".join(notes))
        self._now = {}
        self._fill_table()
        last = max((track.frames[1] for track in self._tracks), default=0)
        self.end_spin.setValue(last)

    def set_tracks(self, tracks: List[tc.Track]) -> None:
        """Show *tracks* instead of the flight's own (tests)."""
        self._tracks = list(tracks)
        self._fill_table()

    def _fill_table(self) -> None:
        self._filling = True
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._tracks))
        suspected = set(tc.suspected_movers(
            {track_id: fit for track_id, fit in self._found.items()
             if track_id in self._ticked_ids(default=True)}))
        for row, track in enumerate(self._tracks):
            use = self.table.item(row, COL_USE)
            was = None
            if use is not None and use.data(Qt.ItemDataRole.UserRole) == \
                    track.track_id:
                was = use.checkState()
            use = QTableWidgetItem()
            use.setFlags(USE_FLAGS)
            use.setCheckState(Qt.CheckState.Checked if was is None else was)
            use.setData(Qt.ItemDataRole.UserRole, track.track_id)
            self.table.setItem(row, COL_USE, use)
            now = self._now.get(track.track_id)
            found = self._found.get(track.track_id)
            cells = {
                COL_TRACK: _NumberItem(track.track_id),
                COL_SPECIES: QTableWidgetItem(track.species),
                COL_SOURCE: QTableWidgetItem(
                    tc.KIND_LABELS.get(track.kind, track.kind)),
                COL_BOXES: _NumberItem(len(track.points)),
                COL_FRAMES: QTableWidgetItem(
                    f"{track.frames[0]} - {track.frames[1]}"),
                COL_NOW: _NumberItem(now.spread_m if now else float("nan")),
                COL_FOUND: _NumberItem(
                    found.spread_m if found else float("nan")),
                COL_DRIFT: _NumberItem(
                    found.drift_m if found else float("nan")),
                COL_SHARPER: _NumberItem(
                    self._sharper.get(track.track_id, float("nan"))),
                COL_NOTE: QTableWidgetItem(
                    "moved?" if track.track_id in suspected else ""),
            }
            for column, item in cells.items():
                if track.track_id in suspected:
                    item.setForeground(QColor(190, 60, 30))
                self.table.setItem(row, column, item)
        self.table.setSortingEnabled(True)
        self._filling = False
        self.movers_btn.setEnabled(bool(suspected))
        self._update_count()

    def _rows(self):
        for row in range(self.table.rowCount()):
            item = self.table.item(row, COL_USE)
            if item is not None:
                yield item

    def _ticked_ids(self, default: bool = False) -> set:
        items = list(self._rows())
        if not items and default:
            return {track.track_id for track in self._tracks}
        return {item.data(Qt.ItemDataRole.UserRole) for item in items
                if item.checkState() == Qt.CheckState.Checked}

    def ticked_tracks(self) -> List[tc.Track]:
        ticked = self._ticked_ids()
        return [track for track in self._tracks if track.track_id in ticked]

    def suspected(self) -> List[int]:
        """The ticked tracks that look as if the animal had moved."""
        ticked = self._ticked_ids()
        return tc.suspected_movers({track_id: fit for track_id, fit
                                    in self._found.items()
                                    if track_id in ticked})

    def _tick_all(self, on: bool) -> None:
        self._filling = True
        for item in self._rows():
            item.setCheckState(Qt.CheckState.Checked if on
                               else Qt.CheckState.Unchecked)
        self._filling = False
        self._update_count()

    def untick_suspected(self) -> None:
        suspected = set(self.suspected())
        self._filling = True
        for item in self._rows():
            if item.data(Qt.ItemDataRole.UserRole) in suspected:
                item.setCheckState(Qt.CheckState.Unchecked)
        self._filling = False
        self._fill_table()
        if suspected:
            self.result_label.setText(
                f"{len(suspected)} track(s) unticked. Find the correction "
                "again without them.")

    def _on_item_changed(self, item) -> None:
        if not self._filling and item.column() == COL_USE:
            self._update_count()

    def _update_count(self) -> None:
        ticked = len(self._ticked_ids())
        self.count_label.setText(
            f"{ticked} of {len(self._tracks)} track(s) ticked")

    def _show_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows() \
            if self.table.selectionModel() else []
        if not rows:
            self.plot.clear()
            return
        item = self.table.item(rows[0].row(), COL_USE)
        track_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        now, found = self._now.get(track_id), self._found.get(track_id)
        self.plot.show_track(
            f"Track {track_id}", None if now is None else now.ground,
            None if found is None else found.ground)

    # ------------------------------------------------------------------
    # The terrain
    # ------------------------------------------------------------------

    def _launch(self, worker: QThread) -> None:
        """Start a worker (the tests run it in place instead)."""
        self._workers.append(worker)
        worker.start()

    def set_terrain(self, dem, caster) -> None:
        """The wizard has loaded the terrain model: *dem* has its
        ``vertices``, ``faces`` and ``bounds``, *caster* casts rays at
        it."""
        self._dem, self._caster = dem, caster
        if self._activated:
            self._make_projector()

    def terrain_failed(self, message: str) -> None:
        self.result_label.setText(
            f"The terrain model could not be loaded: {message}")

    def _make_projector(self) -> None:
        from .bambi_processing import BambiProcessor
        from .core import poses

        modality = self.modality()
        images = poses.load_images(self._target, modality)
        size = BambiProcessor._extracted_frame_size(self._target, modality)
        if not images or size is None:
            self.result_label.setText(
                "The frames of this camera have not been extracted, so "
                "nobody can say where a box points.")
            return
        self.set_projector(tc.Projector(images, size, self._caster))

    def set_projector(self, projector) -> None:
        """The cameras and the terrain are there: say how far apart the
        boxes of each animal land now."""
        self._projector = projector
        self._now = tc.describe_tracks(self._tracks, projector,
                                       self._correction)
        self._fill_table()
        self._set_busy(False)
        self.result_label.setText(
            "Tick the animals that stood still, then find the correction."
            if self._tracks else "There is no track to go by.")

    # ------------------------------------------------------------------
    # Finding
    # ------------------------------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        ready = not busy and self._projector is not None and bool(
            self._tracks)
        self.solve_btn.setEnabled(ready)
        self.refine_btn.setEnabled(ready or self._refiner is not None)
        self.save_btn.setEnabled(not busy and self._proposal is not None)

    def _on_scope(self) -> None:
        ranged = self.scope_combo.currentIndex() == 1
        self.start_spin.setEnabled(ranged)
        self.end_spin.setEnabled(ranged)

    def frames(self) -> Optional[Tuple[int, int]]:
        """The frame range that is being found, or ``None`` for all."""
        if self.scope_combo.currentIndex() != 1:
            return None
        return tuple(sorted((self.start_spin.value(), self.end_spin.value())))

    def active(self) -> List[bool]:
        return [self.factor_checks[name].isChecked() for name in tc.PARAMS]

    def _scoped_correction(self) -> Tuple[dict, Optional[int]]:
        """The correction with the entry that is being found in it: the
        default, or the frame range - an existing one of exactly these
        frames, else a new one that starts from the default's values."""
        base = self._proposal if self._proposal is not None \
            else self._correction
        frames = self.frames()
        if frames is None:
            return fc.normalized(base), None
        base = fc.normalized(base)
        for index, entry in enumerate(base["additional"]):
            if (entry["start"], entry["end"]) == frames:
                return base, index
        return fc.add_range(base, frames[0], frames[1])

    def find(self) -> None:
        """Find the correction from the ticked tracks."""
        if self._projector is None:
            return
        tracks = self.ticked_tracks()
        if not tracks:
            QMessageBox.warning(self, "Correction Wizard",
                                "Tick at least one track.")
            return
        correction, entry = self._scoped_correction()
        self._solver = _SolveWorker(dict(
            tracks=tracks, projector=self._projector, correction=correction,
            entry=entry, active=self.active(), frames=self.frames()), self)
        self._solver.solved.connect(
            lambda solution, c=correction, e=entry:
            self._on_solved(solution, c, e))
        self._solver.failed.connect(self._on_failed)
        self._solver.step.connect(
            lambda step, value: self.result_label.setText(
                f"Step {step}: the boxes land {value:.2f} m apart..."))
        self._set_busy(True)
        self.result_label.setText("Finding the correction...")
        self._launch(self._solver)

    def _on_failed(self, message: str) -> None:
        self._solver = None
        self._set_busy(False)
        self.result_label.setText(message)

    def _on_solved(self, solution, correction: dict,
                   entry: Optional[int]) -> None:
        self._solver = None
        self._solution = solution
        self._sharper = {}
        self._adopt(tc.with_vector(correction, entry, solution.vector), entry)
        lines = [
            f"<b>{tc.describe_vector(solution.vector)}</b> - found from "
            f"{solution.tracks} track(s), {solution.boxes} boxes: they "
            f"landed {solution.rms_before:.2f} m apart, now "
            f"{solution.rms_after:.2f} m."]
        if solution.undetermined:
            names = ", ".join(FACTOR_LABELS[name]
                              for name in solution.undetermined)
            lines.append(f"These tracks cannot tell: {names} - left as "
                         "it was.")
        if solution.at_limit:
            names = ", ".join(FACTOR_LABELS[name]
                              for name in solution.at_limit)
            lines.append(f"<b>{names} ran into the limit of the search.</b> "
                         "The poses, the DEM or the tracks are probably not "
                         "what they seem; do not save this.")
        if solution.missed:
            lines.append(f"{solution.missed} box(es) do not land on the "
                         "terrain model and were left out.")
        suspected = self.suspected()
        if suspected:
            lines.append(
                f"{len(suspected)} track(s) stay spread out and are marked "
                "'moved?'. Look at them, untick the animals that walked, "
                "and find again.")
        self.result_label.setText("<br>".join(lines))

    def _adopt(self, proposal: dict, entry: Optional[int]) -> None:
        """Take *proposal* as what was found and show what it does."""
        self._proposal, self._entry = fc.normalized(proposal), entry
        self._found = tc.describe_tracks(
            self._tracks, self._projector, self._proposal, self.frames())
        self._fill_table()
        self._show_selected()
        self._set_busy(False)

    # ------------------------------------------------------------------
    # Refining by sharpness
    # ------------------------------------------------------------------

    def sharpness_job(self) -> Optional[dict]:
        """What the sharpness search is given (the 3D viewer's
        ``RefineWorker``), or ``None`` with the reason in the label."""
        from .core import flight_viewer as fv

        tracks = self.ticked_tracks()
        correction, entry = self._scoped_correction()
        patches = tc.sharpness_windows(
            tracks, self._projector, correction, self.frames())
        if not len(patches):
            self.result_label.setText(
                "No ticked track has two boxes that land on the terrain "
                "model, so there is nothing to lay over each other.")
            return None
        modality = self.modality()
        images = self._projector.images
        folder = os.path.join(self._target, f"frames_{modality}")
        lower, upper = self._dem.bounds
        heights = [float((image.get("location") or [0, 0, 0])[2])
                   for image in images if image.get("location")]
        return dict(
            images=images, aspect=self._projector.aspect,
            paths=[os.path.join(folder, image.get("imagefile") or "")
                   for image in images],
            correction=correction, entry=entry, windows=patches.windows,
            extents=patches.extents, track_ids=patches.track_ids,
            scorer=sm.Scorer(self.metric_combo.currentData(),
                             self.aggregation_combo.currentData(),
                             patches.regions),
            top=max([float(upper[2])] + heights) + 5.0 + abs(
                correction["translation"]["z"]) + tc.LIMITS[2],
            bottom=float(lower[2]) - 5.0, dem=self._dem, resolution=384,
            max_edge=768, steps=fc.default_steps() * 0.5,
            active=self.active(), max_evals=120,
            mask_path=fv.find_mask(self._target, modality),
            mask_erosion=0)

    def refine(self) -> None:
        """Search the correction that makes the integrals around the
        ticked animals sharpest - or stop the search that is running."""
        if self._refiner is not None:
            self._refiner.stop()
            self.result_label.setText("Stopping after the current render...")
            return
        if self._projector is None or self._dem is None:
            return
        if not self.ticked_tracks():
            QMessageBox.warning(self, "Correction Wizard",
                                "Tick at least one track.")
            return
        job = self.sharpness_job()
        if job is None:
            return
        from .viewer3d.corrections_panel import RefineWorker

        self._refiner = RefineWorker(job, self)
        self._refiner.progress.connect(self._on_refine_progress)
        self._refiner.finished_search.connect(
            lambda result, c=job["correction"], e=job["entry"],
            ids=job["track_ids"]: self._on_refined(result, c, e, ids))
        self._refiner.failed.connect(self._on_refine_failed)
        self.refine_btn.setText("Stop")
        self.solve_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.result_label.setText(
            f"Searching the sharpest integrals around {len(job['windows'])} "
            "animal(s)...")
        self._launch(self._refiner)

    def _on_refine_progress(self, state: dict) -> None:
        self.result_label.setText(
            f"{state['evals']} renders, {state['score']:.2f} times as "
            f"sharp: {tc.describe_vector(state['vector'])}")

    def _end_refine(self) -> None:
        self._refiner = None
        self.refine_btn.setText("Refine by ALFS sharpness")

    def _on_refine_failed(self, message: str) -> None:
        self._end_refine()
        self._set_busy(False)
        self.result_label.setText(
            "The sharpness search failed: " + message.splitlines()[0])

    def _on_refined(self, result: dict, correction: dict,
                    entry: Optional[int], track_ids=()) -> None:
        self._end_refine()
        gained = result["score"] - result["start_score"]
        if gained <= 0:
            self._set_busy(False)
            self.result_label.setText(
                f"No sharper integral was found in {result['evals']} "
                "renders: the correction stays as it was found.")
            return
        gains = sm.relative(result.get("windows") or [],
                            result.get("start_windows") or [])
        self._sharper = {track_id: float(gain) for track_id, gain
                         in zip(track_ids, gains) if math.isfinite(gain)}
        self._adopt(tc.with_vector(correction, entry, result["vector"]),
                    entry)
        ending = " (stopped)." if result.get("stopped") else "."
        lines = [
            f"<b>{tc.describe_vector(result['vector'])}</b> - the animals "
            f"are {result['score'] / max(result['start_score'], 1e-9):.2f} "
            f"times as sharp, after {result['evals']} renders{ending}"]
        blurred = sorted(track_id for track_id, gain in self._sharper.items()
                         if gain < 1.0)
        if blurred and len(blurred) < len(self._sharper):
            named = ", ".join(str(track_id) for track_id in blurred)
            lines.append(
                f"Not sharper where the others are: track {named}. An "
                "animal that moved stays blurred - look at it.")
        self.result_label.setText("<br>".join(lines))

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def proposal(self) -> Optional[dict]:
        """The correction with what was found in it, or ``None``."""
        return self._proposal

    def save(self) -> None:
        if self._proposal is None:
            return
        path = fc.correction_path(self._config)
        try:
            backup = fc.write_correction(path, self._proposal)
        except OSError as exc:
            QMessageBox.critical(self, "Save Error", str(exc))
            return
        stale = fc.mark_pose_results_stale(self._target)
        self._correction = fc.normalized(self._proposal)
        self._now = dict(self._found)
        self._fill_table()
        self.correctionFileSaved.emit(path)
        where = "the default correction" if self._entry is None else \
            "frames {start} - {end}".format(
                **self._proposal["additional"][self._entry])
        message = f"Saved as {where} to:\n{path}"
        if backup:
            message += f"\n\nThe file as it was: {os.path.basename(backup)}"
        if stale:
            message += ("\n\nComputed with the old correction and now "
                        "marked out of date: " + ", ".join(stale))
        QMessageBox.information(self, "Saved", message)

    # ------------------------------------------------------------------
    # Closing
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """The wizard is closing: stop what runs, let go of the terrain."""
        for worker in (self._solver, self._refiner):
            if worker is not None:
                worker.stop()
        for worker in self._workers:
            if worker.isRunning():
                worker.wait(5000)
        self._workers = []
        # the terrain model and its ray caster are large
        self._projector = self._dem = self._caster = None
