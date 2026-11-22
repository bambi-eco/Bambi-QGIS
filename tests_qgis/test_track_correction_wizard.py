# -*- coding: utf-8 -*-
"""The Correction Wizard's mode "Corresponding track positions"
(bambi_track_correction_wizard.TrackCorrectionPage) - the table, finding,
the movers, saving - and the wizard's first view, where the mode is chosen.

The cameras and the terrain are made up (tests/test_track_correction.py);
the solver itself is tested there.

Run via the QGIS image only::

    docker compose run --rm qgis-tests
"""
import json
import math
import os

import pytest

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QMessageBox

from bambi_wildlife_detection.bambi_track_correction_wizard import (
    COL_DRIFT, COL_FOUND, COL_NOTE, COL_NOW, COL_SHARPER, COL_USE,
    GroundPlot, TrackCorrectionPage)
from bambi_wildlife_detection.core import (
    flight_corrections as fc, sharpness_metrics as sm,
    track_correction as tc)
from tests.test_track_correction import (
    ANIMALS, FlatProjector, correction, recorded_poses, seen)

TRUTH = correction(tz=8.0, rz=math.radians(3.0))


@pytest.fixture
def said(monkeypatch):
    shown = {"warning": [], "information": [], "critical": []}
    for kind, texts in shown.items():
        monkeypatch.setattr(
            QMessageBox, kind,
            lambda _parent, _title, text, *a, _t=texts, **k: _t.append(text))
    return shown


@pytest.fixture
def config(tmp_path):
    folder = tmp_path / "flight"
    folder.mkdir()
    dem = tmp_path / "dem.glb"
    dem.write_bytes(b"glTF")
    return {"target_folder": str(folder), "dem_path": str(dem)}


@pytest.fixture
def wizard(iface, config, said, monkeypatch):
    """The wizard over a made-up flight: five animals in view (tracks 1,
    2, 3, 5 and 6), the third of which walked, seen by a camera that was
    8 m higher and turned 3 degrees."""
    monkeypatch.setattr(tc, "load_tracks", lambda *a, **k: ([], []))
    made = TrackCorrectionPage(config)
    made.activate()
    made._launch = lambda worker: worker.run()       # in place, no thread
    flight = FlatProjector(recorded_poses())
    made.set_tracks(seen(flight, TRUTH, ANIMALS, walk={2: (0.6, 0.3)}))
    made.set_projector(flight)
    yield made
    made.shutdown()
    made.deleteLater()


def cell(wizard, track_id, column):
    for row in range(wizard.table.rowCount()):
        item = wizard.table.item(row, COL_USE)
        if item.data(Qt.ItemDataRole.UserRole) == track_id:
            return wizard.table.item(row, column)
    raise AssertionError(f"track {track_id} is not listed")


def untick(wizard, track_id):
    cell(wizard, track_id, COL_USE).setCheckState(Qt.CheckState.Unchecked)


# ---------------------------------------------------------------------------
# The tracks
# ---------------------------------------------------------------------------

def test_every_track_is_listed_and_ticked(wizard):
    assert wizard.table.rowCount() == 5
    assert len(wizard.ticked_tracks()) == 5
    assert wizard.count_label.text() == "5 of 5 track(s) ticked"
    assert wizard.solve_btn.isEnabled()
    assert not wizard.save_btn.isEnabled()


def test_it_says_how_far_apart_the_boxes_land_now(wizard):
    spreads = [float(cell(wizard, track_id, COL_NOW).text())
               for track_id in (1, 2, 3, 5, 6)]

    assert all(spread > 0.3 for spread in spreads)
    assert cell(wizard, 1, COL_FOUND).text() == ""


def test_height_and_heading_are_what_is_looked_for(wizard):
    ticked = {name for name, check in wizard.factor_checks.items()
              if check.isChecked()}

    assert ticked == {"tz", "rz"}
    assert wizard.frames() is None


def test_a_flight_without_usable_tracks_says_what_to_do(
        iface, config, said, monkeypatch):
    monkeypatch.setattr(tc, "load_tracks", lambda *a, **k: ([], []))
    made = TrackCorrectionPage(config)
    made.activate()

    assert "Import tracks" in made.notes_label.text()
    assert made.table.rowCount() == 0
    made.deleteLater()


def test_the_tracks_are_read_when_the_mode_is_chosen_and_once(
        iface, config, monkeypatch):
    read = []
    monkeypatch.setattr(tc, "load_tracks",
                        lambda *a, **k: read.append(a) or ([], []))
    made = TrackCorrectionPage(config)
    assert read == []

    made.activate()
    made.activate()

    assert len(read) == 1
    made.deleteLater()


def test_the_terrain_may_come_before_or_after_the_mode_is_chosen(
        iface, config, monkeypatch):
    monkeypatch.setattr(tc, "load_tracks", lambda *a, **k: ([], []))
    made = []
    for first in ("terrain", "mode"):
        page = TrackCorrectionPage(config)
        projected = []
        page._make_projector = lambda _p=projected: _p.append(True)
        steps = {"terrain": lambda p=page: p.set_terrain(object(), object()),
                 "mode": page.activate}
        steps[first]()
        assert projected == []          # not before both are there
        steps["mode" if first == "terrain" else "terrain"]()
        assert projected == [True]
        made.append(page)
    for page in made:
        page.deleteLater()


def test_why_a_trackers_tracks_are_not_used_is_passed_on(
        iface, config, said, monkeypatch):
    monkeypatch.setattr(tc, "load_tracks", lambda *a, **k: (
        [], ["The tracks of the tracker (builtin) are not used: ..."]))
    made = TrackCorrectionPage(config)
    made.activate()

    assert "are not used" in made.notes_label.text()
    made.deleteLater()


# ---------------------------------------------------------------------------
# Finding
# ---------------------------------------------------------------------------

def test_the_walker_is_pointed_at(wizard):
    wizard.find()

    assert wizard.suspected() == [3]
    assert cell(wizard, 3, COL_NOTE).text() == "moved?"
    assert cell(wizard, 1, COL_NOTE).text() == ""
    assert float(cell(wizard, 3, COL_DRIFT).text()) > 2.0
    assert wizard.movers_btn.isEnabled()
    assert "moved?" in wizard.result_label.text()


def test_without_the_walker_the_correction_is_found(wizard):
    wizard.find()
    wizard.untick_suspected()
    assert len(wizard.ticked_tracks()) == 4

    wizard.find()

    found = tc.vector_of(wizard.proposal(), None)
    assert found[2] == pytest.approx(8.0, abs=0.05)
    assert math.degrees(found[5]) == pytest.approx(3.0, abs=0.05)
    assert float(cell(wizard, 1, COL_FOUND).text()) < 0.05
    assert wizard.suspected() == []
    assert "z +8.0" in wizard.result_label.text()
    assert wizard.save_btn.isEnabled()


def test_nothing_ticked_is_asked_for(wizard, said):
    wizard._tick_all(False)

    wizard.find()

    assert "Tick at least one track" in said["warning"][-1]
    assert wizard.proposal() is None


def test_no_factor_ticked_is_said_in_the_window(wizard):
    for check in wizard.factor_checks.values():
        check.setChecked(False)

    wizard.find()

    assert "at least one factor" in wizard.result_label.text()
    assert wizard.solve_btn.isEnabled()


def test_a_frame_range_gets_a_correction_of_its_own(wizard):
    untick(wizard, 3)
    wizard.scope_combo.setCurrentIndex(1)
    wizard.start_spin.setValue(0)
    wizard.end_spin.setValue(19)

    wizard.find()

    proposal = wizard.proposal()
    assert len(proposal["additional"]) == 1
    entry = proposal["additional"][0]
    assert (entry["start"], entry["end"]) == (0, 19)
    assert entry["translation"]["z"] == pytest.approx(8.0, abs=0.1)
    assert proposal["translation"]["z"] == 0.0        # the default is left


def test_the_plot_shows_the_selected_animal(wizard):
    wizard.find()
    wizard.table.selectRow(0)

    assert wizard.plot.span() > 0.0
    assert "Track" in wizard.plot._title


def test_the_plot_draws_without_a_track():
    plot = GroundPlot()
    plot.resize(240, 240)

    assert plot.span() == 0.0
    plot.grab()                                     # paints "Select a track"
    plot.show_track("Track 1", [[0, 0, 0], [3, 4, 0]], [[0, 0, 0], [0, 1, 0]])
    # about its own middle the animal reaches 2 m: 1.5 east, 2 north
    assert plot.span() == pytest.approx(2 * 2.0 * 1.15)
    plot.grab()
    plot.deleteLater()


# ---------------------------------------------------------------------------
# Refining by sharpness
# ---------------------------------------------------------------------------

class _Dem:
    bounds = ((0.0, 0.0, -2.0), (200.0, 100.0, 3.0))


class _Refiner:
    """Stands in for the 3D viewer's RefineWorker: finds the truth."""

    def __init__(self, job, parent=None):
        from qgis.PyQt.QtCore import QObject, pyqtSignal

        class Signals(QObject):
            progress = pyqtSignal(object)
            finished_search = pyqtSignal(object)
            failed = pyqtSignal(str)

        self._signals = Signals()
        self.progress = self._signals.progress
        self.finished_search = self._signals.finished_search
        self.failed = self._signals.failed
        self.job = job
        _Refiner.last = self

    def stop(self):
        pass

    def isRunning(self):
        return False

    def run(self):
        vector = fc.to_vector(TRUTH["translation"], TRUTH["rotation"])
        count = len(self.job["windows"])
        after = [30.0] * count
        after[-1] = 8.0                  # one animal stays blurred
        self.progress.emit(dict(vector=vector, score=1.4, evals=3))
        self.finished_search.emit(dict(
            vector=vector, score=self.better, start_score=1.0, evals=9,
            entry=self.job["entry"], stopped=False,
            start_windows=[10.0] * count, windows=after))

    better = 2.75


@pytest.fixture
def refiner(wizard, monkeypatch):
    from bambi_wildlife_detection.viewer3d import corrections_panel

    monkeypatch.setattr(corrections_panel, "RefineWorker", _Refiner)
    monkeypatch.setattr(_Refiner, "better", 2.75)
    wizard._dem = _Dem()
    wizard._projector.images = [{"imagefile": f"f{i}.jpg",
                                 "location": [0, 0, 60.0]}
                                for i in range(40)]
    wizard._projector.aspect = 1.25
    return _Refiner


def test_the_search_looks_at_the_ground_around_each_ticked_animal(
        wizard, refiner):
    untick(wizard, 3)

    job = wizard.sharpness_job()

    assert len(job["windows"]) == 4
    assert len(job["extents"]) == 4
    assert len(job["track_ids"]) == 4 and 3 not in job["track_ids"]
    # the sharpness is measured where the animal is, by AutoCor's measure,
    # the animals combined by a mean one of them cannot pull along
    scorer = job["scorer"]
    assert len(scorer.regions) == 4
    assert all(0.0 < region < 1.0 for region in scorer.regions)
    assert scorer.metric is sm.combined
    assert scorer.aggregate is sm.huber_mean
    assert job["active"] == wizard.active()
    assert job["entry"] is None
    assert job["paths"][0].endswith(os.path.join("frames_t", "f0.jpg"))
    # the renderer looks down from above the highest camera
    assert job["top"] > 60.0 and job["bottom"] < -2.0


def test_a_sharper_integral_becomes_the_proposal(wizard, refiner):
    untick(wizard, 3)

    wizard.refine()

    found = tc.vector_of(wizard.proposal(), None)
    assert found[2] == pytest.approx(8.0)
    assert "2.75 times as sharp" in wizard.result_label.text()
    assert wizard.refine_btn.text() == "Refine by ALFS sharpness"
    # each animal against its own start; the one that stayed blurred is
    # named
    ids = _Refiner.last.job["track_ids"]
    assert float(cell(wizard, ids[0], COL_SHARPER).text()) == 3.0
    assert float(cell(wizard, ids[-1], COL_SHARPER).text()) == 0.8
    assert f"track {ids[-1]}" in wizard.result_label.text()
    assert wizard.save_btn.isEnabled()
    assert float(cell(wizard, 1, COL_FOUND).text()) < 0.05


def test_no_sharper_integral_leaves_what_was_found(wizard, refiner,
                                                   monkeypatch):
    untick(wizard, 3)
    wizard.find()
    before = wizard.proposal()
    monkeypatch.setattr(_Refiner, "better", 1.0)

    wizard.refine()

    assert wizard.proposal() == before
    assert "No sharper integral" in wizard.result_label.text()


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def test_what_was_found_is_written_with_a_backup(wizard, config, said):
    path = os.path.join(config["target_folder"], "correction.json")
    with open(path, "w") as handle:
        json.dump({"translation": {"x": 0, "y": 0, "z": 1.0},
                   "rotation": {"x": 0, "y": 0, "z": 0}, "note": "mine"},
                  handle)
    saved = []
    wizard.correctionFileSaved.connect(saved.append)
    untick(wizard, 3)
    wizard.find()

    wizard.save()

    with open(path) as handle:
        written = json.load(handle)
    assert written["translation"]["z"] == pytest.approx(8.0, abs=0.05)
    assert written["note"] == "mine"                 # what it does not know
    assert saved == [path]
    backups = [name for name in os.listdir(config["target_folder"])
               if ".backup-" in name]
    assert len(backups) == 1
    assert "default correction" in said["information"][-1]
    # what is on file is now what the boxes are measured against
    assert float(cell(wizard, 1, COL_NOW).text()) < 0.05


def test_nothing_is_saved_before_something_was_found(wizard, config):
    wizard.save()

    assert not os.path.exists(
        os.path.join(config["target_folder"], "correction.json"))


def test_it_starts_from_the_correction_on_file(iface, config, said,
                                               monkeypatch):
    with open(os.path.join(config["target_folder"], "correction.json"),
              "w") as handle:
        json.dump({"translation": {"x": 0, "y": 0, "z": 5.5},
                   "rotation": {"x": 0, "y": 0, "z": 0.01}}, handle)
    monkeypatch.setattr(tc, "load_tracks", lambda *a, **k: ([], []))

    made = TrackCorrectionPage(config)

    assert made._correction["translation"]["z"] == 5.5
    made.deleteLater()


# ---------------------------------------------------------------------------
# One wizard, two modes
# ---------------------------------------------------------------------------

def test_the_page_asks_to_go_back_and_to_close(wizard):
    from qgis.PyQt.QtWidgets import QPushButton

    asked = []
    wizard.backRequested.connect(lambda: asked.append("back"))
    wizard.closeRequested.connect(lambda: asked.append("close"))
    buttons = {button.text(): button
               for button in wizard.findChildren(QPushButton)}

    buttons["←  Mode"].click()
    buttons["Close"].click()

    assert asked == ["back", "close"]


@pytest.fixture
def whole(iface, config, said, monkeypatch):
    """The Correction Wizard itself, over a flight with poses, without
    loading a terrain model."""
    pytest.importorskip("cv2")
    from bambi_wildlife_detection import bambi_correction_wizard as wizard

    with open(os.path.join(config["target_folder"], "poses_t.json"),
              "w") as handle:
        json.dump({"images": [{"imagefile": "f0.jpg",
                               "location": [0, 0, 60]}]}, handle)
    monkeypatch.setattr(wizard.BambiCorrectionWizard, "_start_dem_loading",
                        lambda self: None)
    monkeypatch.setattr(tc, "load_tracks", lambda *a, **k: ([], []))
    made = wizard.BambiCorrectionWizard(iface, config)
    yield wizard, made
    made.done(0)
    made.deleteLater()


def test_the_first_view_asks_for_the_mode(whole):
    module, wizard = whole

    assert wizard._stack.currentIndex() == module.PAGE_MODE
    assert wizard.mode() == ""
    assert "Choose the Mode" in wizard._step_label.text()
    assert {button.text() for button in wizard._mode_buttons.values()} == {
        "Corresponding point  →", "Corresponding track positions  →"}


def test_corresponding_point_is_the_wizard_as_it_was(whole):
    module, wizard = whole

    wizard._mode_buttons[module.MODE_POINT].click()

    assert wizard._stack.currentIndex() == module.PAGE_POINTS == 0
    assert wizard.mode() == module.MODE_POINT
    assert "Step 1 of 2" in wizard._step_label.text()


def test_corresponding_track_positions_is_the_other_page(whole):
    module, wizard = whole

    wizard._mode_buttons[module.MODE_TRACKS].click()

    assert wizard._stack.currentWidget() is wizard._track_page
    assert wizard.mode() == module.MODE_TRACKS
    assert wizard._track_page._activated
    assert "Track Positions" in wizard._step_label.text()


def test_either_mode_leads_back_to_the_first_view(whole):
    module, wizard = whole

    wizard.choose_track_mode()
    wizard._track_page.backRequested.emit()
    assert wizard._stack.currentIndex() == module.PAGE_MODE

    wizard.choose_point_mode()
    assert wizard.mode() == module.MODE_POINT


def test_what_the_track_mode_saves_is_the_wizards_to_tell(whole):
    _module, wizard = whole
    saved = []
    wizard.correctionFileSaved.connect(saved.append)

    wizard._track_page.correctionFileSaved.emit("/somewhere/correction.json")

    assert saved == ["/somewhere/correction.json"]


def test_the_track_mode_works_on_the_wizards_terrain(whole):
    import numpy as np

    _module, wizard = whole

    class Mesh:
        vertices = np.array([[0, 0, 0], [10, 0, 1], [0, 10, 2]], np.float32)
        indices = np.array([0, 1, 2], np.uint32)

    caster = object()
    wizard._on_dem_loaded(object(), Mesh(), None, caster)

    page = wizard._track_page
    assert page._caster is caster
    assert page._dem.faces.shape == (1, 3)
    assert page._dem.bounds[1].tolist() == [10.0, 10.0, 2.0]


def test_the_shortcuts_of_the_points_mode_do_nothing_elsewhere(whole):
    module, wizard = whole
    before = (wizard._ref_mode_btn.isChecked(),
              wizard._show_geopoint_chk.isChecked())

    for page in (module.PAGE_MODE, module.PAGE_TRACKS):
        wizard._stack.setCurrentIndex(page)
        wizard._on_shortcut_r()
        wizard._on_shortcut_m()
        wizard._on_shortcut_l()

    assert (wizard._ref_mode_btn.isChecked(),
            wizard._show_geopoint_chk.isChecked()) == before


def test_there_is_one_wizard_and_one_way_into_it(dock):
    assert hasattr(dock, "open_correction_wizard")
    assert not hasattr(dock, "open_track_correction_wizard")


def test_the_measure_and_the_mean_can_be_chosen(wizard, refiner):
    untick(wizard, 3)
    wizard.metric_combo.setCurrentIndex(
        wizard.metric_combo.findData("brenner"))
    wizard.aggregation_combo.setCurrentIndex(
        wizard.aggregation_combo.findData("median"))

    scorer = wizard.sharpness_job()["scorer"]

    assert scorer.metric is sm.brenner
    assert scorer.aggregate is sm.AGGREGATIONS["median"][1]
    assert [wizard.metric_combo.itemData(i)
            for i in range(wizard.metric_combo.count())] == list(sm.METRICS)


def test_finding_again_forgets_the_old_sharpness(wizard, refiner):
    untick(wizard, 3)
    wizard.refine()
    assert cell(wizard, 1, COL_SHARPER).text() != ""

    wizard.find()

    assert cell(wizard, 1, COL_SHARPER).text() == ""
