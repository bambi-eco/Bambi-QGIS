# -*- coding: utf-8 -*-
"""The flight selector and flight-scoped configuration.

The headless rules live in ``tests/test_flights.py``; what needs a real QGIS is
the wiring - that switching flights swaps the whole form, that configuration
lands in the flight's own store rather than the ``.qgz``, and that renaming a
flight renames its layer group instead of orphaning it.

Run via the QGIS image only::

    docker compose run --rm qgis-tests
"""
import os

import pytest

from qgis.core import QgsProject
from qgis.PyQt.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from bambi_wildlife_detection.core import flights, store


@pytest.fixture
def two_flights(tmp_path):
    a = str(tmp_path / "meadow" / "qgis")
    b = str(tmp_path / "forest" / "qgis")
    os.makedirs(a, exist_ok=True)
    os.makedirs(b, exist_ok=True)
    return a, b


@pytest.fixture
def quiet(monkeypatch):
    shown = {"info": [], "warn": []}
    monkeypatch.setattr(QMessageBox, "information",
                        lambda *a, **k: shown["info"].append(a))
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda *a, **k: shown["warn"].append(a))
    return shown


def _add(dock, monkeypatch, folder, name, copy_configuration=True):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *a, **k: folder)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (name, True))
    monkeypatch.setattr(type(dock), "_ask_new_flight_configuration",
                        lambda self: copy_configuration)
    dock.browse_and_add_flight()


# ---------------------------------------------------------------------------
# The selector
# ---------------------------------------------------------------------------

def test_the_widgets_exist(dock):
    assert dock.flight_combo is not None
    assert dock.flight_add_btn is not None
    assert dock.flight_browse_add_btn is not None
    assert dock.flight_name_edit is not None
    assert dock.flight_rename_btn is not None


def test_setting_a_target_folder_creates_the_first_flight(dock, two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    assert len(dock._flights()) == 1
    assert dock._active_flight()["target_folder"] == a


def test_the_first_flight_is_named_by_the_user(dock, monkeypatch, two_flights):
    """9.0.0: no name is made up - the user is asked for it."""
    a, _b = two_flights
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: "North Meadow")
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    assert dock._active_flight()["name"] == "North Meadow"


def test_the_name_field_names_the_first_flight(dock, monkeypatch, two_flights):
    """A name typed on the Input tab is used; nothing is asked - and the
    flight is there once it is added, not as soon as it has a folder."""
    a, _b = two_flights
    asked = []
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: asked.append(folder) or "")
    dock.flight_name_edit.setText("Typed Name")
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    assert dock._flights() == []
    dock.target_crs_edit.setText("EPSG:32632")
    dock.add_flight()
    assert dock.target_crs_edit.text() == "EPSG:32632"
    assert dock._active_flight()["target_folder"] == a
    assert dock._active_flight()["name"] == "Typed Name"
    assert asked == []


def test_without_a_name_there_is_no_flight(dock, monkeypatch, two_flights):
    a, _b = two_flights
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: "")
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    assert dock._flights() == []


def test_a_step_does_not_run_without_a_flight_name(dock, quiet, monkeypatch,
                                                   two_flights):
    a, _b = two_flights
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: "")
    dock.target_folder_edit.setText(a)
    assert dock.validate_inputs([]) is False
    assert any("Flight name" in str(args) for args in quiet["warn"])


# ---------------------------------------------------------------------------
# "+" adds a flight by name; its folder is set in the target folder field
# ---------------------------------------------------------------------------

def _add_named(dock, monkeypatch, name, copy_configuration=True):
    monkeypatch.setattr(type(dock), "_ask_new_flight_configuration",
                        lambda self: copy_configuration)
    dock.flight_name_edit.setText(name)
    dock.add_flight()


def test_plus_opens_no_folder_dialog(dock, quiet, monkeypatch):
    asked = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *a, **k: asked.append(1) or "")
    _add_named(dock, monkeypatch, "North Meadow")
    assert asked == []
    assert [f["name"] for f in dock._flights()] == ["North Meadow"]


def test_plus_without_a_name_adds_nothing(dock, quiet, monkeypatch):
    _add_named(dock, monkeypatch, "   ")
    assert dock._flights() == []
    assert quiet["info"]


def test_the_first_flight_added_by_name_keeps_the_form(dock, quiet,
                                                       monkeypatch, two_flights):
    a, _b = two_flights
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: "")
    dock.target_folder_edit.setText(a)
    _add_named(dock, monkeypatch, "North Meadow")
    assert dock._active_flight() == {"name": "North Meadow",
                                     "target_folder": a}
    assert dock.flight_name_edit.text() == ""


def test_plus_adds_a_second_flight_without_a_folder(dock, quiet, monkeypatch,
                                                    two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add_named(dock, monkeypatch, "Forest")

    assert [f["name"] for f in dock._flights()] == ["meadow", "Forest"]
    assert dock._active_flight()["name"] == "Forest"
    assert dock._active_flight()["target_folder"] == ""
    assert dock.target_folder_edit.text() == ""


# ---------------------------------------------------------------------------
# Name, target folder, CRS - then "+"
# ---------------------------------------------------------------------------

def _meadow_and_a_draft(dock, two_flights, crs="EPSG:32632"):
    """The flight 'meadow' is active; 'Forest' is typed in, not added."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.flight_name_edit.setText("Forest")
    assert dock.target_folder_edit.text() == ""
    dock.target_folder_edit.setText(b)
    dock._on_target_folder_changed()
    dock.target_crs_edit.setText(crs)
    return a, b


@pytest.mark.parametrize("copy_configuration", [True, False])
def test_plus_adds_the_flight_with_its_folder_and_crs(
        dock, quiet, monkeypatch, two_flights, copy_configuration):
    a, b = _meadow_and_a_draft(dock, two_flights)
    monkeypatch.setattr(type(dock), "_ask_new_flight_configuration",
                        lambda self: copy_configuration)
    dock.flight_add_btn.click()

    assert dock._flights() == [{"name": "meadow", "target_folder": a},
                               {"name": "Forest", "target_folder": b}]
    assert dock._active_flight()["name"] == "Forest"
    assert dock.target_folder_edit.text() == b
    assert dock.target_crs_edit.text() == "EPSG:32632"
    assert dock.flight_name_edit.text() == ""
    assert flights.load_config(b)["Input/TargetCrs"] == "EPSG:32632"
    # the flight that was left keeps its own
    assert flights.load_config(a)["Input/TargetCrs"] == "EPSG:32633"
    assert flights.load_config(a)["Input/TargetFolder"] == a


def test_entering_a_new_flight_leaves_the_active_one_alone(
        dock, quiet, two_flights):
    a, b = _meadow_and_a_draft(dock, two_flights)

    assert dock._flights() == [{"name": "meadow", "target_folder": a}]
    assert dock.get_config()["target_folder"] == a
    assert dock.get_config()["target_epsg"] == 32633
    dock.save_config_to_project()                   # saving the QGIS project
    assert flights.load_config(a)["Input/TargetCrs"] == "EPSG:32633"
    assert not flights.has_config(b)
    # no step runs on a flight that is half entered
    assert dock.validate_inputs([]) is False
    assert quiet["info"]


def test_what_belongs_to_the_active_flight_is_locked_meanwhile(
        dock, quiet, two_flights):
    _meadow_and_a_draft(dock, two_flights)
    tabs = dock.main_tabs
    assert [tabs.isTabEnabled(i) for i in range(tabs.count())] == \
        [True] + [False] * (tabs.count() - 1)
    assert not dock.thermal_video_paths_edit.isEnabled()
    assert dock.flight_add_btn.isEnabled()
    assert "Forest" in dock.flight_draft_label.text()
    assert "meadow" in dock.flight_draft_label.text()

    dock.flight_name_edit.clear()
    assert all(tabs.isTabEnabled(i) for i in range(tabs.count()))
    assert dock.thermal_video_paths_edit.isEnabled()
    assert dock.flight_draft_label.text() == ""


def test_clearing_the_name_goes_back_to_the_active_flight(
        dock, quiet, two_flights):
    a, _b = _meadow_and_a_draft(dock, two_flights)
    dock.flight_name_edit.clear()
    assert dock.target_folder_edit.text() == a
    assert dock.target_crs_edit.text() == "EPSG:32633"


def test_cancelling_keeps_what_was_entered(dock, quiet, monkeypatch,
                                           two_flights):
    _a, b = _meadow_and_a_draft(dock, two_flights)
    monkeypatch.setattr(type(dock), "_ask_new_flight_configuration",
                        lambda self: None)
    dock.add_flight()
    assert len(dock._flights()) == 1
    assert dock.flight_name_edit.text() == "Forest"
    assert dock.target_folder_edit.text() == b


def test_a_used_folder_is_refused_as_it_is_entered(dock, quiet, two_flights):
    a, _b = _meadow_and_a_draft(dock, two_flights)
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    assert quiet["warn"]
    assert dock.target_folder_edit.text() == ""
    assert dock.flight_name_edit.text() == "Forest"


def test_plus_takes_a_processed_folder_with_its_configuration(
        dock, quiet, two_flights):
    _a, b = two_flights
    flights.save_config(b, {"Detection/Confidence": "0.42",
                            "Input/TargetCrs": "EPSG:32631"})
    _meadow_and_a_draft(dock, two_flights)
    dock.add_flight()
    assert dock._active_flight() == {"name": "Forest", "target_folder": b}
    assert dock.confidence_spin.value() == pytest.approx(0.42)
    assert dock.target_crs_edit.text() == "EPSG:32631"


def test_switching_flights_drops_the_half_entered_one(
        dock, quiet, monkeypatch, two_flights, tmp_path):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    dock.flight_name_edit.setText("Lake")
    dock.target_folder_edit.setText(str(tmp_path / "lake"))

    dock.flight_combo.setCurrentIndex(0)

    assert dock.flight_name_edit.text() == ""
    assert dock.target_folder_edit.text() == a
    assert flights.load_config(b)["Input/TargetFolder"] == b


def test_a_new_project_drops_the_half_entered_flight(dock, quiet, two_flights):
    _meadow_and_a_draft(dock, two_flights)
    QgsProject.instance().clear()
    assert dock.flight_name_edit.text() == ""
    assert dock.target_folder_edit.text() == ""
    assert dock.thermal_video_paths_edit.isEnabled()


def test_enter_in_the_name_field_does_not_add_without_a_folder(
        dock, quiet, two_flights):
    dock.flight_name_edit.setText("Forest")
    dock.flight_name_edit.returnPressed.emit()
    assert dock._flights() == []


def test_a_name_must_be_unique(dock, quiet, monkeypatch, two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add_named(dock, monkeypatch, "MEADOW")
    assert len(dock._flights()) == 1
    assert quiet["warn"]


@pytest.mark.parametrize("reserved", ["Thermal", "RGB", "BAMBI Survey"])
def test_a_reserved_group_name_is_refused(dock, quiet, monkeypatch, reserved):
    """These title the plugin's own layer groups."""
    _add_named(dock, monkeypatch, reserved)
    assert dock._flights() == []


def test_the_target_folder_field_gives_the_new_flight_its_folder(
        dock, quiet, monkeypatch, two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add_named(dock, monkeypatch, "Forest")

    dock.target_folder_edit.setText(b)
    dock._on_target_folder_changed()

    assert dock._active_flight() == {"name": "Forest", "target_folder": b}
    assert len(dock._flights()) == 2


def test_the_target_folder_field_refuses_another_flights_folder(
        dock, quiet, monkeypatch, two_flights):
    """The check "+" used to make, now where the folder is entered."""
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add_named(dock, monkeypatch, "Forest")

    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    assert quiet["warn"]
    assert dock._active_flight()["name"] == "Forest"
    assert dock._active_flight()["target_folder"] == ""
    assert dock.target_folder_edit.text() == ""


def test_a_processed_folder_is_adopted_from_the_target_folder_field(
        dock, quiet, monkeypatch, two_flights):
    a, b = two_flights
    flights.save_config(b, {"Detection/Confidence": "0.42"})
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add_named(dock, monkeypatch, "Forest")
    seen = []
    monkeypatch.setattr(type(dock), "_confirm_existing_flight",
                        lambda self, folder, existing, leaving="":
                        seen.append(folder) or True)

    dock.target_folder_edit.setText(b)
    dock._on_target_folder_changed()

    assert seen == [b]
    assert dock._active_flight()["target_folder"] == b
    assert dock.target_folder_edit.text() == b


def test_declining_a_processed_folder_leaves_the_flight_without_one(
        dock, quiet, monkeypatch, two_flights):
    a, b = two_flights
    flights.save_config(b, {"Detection/Confidence": "0.42"})
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add_named(dock, monkeypatch, "Forest")
    monkeypatch.setattr(type(dock), "_confirm_existing_flight",
                        lambda self, folder, existing, leaving="": False)

    dock.target_folder_edit.setText(b)
    dock._on_target_folder_changed()

    assert dock._active_flight()["target_folder"] == ""
    assert dock.target_folder_edit.text() == ""


def test_only_one_flight_waits_for_its_folder(dock, quiet, monkeypatch,
                                              two_flights):
    """A flight keeps its configuration in its folder, so the next one is
    added once this one has a folder."""
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add_named(dock, monkeypatch, "Forest")
    _add_named(dock, monkeypatch, "Lake")

    assert [f["name"] for f in dock._flights()] == ["meadow", "Forest"]


def test_browse_and_add_uses_the_name_field(dock, quiet, monkeypatch,
                                            two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *a_, **k: b)
    monkeypatch.setattr(QInputDialog, "getText",
                        lambda *a_, **k: ("not used", True))
    monkeypatch.setattr(type(dock), "_ask_new_flight_configuration",
                        lambda self: True)
    dock.flight_name_edit.setText("Forest")
    dock.browse_and_add_flight()

    assert dock._active_flight() == {"name": "Forest", "target_folder": b}


def test_adding_a_second_flight_switches_to_it(dock, quiet, monkeypatch,
                                               two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add(dock, monkeypatch, b, "Forest")
    assert len(dock._flights()) == 2
    assert dock._active_flight()["name"] == "Forest"
    assert dock.target_folder_edit.text() == b


def test_two_flights_cannot_share_a_folder(dock, quiet, monkeypatch,
                                           two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add(dock, monkeypatch, a, "Duplicate")
    assert len(dock._flights()) == 1
    assert quiet["warn"], "the clash must be explained, not silently accepted"


def test_the_selector_is_enabled_only_with_several_flights(dock, quiet,
                                                           monkeypatch,
                                                           two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    assert not dock.flight_combo.isEnabled()

    _add(dock, monkeypatch, b, "Forest")
    assert dock.flight_combo.isEnabled()


# ---------------------------------------------------------------------------
# Switching swaps the whole form
# ---------------------------------------------------------------------------

def test_switching_flights_swaps_the_configuration(dock, quiet, monkeypatch,
                                                   two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.25)

    _add(dock, monkeypatch, b, "Forest")
    dock.confidence_spin.setValue(0.75)

    dock.flight_combo.setCurrentIndex(0)
    assert dock.confidence_spin.value() == pytest.approx(0.25)
    assert dock.target_folder_edit.text() == a

    dock.flight_combo.setCurrentIndex(1)
    assert dock.confidence_spin.value() == pytest.approx(0.75)


def test_configuration_lands_in_the_flights_own_store(dock, two_flights):
    """The folder becomes self-describing."""
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.42)
    dock.save_config_to_project()

    stored = flights.load_config(a)
    assert stored["Detection/Confidence"] == "0.42"


def test_switching_is_blocked_while_a_step_runs(dock, quiet, monkeypatch,
                                                two_flights):
    """Otherwise the log would describe a flight you are no longer looking at."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")

    dock.worker = object()
    try:
        dock.flight_combo.setCurrentIndex(0)
        assert dock._active_flight()["name"] == "Forest"   # unchanged
        assert quiet["info"]
    finally:
        dock.worker = None


# ---------------------------------------------------------------------------
# Layer groups follow the flight
# ---------------------------------------------------------------------------

def test_layer_groups_nest_under_the_flight(dock, two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    group = dock._create_layer_group("Detections (Thermal)")
    # 9.0.0: inside the flight, per camera
    camera = group.parent()
    assert camera is not None
    assert camera.name() == "Thermal"
    assert camera.parent().name() == "meadow"


def test_renaming_a_flight_renames_its_group(dock, quiet, monkeypatch,
                                             two_flights):
    """A stale group per rename would accumulate quickly."""
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock._create_layer_group("Detections (Thermal)")

    monkeypatch.setattr(QInputDialog, "getText",
                        lambda *a, **k: ("North Meadow", True))
    dock.rename_flight()

    root = QgsProject.instance().layerTreeRoot()
    assert root.findGroup("North Meadow") is not None
    assert root.findGroup("meadow") is None


def test_the_renamed_group_keeps_its_children(dock, quiet, monkeypatch,
                                              two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock._create_layer_group("Detections (Thermal)")

    monkeypatch.setattr(QInputDialog, "getText",
                        lambda *a, **k: ("North Meadow", True))
    dock.rename_flight()

    group = QgsProject.instance().layerTreeRoot().findGroup("North Meadow")
    assert group.findGroup("Detections (Thermal)") is not None


def test_each_flight_gets_its_own_group(dock, quiet, monkeypatch, two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock._create_layer_group("Detections (Thermal)")

    _add(dock, monkeypatch, b, "Forest")
    dock._create_layer_group("Detections (Thermal)")

    root = QgsProject.instance().layerTreeRoot()
    assert root.findGroup("meadow") is not None
    assert root.findGroup("Forest") is not None


def test_renaming_onto_an_existing_name_is_refused(dock, quiet, monkeypatch,
                                                   two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("meadow", True))
    dock.rename_flight()
    assert quiet["warn"]
    assert dock._active_flight()["name"] == "Forest"


# ---------------------------------------------------------------------------
# What a new flight starts with
# ---------------------------------------------------------------------------

def test_a_new_flight_clears_the_recordings(dock, quiet, monkeypatch,
                                            two_flights):
    """Otherwise the previous flight's data is processed again."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.airdata_path_edit.setText("/previous/airdata.csv")
    dock.dem_path_edit.setText("/previous/dem.glb")

    _add(dock, monkeypatch, b, "Forest")

    assert dock.airdata_path_edit.text() == ""
    assert dock.dem_path_edit.text() == ""


def test_copying_keeps_the_processing_settings(dock, quiet, monkeypatch,
                                               two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.33)

    _add(dock, monkeypatch, b, "Forest", copy_configuration=True)
    assert dock.confidence_spin.value() == pytest.approx(0.33)


def test_defaults_reset_the_processing_settings(dock, quiet, monkeypatch,
                                                two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.33)

    _add(dock, monkeypatch, b, "Forest", copy_configuration=False)
    assert dock.confidence_spin.value() != pytest.approx(0.33)


def test_cancelling_the_configuration_prompt_adds_nothing(dock, quiet,
                                                          monkeypatch,
                                                          two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add(dock, monkeypatch, b, "Forest", copy_configuration=None)
    assert len(dock._flights()) == 1
    assert dock.target_folder_edit.text() == a


def test_the_new_flight_keeps_its_own_target_folder(dock, quiet, monkeypatch,
                                                    two_flights):
    """Clearing the inputs must not clear the folder that was just chosen."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add(dock, monkeypatch, b, "Forest")
    assert dock.target_folder_edit.text() == b


def test_the_prompt_offers_three_choices(dock):
    """Copy, default, cancel - cancel must not read as "use defaults"."""
    import inspect

    source = inspect.getsource(type(dock)._ask_new_flight_configuration)
    assert "copy configurations" in source
    assert "default configurations" in source
    assert "Cancel" in source


# ---------------------------------------------------------------------------
# Removing a flight
# ---------------------------------------------------------------------------

def _confirm(monkeypatch, dock, answer):
    monkeypatch.setattr(type(dock), "_confirm_remove_flight",
                        lambda self, flight: answer)


def test_removing_takes_the_flight_out_of_the_project(dock, quiet, monkeypatch,
                                                      two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")

    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    assert [f["name"] for f in dock._flights()] == ["meadow"]


def test_removing_needs_the_confirmation(dock, quiet, monkeypatch,
                                         two_flights):
    """The pop-up is the whole safeguard, so declining must change nothing."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")

    _confirm(monkeypatch, dock, False)
    dock.remove_flight()

    assert len(dock._flights()) == 2
    assert dock.target_folder_edit.text() == b


def test_removing_leaves_the_target_folder_on_disk(dock, quiet, monkeypatch,
                                                   two_flights):
    """A flight is days of processing; removing it from a project says
    nothing about the outputs."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    dock.save_config_to_project()
    assert flights.has_config(b)

    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    assert os.path.isdir(b)
    assert flights.has_config(b)


def test_the_removed_flights_folder_can_be_added_again(dock, quiet, monkeypatch,
                                                       two_flights):
    """It comes back as an existing flight, because removing it left the
    folder and its configuration alone."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    _add_existing(dock, monkeypatch, b, "Forest again")
    assert len(dock._flights()) == 2
    assert dock.target_folder_edit.text() == b


def test_removing_switches_to_the_remaining_flight(dock, quiet, monkeypatch,
                                                   two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")

    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    assert dock._active_flight()["target_folder"] == a
    assert dock.target_folder_edit.text() == a


def test_removing_takes_the_layer_group_with_it(dock, quiet, monkeypatch,
                                                two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    root = QgsProject.instance().layerTreeRoot()
    root.addGroup("Forest")

    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    assert root.findGroup("Forest") is None


def test_the_other_flights_group_is_left_alone(dock, quiet, monkeypatch,
                                               two_flights):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    root = QgsProject.instance().layerTreeRoot()
    root.addGroup("meadow")
    root.addGroup("Forest")

    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    assert root.findGroup("meadow") is not None


def test_removing_the_last_flight_clears_the_target_folder(dock, quiet,
                                                           monkeypatch,
                                                           two_flights):
    """Otherwise the next save would write straight back into the folder
    that was just removed."""
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _confirm(monkeypatch, dock, True)
    dock.remove_flight()

    assert dock._flights() == []
    assert dock.target_folder_edit.text() == ""


def test_removing_is_refused_while_a_step_runs(dock, quiet, monkeypatch,
                                               two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.worker = object()
    _confirm(monkeypatch, dock, True)
    try:
        dock.remove_flight()
    finally:
        dock.worker = None

    assert len(dock._flights()) == 1
    assert quiet["info"]


def test_removing_nothing_says_so(dock, quiet, monkeypatch):
    _confirm(monkeypatch, dock, True)
    dock.remove_flight()
    assert quiet["info"]


def test_the_button_is_disabled_without_a_flight(dock):
    assert dock.flight_remove_btn.isEnabled() is False


def test_the_button_is_enabled_once_a_flight_exists(dock, two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    assert dock.flight_remove_btn.isEnabled() is True


def test_the_confirmation_states_that_nothing_is_deleted(dock):
    """The dialog is the only place a user learns the folder survives."""
    import inspect

    source = inspect.getsource(type(dock)._confirm_remove_flight)
    assert "Nothing on disk is deleted" in source
    assert "Cancel" in source


# ---------------------------------------------------------------------------
# Adding a flight that was processed before
# ---------------------------------------------------------------------------

def _add_existing(dock, monkeypatch, folder, name, accept=True):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *a, **k: folder)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (name, True))
    monkeypatch.setattr(type(dock), "_confirm_existing_flight",
                        lambda self, folder, existing, leaving="": accept)
    dock.browse_and_add_flight()


def test_an_existing_folder_is_adopted_with_its_configuration(dock, quiet,
                                                              monkeypatch,
                                                              two_flights):
    """The whole point of storing configuration beside the results: the
    settings that produced them come back with the folder."""
    a, b = two_flights
    flights.save_config(b, {"Input/TargetFolder": b,
                            "Detection/Confidence": "0.42"})

    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.9)

    _add_existing(dock, monkeypatch, b, "Forest")

    assert dock.confidence_spin.value() == pytest.approx(0.42)
    assert dock.target_folder_edit.text() == b


def test_an_existing_folder_skips_the_copy_or_default_prompt(dock, quiet,
                                                             monkeypatch,
                                                             two_flights):
    """Neither answer applies: the folder brings its own configuration."""
    a, b = two_flights
    flights.save_config(b, {"Detection/Confidence": "0.42"})
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    asked = []
    monkeypatch.setattr(type(dock), "_ask_new_flight_configuration",
                        lambda self: asked.append(True) or True)
    _add_existing(dock, monkeypatch, b, "Forest")

    assert asked == []
    assert len(dock._flights()) == 2


def test_declining_adds_nothing(dock, quiet, monkeypatch, two_flights):
    a, b = two_flights
    flights.save_config(b, {"Detection/Confidence": "0.42"})
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add_existing(dock, monkeypatch, b, "Forest", accept=False)

    assert len(dock._flights()) == 1
    assert dock.target_folder_edit.text() == a


def test_adopting_does_not_overwrite_the_stored_configuration(dock, quiet,
                                                              monkeypatch,
                                                              two_flights):
    a, b = two_flights
    flights.save_config(b, {"Input/TargetFolder": b,
                            "Detection/Confidence": "0.42"})
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.9)

    _add_existing(dock, monkeypatch, b, "Forest")

    assert flights.load_config(b)["Detection/Confidence"] == "0.42"


def test_results_without_a_configuration_are_still_adopted(dock, quiet,
                                                           monkeypatch,
                                                           two_flights):
    """A migrated 5.x folder has stores but no stored settings."""
    a, b = two_flights
    os.makedirs(os.path.join(b, "bambi_t"), exist_ok=True)
    store.open_store(store.stage_path(b, store.DETECTIONS, "t"),
                     store.DETECTIONS, "t").close()

    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.confidence_spin.setValue(0.9)

    _add_existing(dock, monkeypatch, b, "Forest")

    assert len(dock._flights()) == 2
    assert dock.target_folder_edit.text() == b
    # Nothing to load, so the settings are left exactly as they were rather
    # than pulled from the previous flight via the QGIS project.
    assert dock.confidence_spin.value() == pytest.approx(0.9)


def test_an_empty_folder_takes_the_new_flight_path(dock, quiet, monkeypatch,
                                                   two_flights):
    """Unprocessed folders must still clear the inputs and ask about the
    configuration."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    dock.airdata_path_edit.setText("C:/somewhere/flight.csv")

    _add(dock, monkeypatch, b, "Forest")

    assert dock.airdata_path_edit.text() == ""


def test_a_folder_already_used_by_a_flight_is_still_refused(dock, quiet,
                                                            monkeypatch,
                                                            two_flights):
    """Adopting must not become a way around the one-folder-one-flight rule."""
    a, _b = two_flights
    flights.save_config(a, {"Detection/Confidence": "0.42"})
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()

    _add_existing(dock, monkeypatch, a, "Meadow again")

    assert len(dock._flights()) == 1
    assert quiet["warn"]


def test_the_confirmation_lists_what_was_found(dock, two_flights):
    a, _b = two_flights
    flights.save_config(a, {"Detection/Confidence": "0.42"})
    store.open_store(store.stage_path(a, store.TRACKS, "t"),
                     store.TRACKS, "t").close()

    found = flights.describe_existing(a)
    assert found["is_flight"] is True
    assert "tracks (thermal)" in found["results"]


def test_the_flight_box_explains_the_folder_rule(dock):
    """The one-folder-one-flight rule is enforced but not obvious, so it is
    stated where a flight is added rather than only in the refusal."""
    from qgis.PyQt.QtWidgets import QGroupBox, QLabel

    box = next(g for g in dock.findChildren(QGroupBox) if g.title() == "Flight")
    texts = [label.text() for label in box.findChildren(QLabel)]
    assert any("target folder" in text for text in texts)


def test_the_outputs_are_set_in_the_flight_box(dock):
    """The target folder is the first thing a new flight needs, so it is
    where the flight is named, not in a box further down."""
    from qgis.PyQt.QtWidgets import QGroupBox

    boxes = {g.title(): g for g in dock.findChildren(QGroupBox)}
    for widget in (dock.target_folder_edit, dock.migrate_btn,
                   dock.target_crs_edit, dock.target_crs_auto_btn,
                   dock.legacy_text_outputs_check):
        assert boxes["Flight"].isAncestorOf(widget)
    assert "Output Configuration" not in boxes


def test_the_flight_info_wraps(dock):
    """A label that does not wrap widens every tab."""
    from qgis.PyQt.QtWidgets import QGroupBox, QLabel

    box = next(g for g in dock.findChildren(QGroupBox) if g.title() == "Flight")
    for label in box.findChildren(QLabel):
        if "target folder" in label.text():
            assert label.wordWrap() is True


def test_a_flight_without_a_target_folder_shows_nothing_processed(
        dock, quiet, monkeypatch, two_flights):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    for step in ("extract_thermal_frames", "detection", "tracking",
                 "orthomosaic", "embeddings", "perpendicular"):
        dock.update_status(step, "🟢 Completed")

    _add_named(dock, monkeypatch, "Forest")

    for label in (dock.extract_status, dock.detect_status, dock.track_status,
                  dock.orthomosaic_status, dock.embeddings_status,
                  dock.perpendicular_status):
        assert "Completed" not in label.text()


# ---------------------------------------------------------------------------
# While a step runs
# ---------------------------------------------------------------------------

@pytest.fixture
def running(dock, monkeypatch):
    """A step that has been started the way the dock starts one - but never
    finishes. The guards used to look at an attribute nothing set, which the
    tests set by hand; this goes through start_worker instead."""
    from bambi_wildlife_detection.dock import step_runner

    class Idle:
        def __init__(self, *args, **kwargs):
            self.finished = self.error = self.progress = self.log = self
            self.started = self

        def connect(self, *_args):
            pass

        def moveToThread(self, *_args):
            pass

        def start(self):
            pass

        def run(self):
            pass

        def quit(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr(step_runner, "ProcessingWorker", Idle)
    monkeypatch.setattr(step_runner, "QThread", Idle)

    def start():
        dock.start_worker("flight_route")
        assert dock._step_is_running()

    yield start
    dock.worker = None


def test_a_started_step_blocks_switching(dock, quiet, monkeypatch,
                                         two_flights, running):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    running()

    dock.flight_combo.setCurrentIndex(0)

    assert dock._active_flight()["name"] == "Forest"
    assert dock.flight_combo.currentIndex() == 1
    assert quiet["info"]


def test_a_started_step_blocks_adding_a_flight(dock, quiet, monkeypatch,
                                               two_flights, running):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    running()

    _add(dock, monkeypatch, b, "Forest")            # browse and add
    dock.flight_name_edit.setText("Ridge")
    dock.add_flight()                                # by name

    assert len(dock._flights()) == 1
    assert len(quiet["info"]) == 2


def test_a_started_step_blocks_removing_the_flight(dock, quiet, monkeypatch,
                                                   two_flights, running):
    a, _b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _confirm(monkeypatch, dock, True)
    running()

    dock.remove_flight()

    assert len(dock._flights()) == 1
    assert quiet["info"]


def test_a_started_step_keeps_the_flight_in_its_folder(dock, quiet,
                                                       monkeypatch,
                                                       two_flights, running):
    """Typing another target folder moves the flight; under a running step
    the results would be reported against a folder they are not in."""
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    running()

    dock.target_folder_edit.setText(b)
    dock._on_target_folder_changed()

    assert dock._active_flight()["target_folder"] == a
    assert dock.target_folder_edit.text() == a
    assert quiet["info"]


def test_once_the_step_has_finished_flights_can_be_switched(
        dock, quiet, monkeypatch, two_flights, running):
    a, b = two_flights
    dock.target_folder_edit.setText(a)
    dock._on_target_folder_changed()
    _add(dock, monkeypatch, b, "Forest")
    running()
    dock.on_worker_finished("flight_route", False)

    dock.flight_combo.setCurrentIndex(0)

    assert dock._active_flight()["target_folder"] == a



# ---------------------------------------------------------------------------
# What a new flight starts from
# ---------------------------------------------------------------------------

def _first_flight(dock, folder):
    dock.target_folder_edit.setText(folder)
    dock.target_crs_edit.setText("EPSG:32633")
    dock._on_target_folder_changed()


def test_a_default_flight_starts_as_a_new_form_does(dock, quiet, monkeypatch,
                                                    two_flights):
    """ "Default configuration" took the values a project saved before a
    setting existed is loaded with - photo mode, crop padding 0.10 (the
    classifiers were trained with 0.25), the first-frame orthomosaic, no
    measured flight-log margin - instead of what a new form shows."""
    a, b = two_flights
    pristine = dict(dock._pristine_config)
    _first_flight(dock, a)
    # the first flight is configured differently
    dock.video_mode_check.setChecked(False)
    dock.classification_padding_spin.setValue(0.5)
    dock.ortho_method_combo.setCurrentIndex(1)
    dock.airdata_padding_auto_check.setChecked(False)

    _add(dock, monkeypatch, b, "Forest", copy_configuration=False)

    now = dock._current_config_values()
    different = {key: (pristine[key], now[key]) for key in pristine
                 if pristine[key] != now[key] and key != "Input/TargetFolder"}
    assert different == {}
    assert dock.video_mode_check.isChecked()
    assert dock.classification_padding_spin.value() == 0.25
    assert dock.ortho_method_combo.currentIndex() == 4
    assert dock.airdata_padding_auto_check.isChecked()


def test_a_copied_flight_keeps_the_settings_and_a_new_forms_inputs(
        dock, quiet, monkeypatch, two_flights):
    """The recordings are cleared whichever way - to what a new form shows,
    which is video mode (it switched to photo mode)."""
    a, b = two_flights
    _first_flight(dock, a)
    dock.classification_padding_spin.setValue(0.5)
    dock.ortho_method_combo.setCurrentIndex(1)

    _add(dock, monkeypatch, b, "Forest", copy_configuration=True)

    assert dock.classification_padding_spin.value() == 0.5
    assert dock.ortho_method_combo.currentIndex() == 1
    assert dock.video_mode_check.isChecked() == \
        dock._pristine_config["Input/VideoMode"]


def test_the_stored_defaults_the_classifiers_depend_on_are_the_forms(dock):
    """A flight whose store has no value is loaded with the schema's."""
    from bambi_wildlife_detection.core import config_schema
    from bambi_wildlife_detection.core.classification import CropConfig

    defaults = {entry.key: entry.default
                for entry in config_schema.CONFIG_ENTRIES}
    assert defaults["Classification/CropPadding"] == CropConfig().padding
    assert dock._pristine_config["Classification/CropPadding"] == \
        CropConfig().padding
    assert defaults["Classification/CropSize"] == CropConfig().size == \
        dock._pristine_config["Classification/CropSize"]


# ---------------------------------------------------------------------------
# A new QGIS project starts without flights
# ---------------------------------------------------------------------------

def test_a_new_project_has_no_flights(dock, quiet, two_flights):
    """The form was emptied but the flights stayed, one of them active."""
    a, _b = two_flights
    _first_flight(dock, a)
    dock.flight_name_edit.setText("half typed")

    QgsProject.instance().clear()

    assert dock._flights() == []
    assert dock._active_flight() is None
    assert dock.flight_combo.count() == 0
    assert dock.target_folder_edit.text() == ""
    assert dock.flight_name_edit.text() == ""
    assert not dock.flight_remove_btn.isEnabled()


def test_the_previous_projects_flight_is_not_pointed_at_the_new_folder(
        dock, quiet, monkeypatch, two_flights):
    a, b = two_flights
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: "Meadow")
    _first_flight(dock, a)
    dock.confidence_spin.setValue(0.9)
    dock.save_config_to_project()

    QgsProject.instance().clear()
    monkeypatch.setattr(type(dock), "_prompt_flight_name",
                        lambda self, folder: "Forest")
    dock.target_folder_edit.setText(b)
    dock._on_target_folder_changed()

    assert dock._flights() == [{"name": "Forest", "target_folder": b}]
    assert flights.load_config(a)["Detection/Confidence"] == "0.9"


def test_saving_the_new_project_does_not_carry_the_old_flights(
        dock, quiet, two_flights):
    import json

    from bambi_wildlife_detection.gui_utils import PLUGIN_SCOPE

    a, _b = two_flights
    _first_flight(dock, a)
    project = QgsProject.instance()
    project.clear()

    dock._on_project_write(None)

    stored, _ok = project.readEntry(PLUGIN_SCOPE, "Flights/List", "")
    assert json.loads(stored) == []


def test_a_new_project_shows_nothing_as_processed(dock, quiet, two_flights):
    a, _b = two_flights
    _first_flight(dock, a)
    for step in ("extract_thermal_frames", "detection", "tracking"):
        dock.update_status(step, "🟢 Completed")

    QgsProject.instance().clear()

    for label in (dock.extract_status, dock.detect_status, dock.track_status):
        assert "Completed" not in label.text()
