# -*- coding: utf-8 -*-
"""Input tab: a missing SRT or flight log, approximated from the other
(core.flight_log_approx) - the buttons, what they fill in and the note
that stays while the approximated file is in use.

Run via the QGIS image only::

    docker compose run --rm qgis-tests
"""
import os

import pytest

from qgis.PyQt.QtWidgets import QMessageBox

from bambi_wildlife_detection.core import flight_log_approx as fla


@pytest.fixture
def said(monkeypatch):
    shown = {"warning": [], "information": [], "critical": []}
    for kind, texts in shown.items():
        monkeypatch.setattr(
            QMessageBox, kind,
            lambda _parent, _title, text, *a, _t=texts, **k: _t.append(text))
    return shown


@pytest.fixture
def flight(dock, tmp_path, said):
    folder = tmp_path / "flight"
    folder.mkdir()
    blocked = dock.target_folder_edit.blockSignals(True)
    dock.target_folder_edit.setText(str(folder))
    dock.target_folder_edit.blockSignals(blocked)
    dock.tz_auto_check.setChecked(False)
    return str(folder)


def made_srt(monkeypatch, calls):
    def make(videos, log_path, folder, utc_offset_hours=0.0, **more):
        calls.append((list(videos), log_path, folder, utc_offset_hours))
        os.makedirs(folder, exist_ok=True)
        files = []
        for video in videos:
            path = os.path.join(folder, os.path.splitext(
                os.path.basename(video))[0] + ".srt")
            open(path, "w").close()
            files.append(path)
        return {"files": files, "assumed": ["frames evenly spaced"],
                "frames": 900}
    monkeypatch.setattr(fla, "srt_from_airdata", make)


def test_each_missing_file_has_its_button(dock):
    for name in ("thermal_srt_approx_btn", "rgb_srt_approx_btn",
                 "airdata_approx_btn"):
        button = getattr(dock, name)
        assert button.text() == "Approximate…", name
        assert "first look" in button.toolTip(), name
    assert dock.thermal_video_group.body.isAncestorOf(
        dock.thermal_srt_approx_btn)
    assert dock.approximated_label.isHidden()


def test_an_srt_needs_videos_and_the_log(dock, flight, said):
    dock.approximate_srt("t")

    assert "videos and the AirData flight log" in said["warning"][-1]
    assert dock.thermal_srt_paths_edit.text() == ""


def test_an_approximated_file_needs_a_flight_to_belong_to(dock, said):
    blocked = dock.target_folder_edit.blockSignals(True)
    dock.target_folder_edit.setText("")
    dock.target_folder_edit.blockSignals(blocked)
    dock.thermal_video_paths_edit.setText("/data/a_T.MP4")
    dock.airdata_path_edit.setText("/data/log.csv")

    dock.approximate_srt("t")

    assert "target folder first" in said["warning"][-1]


def test_the_srt_is_made_filled_in_and_noted(dock, flight, said,
                                             monkeypatch):
    calls = []
    made_srt(monkeypatch, calls)
    dock.thermal_video_paths_edit.setText("/data/a_T.MP4, /data/b_T.MP4")
    dock.airdata_path_edit.setText("/data/log.csv")
    dock.embedded_srt_check.setChecked(True)

    dock.approximate_srt("t")

    videos, log_path, folder, _offset = calls[0]
    assert videos == ["/data/a_T.MP4", "/data/b_T.MP4"]
    assert log_path == "/data/log.csv"
    assert folder == os.path.join(flight, "approximated", "srt_t")
    assert dock.thermal_srt_paths_edit.text() == ", ".join(
        os.path.join(folder, name) for name in ("a_T.srt", "b_T.srt"))
    # separate files now, not the stream inside the video
    assert not dock.embedded_srt_check.isChecked()
    assert fla.SRT_T in fla.read_marks(flight)
    assert not dock.approximated_label.isHidden()
    assert "Thermal SRT (from the flight log) is approximated" in \
        dock.approximated_label.text()
    assert "first look" in said["information"][-1]
    assert "frames evenly spaced" in said["information"][-1]


def test_the_rgb_camera_has_its_own(dock, flight, said, monkeypatch):
    calls = []
    made_srt(monkeypatch, calls)
    dock.rgb_video_paths_edit.setText("/data/a_W.MP4")
    dock.airdata_path_edit.setText("/data/log.csv")

    dock.approximate_srt("w")

    assert calls[0][2].endswith(os.path.join("approximated", "srt_w"))
    assert dock.rgb_srt_paths_edit.text().endswith("a_W.srt")
    assert dock.thermal_srt_paths_edit.text() == ""
    assert fla.SRT_W in fla.read_marks(flight)


def test_the_real_file_in_its_place_ends_the_note(dock, flight, said,
                                                  monkeypatch):
    made_srt(monkeypatch, [])
    dock.thermal_video_paths_edit.setText("/data/a_T.MP4")
    dock.airdata_path_edit.setText("/data/log.csv")
    dock.approximate_srt("t")
    assert not dock.approximated_label.isHidden()

    dock.thermal_srt_paths_edit.setText("/data/a_T.SRT")

    assert dock.approximated_label.isHidden()


def test_what_cannot_be_done_is_said_and_nothing_is_filled_in(
        dock, flight, said, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise fla.ApproximationError("The flight log marks no video")

    monkeypatch.setattr(fla, "srt_from_airdata", refuse)
    dock.thermal_video_paths_edit.setText("/data/a_T.MP4")
    dock.airdata_path_edit.setText("/data/log.csv")

    dock.approximate_srt("t")

    assert said["warning"][-1] == "The flight log marks no video"
    assert dock.thermal_srt_paths_edit.text() == ""
    assert fla.read_marks(flight) == {}


def test_a_flight_log_needs_srts(dock, flight, said):
    dock.approximate_airdata()

    assert "SRT files of a camera first" in said["warning"][-1]


def test_the_flight_log_is_made_from_the_srts_that_are_there(
        dock, flight, said, monkeypatch):
    calls = []

    def make(srts, target, utc_offset_hours=0.0, **more):
        calls.append((list(srts), target))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        open(target, "w").close()
        return {"files": [target], "rows": 1200,
                "assumed": ["positions come from the SRT"]}

    monkeypatch.setattr(fla, "airdata_from_srt", make)
    dock.rgb_srt_paths_edit.setText("/data/a_W.SRT")      # no thermal ones

    dock.approximate_airdata()

    expected = os.path.join(flight, "approximated", "airdata_from_srt.csv")
    assert calls == [(["/data/a_W.SRT"], expected)]
    assert dock.airdata_path_edit.text() == expected
    assert fla.AIRDATA in fla.read_marks(flight)
    assert "Flight log (from the SRT) is approximated" in \
        dock.approximated_label.text()
    assert "1200 rows" in said["information"][-1]


def test_an_extraction_says_so_in_its_log(flight):
    from bambi_wildlife_detection import bambi_processing

    made = os.path.join(flight, "approximated", "srt_t", "a_T.srt")
    fla.mark(flight, fla.SRT_T, [made], ["/data/log.csv"], ["evenly spaced"])
    lines = []

    bambi_processing._warn_approximated_inputs(
        {"target_folder": flight, "thermal_srt_paths": [made],
         "airdata_path": "/data/log.csv"}, lines.append)

    assert len(lines) == 1
    assert lines[0].startswith("WARNING: Thermal SRT (from the flight log)")

    lines.clear()
    bambi_processing._warn_approximated_inputs(
        {"target_folder": flight, "thermal_srt_paths": ["/data/real.SRT"]},
        lines.append)
    assert lines == []


# ---------------------------------------------------------------------------
# Photo mode, and SRTs inside the videos
# ---------------------------------------------------------------------------

def test_photos_have_no_srt_to_make_a_flight_log_from(dock, flight, said,
                                                      monkeypatch):
    """In photo mode a missing flight log is made from the photos' EXIF
    data anyway; the button would promise something else."""
    monkeypatch.setattr(fla, "airdata_from_srt", lambda *a, **k: pytest.fail(
        "nothing to approximate from"))
    assert not dock.airdata_approx_btn.isHidden()

    dock.video_mode_check.setChecked(False)

    assert dock.airdata_approx_btn.isHidden()
    assert not dock._airdata_exif_info_label.isHidden()
    dock.approximate_airdata()                      # e.g. from a script
    assert said["warning"] == [] and dock.airdata_path_edit.text() == ""

    dock.video_mode_check.setChecked(True)
    assert not dock.airdata_approx_btn.isHidden()


def test_the_photo_groups_are_folded_too(dock):
    dock.video_mode_check.setChecked(False)

    assert dock.thermal_photo_group.isCollapsed()
    assert dock.rgb_photo_group.isCollapsed()
    assert dock.thermal_photo_group.note() == "optional, not set"


def test_srts_inside_the_videos_are_taken_out_for_the_flight_log(
        dock, flight, said, monkeypatch):
    calls = []

    def make(srts, target, utc_offset_hours=0.0, **more):
        calls.append(list(srts))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        open(target, "w").close()
        return {"files": [target], "rows": 10, "assumed": ["coarse"]}

    monkeypatch.setattr(fla, "airdata_from_srt", make)
    monkeypatch.setattr(
        type(dock), "_resolve_embedded_srts",
        lambda self, videos: [video + ".srt" for video in videos])
    dock.thermal_video_paths_edit.setText("/data/a_T.MP4")
    dock.embedded_srt_check.setChecked(True)

    dock.approximate_airdata()

    assert calls == [["/data/a_T.MP4.srt"]]
    assert dock.airdata_path_edit.text().endswith("airdata_from_srt.csv")
