# -*- coding: utf-8 -*-
"""The thermal and RGB groups of the Input tab are folded until they hold
something (9.1.1): most flights use one camera, and two open groups read
as "fill in both".

Run via the QGIS image only::

    docker compose run --rm qgis-tests
"""
import pytest

from bambi_wildlife_detection.gui_utils import CollapsibleGroupBox

GROUPS = ("thermal_video_group", "rgb_video_group", "thermal_photo_group",
          "rgb_photo_group")


def test_all_four_are_folded_on_a_new_form(dock):
    for name in GROUPS:
        group = getattr(dock, name)
        assert isinstance(group, CollapsibleGroupBox), name
        assert group.isCollapsed(), name
        assert group.note() == "optional, not set", name


def test_their_headings_are_the_old_titles(dock):
    assert [getattr(dock, name).title() for name in GROUPS] == [
        "Thermal Video Inputs", "RGB Video Inputs", "Thermal Photo Inputs",
        "RGB Photo Inputs"]


def test_the_fields_are_inside_the_groups(dock):
    assert dock.thermal_video_group.body.isAncestorOf(
        dock.thermal_video_paths_edit)
    assert dock.thermal_video_group.body.isAncestorOf(
        dock.thermal_calib_preset_combo)
    assert dock.rgb_video_group.body.isAncestorOf(dock.rgb_srt_paths_edit)
    assert dock.thermal_photo_group.body.isAncestorOf(
        dock.thermal_photo_dir_edit)
    assert dock.rgb_photo_group.body.isAncestorOf(dock.rgb_photo_filter_check)


def test_a_group_that_gets_something_opens_and_says_what(dock):
    dock.thermal_video_paths_edit.setText("/data/a_T_1.mp4, /data/a_T_2.mp4")

    assert not dock.thermal_video_group.isCollapsed()
    assert dock.thermal_video_group.note() == "2 videos"
    # the other camera is nobody's business
    assert dock.rgb_video_group.isCollapsed()


def test_one_video_is_one_video(dock):
    dock.rgb_video_paths_edit.setText("/data/a_W_1.mp4")

    assert dock.rgb_video_group.note() == "1 video"


def test_a_photo_group_names_its_folder(dock):
    dock.thermal_photo_dir_edit.setText("/data/flight 7/thermal/")

    assert not dock.thermal_photo_group.isCollapsed()
    assert dock.thermal_photo_group.note() == "thermal"


def test_emptying_a_field_does_not_fold_the_group_under_the_user(dock):
    dock.thermal_video_paths_edit.setText("/data/a_T_1.mp4")

    dock.thermal_video_paths_edit.setText("")

    assert not dock.thermal_video_group.isCollapsed()
    assert dock.thermal_video_group.note() == "optional, not set"


def test_a_group_folded_by_hand_stays_folded_when_the_other_changes(dock):
    dock.thermal_video_paths_edit.setText("/data/a_T_1.mp4")
    dock.thermal_video_group.setCollapsed(True)

    dock.rgb_video_paths_edit.setText("/data/a_W_1.mp4")

    assert dock.thermal_video_group.isCollapsed()
    assert dock.thermal_video_group.note() == "1 video"      # still said
    assert not dock.rgb_video_group.isCollapsed()


def test_a_reset_folds_them_again(dock):
    dock.thermal_video_paths_edit.setText("/data/a_T_1.mp4")
    dock.rgb_photo_dir_edit.setText("/data/rgb")

    dock.reset_config_to_defaults()

    for name in GROUPS:
        assert getattr(dock, name).isCollapsed(), name


def test_a_loaded_flight_shows_the_camera_it_uses(dock):
    """What a flight has stored decides, not what the form showed before:
    a thermal-only flight opens thermal and folds RGB."""
    dock.rgb_video_paths_edit.setText("/data/earlier_W.mp4")
    assert not dock.rgb_video_group.isCollapsed()

    dock.rgb_video_paths_edit.blockSignals(True)       # as a load sets it
    dock.rgb_video_paths_edit.setText("")
    dock.thermal_video_paths_edit.blockSignals(True)
    dock.thermal_video_paths_edit.setText("/data/b_T.mp4")
    dock.rgb_video_paths_edit.blockSignals(False)
    dock.thermal_video_paths_edit.blockSignals(False)
    dock._sync_camera_groups()

    assert not dock.thermal_video_group.isCollapsed()
    assert dock.thermal_video_group.note() == "1 video"
    assert dock.rgb_video_group.isCollapsed()
    assert dock.rgb_video_group.note() == "optional, not set"


@pytest.mark.parametrize("text, what, note", [
    ("", "video", "optional, not set"),
    ("   ", "folder", "optional, not set"),
    ("a.mp4,b.mp4, ,c.mp4", "video", "3 videos"),
    ("/x/y/rgb", "folder", "rgb"),
])
def test_what_a_heading_says(dock, text, what, note):
    assert dock._camera_group_note(text, what) == note
