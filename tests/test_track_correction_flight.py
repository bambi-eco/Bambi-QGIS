# -*- coding: utf-8 -*-
"""The track-based correction on a real (small) flight: its tracks come
out of the store, and its projector puts a box where the plugin's own
Geo-Reference step puts it - the wizard measures with the camera the
pipeline works with."""
import json

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("trimesh")
pytest.importorskip("alfspy")
pytest.importorskip("bambi")
pytest.importorskip("gltflib")

from bambi_wildlife_detection.core import (  # noqa: E402
    detection_store, flight_viewer as fv, poses, track_correction as tc,
    track_store)

from .test_trex_import import (  # noqa: E402,F401 - flight is a fixture
    HEIGHT, N_FRAMES, WIDTH, _import, flight)


def projector_of(root, config):
    dem = fv.load_dem(config["dem_path"])
    return tc.Projector(poses.load_images(root, "t"), (WIDTH, HEIGHT),
                        fv.make_caster(dem))


def test_imported_tracks_are_what_it_works_with(flight):  # noqa: F811
    _import(flight)

    tracks, notes = tc.load_tracks(flight["root"], "t")

    assert len(tracks) == 2
    assert {track.kind for track in tracks} == {"trex"}
    assert all(len(track.points) == N_FRAMES for track in tracks)
    assert tracks[0].points[0][0] == 0
    # the middle of the first box: 200..220 by 250..270
    assert tracks[0].points[0][1:] == (210.0, 260.0)
    assert notes == []


def test_a_trackers_tracks_are_left_out_with_the_reason(flight):  # noqa: F811
    root = flight["root"]
    detection_store.record_detections(root, "t", [
        {"frame": frame, "x1": 10, "y1": 10, "x2": 30, "y2": 30,
         "confidence": 0.9} for frame in range(N_FRAMES)])
    ids = detection_store.detection_ids(root, "t", detection_store.DETECTOR)
    track_store.record_tracks(
        root, "t", [{"track_id": 1, "detection_id": i} for i in ids],
        kind="builtin", tracker="built-in (geo-referenced)")

    tracks, notes = tc.load_tracks(root, "t")

    assert tracks == []
    assert any("are not used" in note and "built-in" in note
               for note in notes)


def test_a_camera_without_tracks_says_so(flight):  # noqa: F811
    tracks, notes = tc.load_tracks(flight["root"], "t")

    assert tracks == [] and notes == ["This camera has no tracks."]


def test_it_puts_a_box_where_the_pipeline_puts_it(flight):  # noqa: F811
    _import(flight)
    root = flight["root"]
    project = projector_of(root, flight["config"])
    stored = {row["detection_id"]: row
              for row in track_store.load_georeferenced(root, "t")}
    pixels = {row["detection_id"]: row
              for row in track_store.load_detections(root, "t")}

    # the store keeps project coordinates, the projector the terrain
    # model's own: the two differ by the model's origin, and by that only
    offsets = []
    for detection_id, world in stored.items():
        box = pixels[detection_id]
        point = (box["frame"], (box["x1"] + box["x2"]) / 2.0,
                 (box["y1"] + box["y2"]) / 2.0)
        ground = project.ground([point], {})[0]
        offsets.append(((world["gx1"] + world["gx2"]) / 2.0 - ground[0],
                        (world["gy1"] + world["gy2"]) / 2.0 - ground[1]))

    assert len(offsets) == 2 * N_FRAMES
    offsets = np.array(offsets)
    assert np.ptp(offsets, axis=0) == pytest.approx([0.0, 0.0], abs=0.05)
    with open(flight["config"]["dem_path"].replace(".glb", ".json")) as f:
        origin = json.load(f)["origin"]
    assert offsets.mean(axis=0) == pytest.approx(origin[:2], abs=0.05)


def test_a_higher_camera_spreads_the_boxes_further(flight):  # noqa: F811
    _import(flight)
    root = flight["root"]
    project = projector_of(root, flight["config"])
    tracks, _notes = tc.load_tracks(root, "t")

    as_recorded = tc.describe_tracks(tracks, project, {})
    higher = tc.describe_tracks(tracks, project, {
        "translation": {"x": 0, "y": 0, "z": 30.0},
        "rotation": {"x": 0, "y": 0, "z": 0}})

    # the boxes move 2 px a frame: more metres from higher up
    for track in tracks:
        assert higher[track.track_id].spread_m > \
            as_recorded[track.track_id].spread_m


def test_a_frame_without_a_pose_does_not_land(flight):  # noqa: F811
    project = projector_of(flight["root"], flight["config"])

    ground = project.ground([(0, 320.0, 256.0), (N_FRAMES + 5, 1.0, 1.0)],
                            {})

    assert np.all(np.isfinite(ground[0]))
    assert np.all(np.isnan(ground[1]))
