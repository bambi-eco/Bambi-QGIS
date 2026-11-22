# -*- coding: utf-8 -*-
"""Correction factors from animals that did not move
(core.track_correction): the boxes of an animal that stood still land on
one point of the ground when the cameras are right.

The geometry is made up: a camera looking down over flat ground, flown in
two legs, with a known error in its height and heading. Boxes are drawn
where the *true* camera sees each animal; the solver, starting from the
recorded (wrong) poses, has to find the error.
"""
import math

import numpy as np
import pytest

from bambi_wildlife_detection.core import (
    flight_corrections as fc, track_correction as tc)

WIDTH, HEIGHT = 640, 512
FOCAL = 600.0                      # pixels
#: The flight as recorded: 60 m up, out along +x and back along -x, 40 m
#: to the side - so that a wrong tilt shows too.
ALTITUDE = 60.0


def recorded_poses(frames=40):
    poses = []
    half = frames // 2
    for frame in range(frames):
        if frame < half:
            poses.append((4.0 * frame, 0.0, 0.0))               # heading east
        else:
            poses.append((4.0 * (frames - 1 - frame), 40.0, math.pi))
    return poses


class FlatProjector:
    """A camera looking straight down over the plane z = 0, sending pixels
    to the ground under a correction - the plain geometry of it."""

    def __init__(self, poses, ground_z=0.0):
        self.poses = poses
        self.ground_z = ground_z

    def _camera(self, frame, correction):
        x, y, heading = self.poses[frame]
        translation, rotation = fc.get_entry(
            fc.normalized(correction),
            fc.entry_for_frame(fc.normalized(correction), frame))
        position = np.array([x + translation["x"], y + translation["y"],
                             ALTITUDE + translation["z"]])
        yaw = heading + rotation["z"]
        pitch, roll = rotation["x"], rotation["y"]
        cy, sy = math.cos(yaw), math.sin(yaw)
        about_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        cp, sp = math.cos(pitch), math.sin(pitch)
        about_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        cr, sr = math.cos(roll), math.sin(roll)
        about_y = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
        return position, about_z @ about_x @ about_y

    def ground(self, points, correction):
        out = np.full((len(points), 3), np.nan)
        for row, (frame, px, py) in enumerate(points):
            if not 0 <= frame < len(self.poses):
                continue
            position, rotation = self._camera(frame, correction)
            ray = rotation @ np.array([(px - WIDTH / 2) / FOCAL,
                                       -(py - HEIGHT / 2) / FOCAL, -1.0])
            if ray[2] >= -1e-9:
                continue
            reach = (self.ground_z - position[2]) / ray[2]
            out[row] = position + reach * ray
        return out

    def pixel(self, frame, point, correction):
        """Where the camera under *correction* sees a ground point."""
        position, rotation = self._camera(frame, correction)
        local = rotation.T @ (np.asarray(point, float) - position)
        if local[2] >= 0:
            return None
        u = -local[0] / local[2] * FOCAL + WIDTH / 2
        v = local[1] / local[2] * FOCAL + HEIGHT / 2
        if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
            return None
        return u, v


def correction(tz=0.0, rz=0.0, rx=0.0, ry=0.0, tx=0.0, ty=0.0):
    return {"translation": {"x": tx, "y": ty, "z": tz},
            "rotation": {"x": rx, "y": ry, "z": rz}}


def seen(projector, truth, animals, walk=None, noise=0.0, seed=0):
    """Tracks of *animals* (ground points) as the true camera sees them.
    *walk* gives an animal a velocity ``{index: (vx, vy)}`` per frame."""
    rng = np.random.default_rng(seed)
    tracks = []
    for index, place in enumerate(animals):
        points = []
        for frame in range(len(projector.poses)):
            where = np.array([place[0], place[1], 0.0])
            if walk and index in walk:
                where[:2] += np.array(walk[index]) * frame
            pixel = projector.pixel(frame, where, truth)
            if pixel is None:
                continue
            points.append((frame, pixel[0] + rng.normal(0, noise),
                           pixel[1] + rng.normal(0, noise)))
        if len(points) >= tc.MIN_BOXES:
            tracks.append(tc.Track(index + 1, points, "roe deer", "import"))
    return tracks


ANIMALS = [(30.0, 5.0), (60.0, -8.0), (90.0, 12.0), (110.0, 30.0),
           (50.0, 35.0), (75.0, 48.0)]


@pytest.fixture
def flight():
    return FlatProjector(recorded_poses())


# ---------------------------------------------------------------------------
# How far apart the boxes land
# ---------------------------------------------------------------------------

class TestSpread:
    def test_with_the_right_cameras_an_animal_is_one_point(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS)

        fits = tc.describe_tracks(tracks, flight, truth)

        assert all(fit.spread_m < 1e-6 for fit in fits.values())
        assert all(fit.drift_m < 1e-6 for fit in fits.values())

    def test_with_the_wrong_cameras_its_boxes_land_apart(self, flight):
        tracks = seen(flight, correction(tz=8.0, rz=math.radians(3.0)),
                      ANIMALS)

        fits = tc.describe_tracks(tracks, flight, correction())

        assert all(fit.spread_m > 0.3 for fit in fits.values())

    def test_boxes_that_miss_the_ground_are_counted(self, flight):
        track = tc.Track(1, [(0, 10.0, 10.0), (1, 20.0, 20.0),
                             (999, 5.0, 5.0)])

        values, missed = tc.residuals([track.points], flight, correction())

        assert missed == 1
        assert len(values) == 4

    def test_a_track_is_thinned_evenly(self):
        track = tc.Track(1, [(frame, 0.0, 0.0) for frame in range(100)])

        sample = track.sample(most=5)

        assert [frame for frame, _x, _y in sample] == [0, 25, 50, 74, 99]
        assert [f for f, _x, _y in track.sample(5, frames=(10, 14))] == [
            10, 11, 12, 13, 14]


# ---------------------------------------------------------------------------
# Finding the correction
# ---------------------------------------------------------------------------

class TestSolve:
    def test_height_and_heading_are_found(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS)

        found = tc.solve(tracks, flight, correction())

        assert found.vector[2] == pytest.approx(8.0, abs=0.02)
        assert math.degrees(found.vector[5]) == pytest.approx(3.0, abs=0.02)
        assert found.rms_before > 0.5
        assert found.rms_after < 0.01
        assert found.undetermined == [] and found.at_limit == []
        assert found.tracks == len(tracks)

    def test_it_starts_from_the_correction_that_is_there(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS)

        found = tc.solve(tracks, flight,
                         correction(tz=6.5, rz=math.radians(2.0)))

        assert found.vector[2] == pytest.approx(8.0, abs=0.02)
        assert math.degrees(found.vector[5]) == pytest.approx(3.0, abs=0.02)

    def test_boxes_drawn_a_little_off_do_not_throw_it(self, flight):
        truth = correction(tz=-5.0, rz=math.radians(-2.0))
        tracks = seen(flight, truth, ANIMALS, noise=1.5)

        found = tc.solve(tracks, flight, correction())

        assert found.vector[2] == pytest.approx(-5.0, abs=1.0)
        assert math.degrees(found.vector[5]) == pytest.approx(-2.0, abs=0.4)
        assert found.rms_after < found.rms_before / 3

    def test_only_the_ticked_factors_change(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS)

        found = tc.solve(tracks, flight, correction(),
                         active=(False, False, True, False, False, False))

        assert found.vector[5] == 0.0
        assert found.vector[2] != 0.0
        assert found.rms_after < found.rms_before

    def test_the_tilts_are_found_where_the_flight_turns(self, flight):
        truth = correction(tz=4.0, rz=math.radians(1.5),
                           rx=math.radians(2.0), ry=math.radians(-1.0))
        tracks = seen(flight, truth, ANIMALS)

        found = tc.solve(tracks, flight, correction(),
                         active=(False, False, True, True, True, True))

        assert found.rms_after < 0.02
        assert math.degrees(found.vector[3]) == pytest.approx(2.0, abs=0.1)
        assert math.degrees(found.vector[4]) == pytest.approx(-1.0, abs=0.1)

    def test_a_shift_of_the_whole_flight_cannot_be_told(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS)

        found = tc.solve(tracks, flight, correction(),
                         active=(True, True, True, False, False, True))

        # every box moves with the flight: nothing brings them together
        assert set(found.undetermined) == {"tx", "ty"}
        assert found.vector[0] == 0.0 and found.vector[1] == 0.0
        assert found.vector[2] == pytest.approx(8.0, abs=0.05)

    def test_a_range_of_frames_gets_its_own(self, flight):
        truth = fc.normalized(correction(tz=2.0))
        truth, entry = fc.add_range(truth, 20, 39,
                                    {"x": 0, "y": 0, "z": 9.0},
                                    {"x": 0, "y": 0, "z": math.radians(4.0)})
        tracks = seen(flight, truth, ANIMALS)
        start, entry = fc.add_range(fc.normalized(correction(tz=2.0)),
                                    20, 39)

        found = tc.solve(tracks, flight, start, entry=entry, frames=(20, 39))

        assert found.vector[2] == pytest.approx(9.0, abs=0.05)
        assert math.degrees(found.vector[5]) == pytest.approx(4.0, abs=0.05)
        # the default is not what was asked for, and is left alone
        solved = tc.with_vector(start, entry, found.vector)
        assert solved["translation"]["z"] == 2.0

    def test_nothing_ticked_is_refused(self, flight):
        tracks = seen(flight, correction(tz=8.0), ANIMALS)

        with pytest.raises(tc.TrackCorrectionError, match="at least one"):
            tc.solve(tracks, flight, correction(), active=(False,) * 6)

    def test_no_track_is_refused(self, flight):
        with pytest.raises(tc.TrackCorrectionError, match="No ticked track"):
            tc.solve([], flight, correction())

    def test_boxes_that_all_miss_the_terrain_are_refused(self):
        nowhere = FlatProjector([])
        track = tc.Track(1, [(0, 1.0, 1.0), (1, 2.0, 2.0), (2, 3.0, 3.0)])

        with pytest.raises(tc.TrackCorrectionError, match="lands on the"):
            tc.solve([track], nowhere, correction())

    def test_it_can_be_stopped(self, flight):
        tracks = seen(flight, correction(tz=8.0), ANIMALS)

        found = tc.solve(tracks, flight, correction(),
                         should_stop=lambda: True)

        assert found.iterations == 1
        assert found.vector[2] == 0.0

    def test_it_says_how_far_it_is(self, flight):
        tracks = seen(flight, correction(tz=8.0, rz=0.05), ANIMALS)
        seen_rms = []

        tc.solve(tracks, flight, correction(),
                 progress=lambda step, value: seen_rms.append(value))

        assert len(seen_rms) >= 2
        assert seen_rms[-1] < seen_rms[0]


# ---------------------------------------------------------------------------
# Animals that walked
# ---------------------------------------------------------------------------

class TestMovers:
    def test_an_animal_that_walked_stays_spread_out(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS, walk={2: (0.6, 0.3)})

        fits = tc.describe_tracks(tracks, flight, truth)

        walker = tracks[2].track_id
        assert fits[walker].spread_m > 1.0
        assert fits[walker].drift_m > 2.0
        assert tc.suspected_movers(fits) == [walker]

    def test_it_spoils_the_fit_until_it_is_left_out(self, flight):
        truth = correction(tz=8.0, rz=math.radians(3.0))
        tracks = seen(flight, truth, ANIMALS, walk={2: (0.6, 0.3)})

        with_it = tc.solve(tracks, flight, correction())
        without = tc.solve(
            [t for t in tracks if t.track_id != tracks[2].track_id],
            flight, correction())

        assert abs(without.vector[2] - 8.0) < 0.05
        assert abs(with_it.vector[2] - 8.0) > abs(without.vector[2] - 8.0)
        assert without.rms_after < with_it.rms_after

    def test_too_few_animals_point_at_nobody(self, flight):
        truth = correction()
        tracks = seen(flight, truth, ANIMALS[:2], walk={1: (0.6, 0.3)})

        assert tc.suspected_movers(
            tc.describe_tracks(tracks, flight, truth)) == []

    def test_animals_that_all_stood_still_are_not_suspected(self, flight):
        truth = correction(tz=8.0)
        tracks = seen(flight, truth, ANIMALS, noise=1.0)

        assert tc.suspected_movers(
            tc.describe_tracks(tracks, flight, truth)) == []


# ---------------------------------------------------------------------------
# What the sharpness search looks at
# ---------------------------------------------------------------------------

class TestWindows:
    def test_a_patch_of_ground_around_each_animal(self, flight):
        truth = correction(tz=8.0)
        tracks = seen(flight, truth, ANIMALS)

        found = tc.sharpness_windows(tracks, flight, truth, per_window=5,
                                     margin_m=4.0, animal_m=1.5)

        assert len(found) == len(tracks)
        assert all(len(frames) <= 5 for frames in found.windows)
        by_boxes = sorted(tracks, key=lambda track: -len(track.points))
        assert found.track_ids == [track.track_id for track in by_boxes]
        lower, upper = found.extents[0]
        place = ANIMALS[by_boxes[0].track_id - 1]
        assert (lower + upper) / 2 == pytest.approx(place, abs=0.01)
        # the animal (1.5 m from its middle) and 4 m of ground around it
        assert upper - lower == pytest.approx([11.0, 11.0], abs=0.01)
        assert found.regions[0] == pytest.approx(1.5 / 5.5, abs=0.001)

    def test_a_large_box_is_a_large_animal(self, flight):
        truth = correction(tz=8.0)
        tracks = seen(flight, truth, ANIMALS[:1])
        tracks[0].box_px = 40.0          # at 68 m and f = 600 px: 4.5 m

        found = tc.sharpness_windows(tracks, flight, truth)

        lower, upper = found.extents[0]
        metres = 40.0 * 68.0 / 600.0
        assert (upper - lower)[0] == pytest.approx(2 * (metres + 4.0),
                                                   abs=0.05)
        assert found.regions[0] == pytest.approx(metres / (metres + 4.0),
                                                 abs=0.005)

    def test_the_patch_takes_in_boxes_that_land_apart(self, flight):
        tracks = seen(flight, correction(tz=8.0, rz=0.05), ANIMALS)

        found = tc.sharpness_windows(tracks, flight, correction())

        assert all((upper - lower)[0] > 11.5
                   for lower, upper in found.extents)
        # ... and where they land is all "the animal"
        assert all(region > 1.5 / 5.5 for region in found.regions)

    def test_only_so_many_animals_are_rendered(self, flight):
        tracks = seen(flight, correction(), ANIMALS)

        found = tc.sharpness_windows(tracks, flight, correction(),
                                     most_windows=2)

        assert len(found) == 2


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------

def test_a_correction_in_words():
    assert tc.describe_vector(
        [0, 0, 4.25, 0, 0, math.radians(1.9)]) == "z +4.25 m, yaw +1.90°"
    assert tc.describe_vector([0] * 6) == "no correction"
    assert tc.describe_vector(
        [1, -2, 0, math.radians(0.5), 0, 0]) == \
        "x +1.00 m, y -2.00 m, pitch +0.50°"


def test_tracks_from_the_stores_rows():
    rows = [
        {"track_id": 4, "frame": 2, "x1": 10, "y1": 10, "x2": 20, "y2": 30},
        {"track_id": 4, "frame": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
        {"track_id": 4, "frame": 1, "x1": 0, "y1": 0, "x2": 2, "y2": 2,
         "interpolated": 1},
        {"track_id": 4, "frame": 3, "x1": 0, "y1": 0, "x2": 2, "y2": 2},
        {"track_id": 9, "frame": 5, "x1": 0, "y1": 0, "x2": 4, "y2": 4},
    ]

    tracks = tc.tracks_from_rows(rows, {4: "trex", 9: "manual"},
                                 {4: "roe deer"}, skip_frames={3})

    assert [track.track_id for track in tracks] == [4, 9]
    # in frame order; nobody saw it on the interpolated or frozen frame
    assert tracks[0].points == [(0, 5.0, 5.0), (2, 15.0, 20.0)]
    assert (tracks[0].species, tracks[0].kind) == ("roe deer", "trex")
    assert tracks[0].frames == (0, 2)
    # half the diagonal of its boxes: 10 x 10 and 10 x 20, the median
    assert tracks[0].box_px == pytest.approx(
        (math.hypot(10, 10) + math.hypot(10, 20)) / 4.0)
