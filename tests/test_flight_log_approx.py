# -*- coding: utf-8 -*-
"""A missing SRT or flight log, approximated from the other one
(core.flight_log_approx) - and read back by the very parsers and the pose
extractor that read the real files."""
import datetime
import json
import os

import numpy as np
import pytest

pytest.importorskip("bambi")

from bambi.airdata.air_data_frame import AirDataFrame  # noqa: E402
from bambi.airdata.air_data_parser import AirDataParser  # noqa: E402
from bambi.airdata.air_data_writer import AirDataWriter  # noqa: E402
from bambi.srt.srt_parser import SrtParser  # noqa: E402

from bambi_wildlife_detection.core import flight_log_approx as fla  # noqa: E402

START = datetime.datetime(2025, 6, 3, 4, 10, 0)            # UTC
RATE = 30.0


def write_log(path, runs=((100, 400),), rows=600, step_ms=100,
              heading=90.0, gimbal=True):
    """A flight log: the drone goes north at 5 m/s, *runs* are the rows
    video was recorded on."""
    frames = []
    for index in range(rows):
        frame = AirDataFrame()
        frame.time = index * step_ms
        frame.datetime = START + datetime.timedelta(milliseconds=frame.time)
        frame.latitude = 47.0 + index * step_ms / 1000.0 * 5.0 / 111320.0
        frame.longitude = 14.0
        frame.height_above_takeoff = 60.0
        frame.altitude = 60.0
        frame.altitude_above_seaLevel = 560.0
        frame.compass_heading = heading
        frame.gimbal_heading = heading if gimbal else None
        frame.gimbal_pitch = -90.0 if gimbal else None
        frame.isVideo = 1 if any(a <= index <= b for a, b in runs) else 0
        frame.isPhoto = 0
        frames.append(frame)
    AirDataWriter().write(str(path), frames)
    return str(path)


def write_srt(path, frames=300, start=None, rate=RATE, positions=True,
              gimbal=True, step_frames=30, speed=5.0, east=False):
    """An SRT as DJI writes it: local time per frame; the position changes
    in steps, once every *step_frames* frames."""
    start = start or (START + datetime.timedelta(hours=2, seconds=10))
    blocks = []
    for index in range(frames):
        stamp = start + datetime.timedelta(seconds=index / rate)
        moved = (index // step_frames) * step_frames / rate * speed
        fields = []
        if positions:
            lat = 47.0 + (0.0 if east else moved / 111320.0)
            lon = 14.0 + (moved / (111320.0 * 0.682) if east else 0.0)
            fields += [f"[latitude: {lat:.6f}]", f"[longitude: {lon:.6f}]",
                       "[rel_alt: 60.000 abs_alt: 560.000]"]
        if gimbal:
            fields.append("[gb_yaw: 12.5 gb_pitch: -90.0 gb_roll: 0.0]")
        blocks.append(
            f"{index + 1}\n00:00:00,000 --> 00:00:00,033\n"
            f"<font size=\"28\">FrameCnt: {index + 1}, DiffTime: 33ms\n"
            f"{stamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:23]}\n"
            f"{' '.join(fields)} </font>\n\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(blocks))
    return str(path)


def probe_of(sizes):
    return lambda path: sizes[os.path.basename(path)]


# ---------------------------------------------------------------------------
# Which recording a video is
# ---------------------------------------------------------------------------

class TestAssign:
    def test_one_video_per_recording(self):
        assert fla.assign_videos([30.0, 60.0], [30.5, 59.0]) == [
            (0, 0.0), (1, 0.0)]

    def test_a_recording_cut_into_files(self):
        placed = fla.assign_videos([300.0, 300.0, 120.0], [721.0])

        assert placed == [(0, 0.0), (0, 300.0), (0, 600.0)]

    def test_a_recording_nobody_handed_in_is_passed_over(self):
        assert fla.assign_videos([60.0], [10.0, 61.0]) == [(1, 0.0)]

    def test_a_video_that_fits_nothing_is_said(self):
        with pytest.raises(fla.ApproximationError, match="fits none"):
            fla.assign_videos([500.0], [30.0, 60.0])

    def test_the_recordings_of_a_log(self, tmp_path):
        rows = fla._log_rows(write_log(tmp_path / "log.csv",
                                       runs=((10, 40), (100, 250))))

        assert fla.video_runs(rows) == [(10, 40), (100, 250)]


# ---------------------------------------------------------------------------
# An SRT from the flight log
# ---------------------------------------------------------------------------

class TestSrtFromLog:
    def make(self, tmp_path, runs=((100, 400),), videos=None, **more):
        log = write_log(tmp_path / "log.csv", runs=runs)
        videos = videos or {"DJI_0001_T.MP4": (900, RATE)}
        found = fla.srt_from_airdata(
            [str(tmp_path / name) for name in videos], log,
            str(tmp_path / "out"), probe=probe_of(videos), **more)
        return found, [SrtParser().parse(path) for path in found["files"]]

    def test_every_frame_gets_its_time_from_the_recording(self, tmp_path):
        found, (frames,) = self.make(tmp_path)

        assert os.path.basename(found["files"][0]) == "DJI_0001_T.srt"
        assert len(frames) == 900 and found["frames"] == 900
        # the recording starts 10 s into the log; frames 1/30 s apart
        assert frames[0].timestamp == START + datetime.timedelta(seconds=10)
        assert frames[30].timestamp == START + datetime.timedelta(seconds=11)
        assert (frames[-1].timestamp - frames[0].timestamp).total_seconds() \
            == pytest.approx(899 / RATE, abs=0.002)

    def test_an_srt_gives_local_time(self, tmp_path):
        _found, (frames,) = self.make(tmp_path, utc_offset_hours=2.0)

        assert frames[0].timestamp == START + datetime.timedelta(
            hours=2, seconds=10)

    def test_it_carries_where_the_drone_was(self, tmp_path):
        _found, (frames,) = self.make(tmp_path)

        # 10 s into the log, going north at 5 m/s
        assert frames[0].latitude == pytest.approx(
            47.0 + 50.0 / 111320.0, abs=1e-6)
        assert frames[0].longitude == pytest.approx(14.0)
        assert frames[0].rel_alt == pytest.approx(60.0, abs=0.01)
        assert frames[0].gb_yaw == pytest.approx(90.0)
        assert frames[0].gb_pitch == pytest.approx(-90.0)
        assert frames[300].latitude > frames[0].latitude

    def test_a_recording_cut_into_two_files(self, tmp_path):
        videos = {"a.MP4": (450, RATE), "b.MP4": (450, RATE)}

        _found, (first, second) = self.make(tmp_path, videos=videos)

        assert second[0].timestamp == first[0].timestamp + \
            datetime.timedelta(seconds=15)

    def test_it_says_what_it_assumed(self, tmp_path):
        found, _frames = self.make(tmp_path)

        assert any("off by a second" in line for line in found["assumed"])

    def test_a_log_without_a_recording_is_refused(self, tmp_path):
        with pytest.raises(fla.ApproximationError, match="marks no video"):
            self.make(tmp_path, runs=())

    def test_videos_of_another_flight_are_refused(self, tmp_path):
        with pytest.raises(fla.ApproximationError, match="fits none"):
            self.make(tmp_path, videos={"long.MP4": (90000, RATE)})

    def test_no_video_is_refused(self, tmp_path):
        with pytest.raises(fla.ApproximationError, match="no video"):
            fla.srt_from_airdata([], write_log(tmp_path / "log.csv"),
                                 str(tmp_path / "out"))

    def test_the_pose_extractor_lines_it_up_with_the_log(self, tmp_path):
        """The extractor finds the time offset between an SRT and the log
        by where each says the drone was: for an SRT made from the log
        there is none."""
        from bambi.webgl import timed_pose_extractor as tpe
        from dateutil import tz

        found, _frames = self.make(tmp_path, utc_offset_hours=2.0)
        zone = tz.tzoffset(None, 2 * 3600)
        srt, _videos, _lookup = tpe.TimedPoseExtractor.get_srt_frames(
            found["files"], timezone=zone)
        _start, log = tpe.TimedPoseExtractor.get_air_data_frames(
            str(tmp_path / "log.csv"), srt[0].timestamp, timezone=zone)

        offset = tpe.TimedPoseExtractor._get_srt_air_data_offset(srt, log)

        assert log[0].isVideo and len(log) == 301
        assert abs(offset) < 0.05


# ---------------------------------------------------------------------------
# A flight log from the SRT
# ---------------------------------------------------------------------------

class TestLogFromSrt:
    def make(self, tmp_path, **srt):
        offset = srt.pop("utc_offset_hours", 2.0)
        path = write_srt(tmp_path / "DJI_0001_T.SRT", **srt)
        target = str(tmp_path / "out" / "airdata.csv")
        found = fla.airdata_from_srt([path], target, utc_offset_hours=offset)
        return found, AirDataParser().parse(target)

    def test_a_row_every_tenth_of_a_second_while_recording(self, tmp_path):
        found, rows = self.make(tmp_path)

        video = [row for row in rows if row.isVideo]
        assert found["files"][0].endswith("airdata.csv")
        assert len(video) == 100                    # 10 s of video
        assert np.diff([row.time for row in video]).tolist() == [100] * 99
        # one row that is not video before and after: where it starts, ends
        assert not rows[0].isVideo and not rows[-1].isVideo

    def test_the_log_is_in_utc(self, tmp_path):
        _found, rows = self.make(tmp_path)

        # the SRT says 06:10:10 local, two hours ahead of UTC
        assert rows[0].datetime.replace(tzinfo=None) == START + \
            datetime.timedelta(seconds=10)
        video = [row for row in rows if row.isVideo]
        assert video[0].time - rows[0].time == 0

    def test_positions_lose_their_steps(self, tmp_path):
        """The SRT's position jumps 5 m once a second; the log's goes
        smoothly - no step of more than a metre between rows 0.1 s
        apart."""
        _found, rows = self.make(tmp_path)

        video = [row for row in rows if row.isVideo]
        steps = np.diff([row.latitude for row in video]) * 111320.0
        assert steps.max() < 1.0
        travelled = (video[-1].latitude - video[0].latitude) * 111320.0
        assert travelled == pytest.approx(45.0, abs=6.0)

    def test_heights_come_back_in_metres(self, tmp_path):
        _found, rows = self.make(tmp_path)

        video = [row for row in rows if row.isVideo]
        assert video[5].height_above_takeoff == pytest.approx(60.0, abs=0.1)
        assert video[5].altitude_above_seaLevel == pytest.approx(560.0,
                                                                 abs=0.5)

    def test_the_gimbal_is_the_srts(self, tmp_path):
        found, rows = self.make(tmp_path)

        video = [row for row in rows if row.isVideo]
        assert video[5].gimbal_heading == pytest.approx(12.5)
        assert video[5].gimbal_pitch == pytest.approx(-90.0)
        assert not any("heading" in line for line in found["assumed"])

    def test_without_a_heading_the_camera_looks_where_the_drone_flies(
            self, tmp_path):
        found, rows = self.make(tmp_path, gimbal=False, east=True)

        video = [row for row in rows if row.isVideo]
        assert video[50].compass_heading == pytest.approx(90.0, abs=2.0)
        assert video[50].gimbal_pitch == pytest.approx(-90.0)
        assert any("the way the drone flies" in line
                   for line in found["assumed"])
        assert any("straight down" in line for line in found["assumed"])

    def test_an_srt_without_positions_is_refused(self, tmp_path):
        with pytest.raises(fla.ApproximationError,
                           match="carries no positions"):
            self.make(tmp_path, positions=False)

    def test_two_videos_are_two_recordings(self, tmp_path):
        first = write_srt(tmp_path / "a.SRT", frames=150)
        second = write_srt(
            tmp_path / "b.SRT", frames=150,
            start=START + datetime.timedelta(hours=2, seconds=40))
        target = str(tmp_path / "airdata.csv")

        fla.airdata_from_srt([second, first], target, utc_offset_hours=2.0)

        rows = fla._log_rows(target)
        runs = fla.video_runs(rows)
        assert len(runs) == 2
        first, second = (rows[run[0]]["moment"] for run in runs)
        gap = (second - first).total_seconds()
        assert gap == pytest.approx(30.0, abs=0.2)

    def test_the_pose_extractor_takes_it_for_a_flight_log(self, tmp_path):
        from bambi.webgl import timed_pose_extractor as tpe
        from dateutil import tz

        path = write_srt(tmp_path / "DJI_0001_T.SRT")
        target = str(tmp_path / "airdata.csv")
        fla.airdata_from_srt([path], target, utc_offset_hours=2.0)
        zone = tz.tzoffset(None, 2 * 3600)
        srt, _videos, _lookup = tpe.TimedPoseExtractor.get_srt_frames(
            [path], timezone=zone)

        _start, log = tpe.TimedPoseExtractor.get_air_data_frames(
            target, srt[0].timestamp, timezone=zone)
        offset = tpe.TimedPoseExtractor._get_srt_air_data_offset(srt, log)

        assert len(log) == 100 and all(row.isVideo for row in log)
        assert abs(log[0].datetime - srt[0].timestamp) < \
            datetime.timedelta(milliseconds=150)
        assert abs(offset) < 1.0


# ---------------------------------------------------------------------------
# There and back
# ---------------------------------------------------------------------------

def test_a_log_made_from_an_srt_made_from_a_log(tmp_path):
    """What each direction keeps: when the frames were taken, and where
    the drone was then."""
    log = write_log(tmp_path / "log.csv")
    videos = {"v.MP4": (900, RATE)}
    srt = fla.srt_from_airdata([str(tmp_path / "v.MP4")], log,
                               str(tmp_path / "srt"), utc_offset_hours=1.0,
                               probe=probe_of(videos))
    again = str(tmp_path / "again.csv")

    fla.airdata_from_srt(srt["files"], again, utc_offset_hours=1.0)

    real = {row["moment"]: row["frame"] for row in fla._log_rows(log)}
    made = [row for row in fla._log_rows(again) if row["video"]]
    assert len(made) == 300
    middle = made[150]
    there = real[middle["moment"]]
    assert (middle["frame"].latitude - there.latitude) * 111320.0 == \
        pytest.approx(0.0, abs=0.5)
    assert middle["frame"].gimbal_heading == pytest.approx(90.0, abs=0.1)


# ---------------------------------------------------------------------------
# The note in the flight's folder
# ---------------------------------------------------------------------------

class TestMarks:
    def test_nothing_approximated_nothing_noted(self, tmp_path):
        assert fla.read_marks(str(tmp_path)) == {}
        assert fla.warnings(str(tmp_path), srt_t=["x.srt"]) == []

    def test_what_was_made_from_what(self, tmp_path):
        folder = str(tmp_path)

        fla.mark(folder, fla.SRT_T, ["a.srt"], ["log.csv", "a.mp4"],
                 ["frames evenly spaced"])

        with open(fla.marks_path(folder)) as handle:
            note = json.load(handle)[fla.SRT_T]
        assert note["files"] == [os.path.abspath("a.srt")]
        assert note["assumed"] == ["frames evenly spaced"]
        assert note["created"].endswith("Z")

    def test_a_flight_that_uses_the_file_is_told(self, tmp_path):
        folder = str(tmp_path)
        made = os.path.join(folder, "approximated", "a.srt")
        fla.mark(folder, fla.SRT_T, [made], ["log.csv"], ["evenly spaced"])

        lines = fla.warnings(folder, srt_t=[made], airdata="log.csv")

        assert len(lines) == 1
        assert lines[0].startswith("Thermal SRT (from the flight log) is "
                                   "approximated")
        assert "Assumed: evenly spaced." in lines[0]

    def test_the_real_file_in_its_place_ends_the_note(self, tmp_path):
        folder = str(tmp_path)
        fla.mark(folder, fla.AIRDATA,
                 [os.path.join(folder, "approximated", "log.csv")], ["a.srt"])

        assert fla.warnings(folder, airdata="/real/airdata.csv") == []
        assert fla.in_use(folder, srt_w=["b.srt"]) == {}

    def test_a_note_nobody_can_read_is_no_note(self, tmp_path):
        with open(fla.marks_path(str(tmp_path)), "w") as handle:
            handle.write("not json")

        assert fla.read_marks(str(tmp_path)) == {}
