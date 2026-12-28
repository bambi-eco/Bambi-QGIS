# -*- coding: utf-8 -*-
"""The survey tools say which flights were placed with an approximated
SRT or flight log (core.flight_log_approx): what they find for those is
an overview."""
import os

import pytest

from bambi_wildlife_detection.bambi_processing import BambiProcessor
from bambi_wildlife_detection.core import flight_log_approx as fla, flights
from bambi_wildlife_detection.core.survey import Survey, SurveyFlight

from .survey_flights import EPSG, make_flight


def flight(tmp_path, name, approximated=(), in_use=True):
    """A processed flight whose stored inputs are - or are no longer -
    approximated files."""
    folder = make_flight(str(tmp_path / name), [
        {"id": 1, "species": "roe deer", "at": (10, 10), "frames": (0, 2)}],
        seen=[(0, 0, 100, 100)])
    stored = {"Input/ThermalSrtPaths": "/data/real_T.SRT",
              "Input/AirdataPath": "/data/airdata.csv"}
    for what in approximated:
        made = os.path.join(folder, "approximated", f"{what}.file")
        fla.mark(folder, what, [made], ["/data/source"], ["assumed"])
        key = {fla.SRT_T: "Input/ThermalSrtPaths",
               fla.SRT_W: "Input/RgbSrtPaths",
               fla.AIRDATA: "Input/AirdataPath"}[what]
        if in_use:
            stored[key] = made
    flights.save_config(folder, stored)
    return folder


def survey_of(tmp_path, *folders):
    return Survey(folder=str(tmp_path / "survey"), flights=[
        SurveyFlight(os.path.basename(folder), folder, EPSG)
        for folder in folders])


class TestNotes:
    def test_a_flight_with_its_real_files_has_none(self, tmp_path):
        folder = flight(tmp_path, "Real")

        assert fla.flight_notes(folder) == []

    def test_what_a_flight_uses_that_was_approximated(self, tmp_path):
        folder = flight(tmp_path, "Rough", [fla.SRT_T, fla.AIRDATA])

        assert fla.flight_notes(folder) == [
            "Flight log (from the SRT)", "Thermal SRT (from the flight log)"]

    def test_replaced_by_the_real_file_it_is_over(self, tmp_path):
        folder = flight(tmp_path, "Mended", [fla.SRT_T], in_use=False)

        assert fla.flight_notes(folder) == []

    def test_a_folder_that_is_no_flight_has_none(self, tmp_path):
        assert fla.flight_notes(str(tmp_path)) == []

    def test_a_line_per_flight_of_the_survey(self, tmp_path):
        survey = survey_of(tmp_path, flight(tmp_path, "Real"),
                           flight(tmp_path, "Rough", [fla.SRT_T]),
                           flight(tmp_path, "Rougher", [fla.SRT_W]))

        assert fla.survey_notes(survey.flights) == {
            "Rough": ["Thermal SRT (from the flight log)"],
            "Rougher": ["RGB SRT (from the flight log)"]}
        lines = fla.survey_warnings(survey.flights)
        assert lines[0] == (
            "Rough: its frames were placed with an approximated thermal SRT "
            "(from the flight log) - positions are of limited accuracy, "
            "good for an overview")
        assert "approximated RGB SRT" in lines[1]


class TestTools:
    def test_a_tool_says_it_in_its_log(self, tmp_path):
        survey = survey_of(tmp_path, flight(tmp_path, "Real"),
                           flight(tmp_path, "Rough", [fla.AIRDATA]))
        log = []

        BambiProcessor().run_census_summary(
            {"survey": survey.to_dict()}, log_fn=log.append)

        warned = [line for line in log if line.startswith("WARNING: ")]
        assert len(warned) == 1
        assert warned[0].startswith(
            "WARNING: Rough: its frames were placed with an approximated "
            "flight log (from the SRT)")

    def test_nothing_is_said_of_flights_with_their_real_files(self, tmp_path):
        survey = survey_of(tmp_path, flight(tmp_path, "Real"))
        log = []

        BambiProcessor().run_census_summary(
            {"survey": survey.to_dict()}, log_fn=log.append)

        assert not [line for line in log if "approximated" in line]

    @pytest.mark.parametrize("module", [
        "bambi_survey_analytics", "bambi_survey_grid", "bambi_survey_trend",
        "bambi_survey_reaction", "bambi_survey_position",
        "bambi_survey_report", "bambi_survey_export", "bambi_environment"])
    def test_every_survey_tool_starts_where_it_is_said(self, module):
        """A tool that builds its survey without the log says nothing."""
        import re

        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "bambi_wildlife_detection",
            f"{module}.py")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()

        calls = re.findall(r"self\._survey\(([^)]*)\)", source)
        assert calls and all(call == "config, log_fn" for call in calls)

    def test_the_report_names_it_among_the_flights_settings(self, tmp_path):
        folder = flight(tmp_path, "Rough", [fla.SRT_T])
        survey = survey_of(tmp_path, folder)

        settings = BambiProcessor._report_settings(survey.flights[0], survey)

        assert settings["Approximated inputs"].startswith(
            "Thermal SRT (from the flight log) - positions of limited")
        real = survey_of(tmp_path, flight(tmp_path, "Real"))
        assert "Approximated inputs" not in BambiProcessor._report_settings(
            real.flights[0], real)
