# -*- coding: utf-8 -*-
"""Distance sampling and the population estimate ask before they run on
flights placed with an approximated SRT or flight log.

Run via the QGIS image only::

    docker compose run --rm qgis-tests
"""
import pytest

from qgis.PyQt.QtWidgets import QMessageBox

from bambi_wildlife_detection.core import flight_log_approx as fla


class _Flight:
    name, target_folder = "Rough", "/nowhere"


class _Survey:
    flights = [_Flight()]


@pytest.fixture
def asked(monkeypatch):
    questions = []

    def question(_parent, _title, text, *args, **kwargs):
        questions.append(text)
        return question.answer

    question.answer = QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", question)
    return questions, question


def test_flights_with_their_real_files_are_not_asked_about(
        dock, asked, monkeypatch):
    monkeypatch.setattr(fla, "survey_warnings", lambda flights: [])

    assert dock._accept_approximated(_Survey(), "Distance sampling") is True
    assert asked[0] == []


def test_it_names_the_flights_and_takes_no_for_an_answer(
        dock, asked, monkeypatch):
    questions, _question = asked
    monkeypatch.setattr(fla, "survey_warnings", lambda flights: [
        "Rough: its frames were placed with an approximated flight log"])

    assert dock._accept_approximated(_Survey(), "Distance sampling") is False
    assert "Distance sampling works with distances to the metre" in \
        questions[0]
    assert "- Rough: its frames were placed" in questions[0]


def test_yes_runs_it_all_the_same(dock, asked, monkeypatch):
    _questions, question = asked
    question.answer = QMessageBox.StandardButton.Yes
    monkeypatch.setattr(fla, "survey_warnings", lambda flights: ["Rough: x"])

    assert dock._accept_approximated(
        _Survey(), "The population estimate") is True


@pytest.mark.parametrize("tool", ["run_distance_sampling",
                                  "run_population_estimation"])
def test_both_tools_ask_before_anything_else(dock, asked, monkeypatch, tool):
    questions, _question = asked
    started = []
    monkeypatch.setattr(dock, "_checked_survey", lambda *a, **k: _Survey())
    monkeypatch.setattr(dock, "start_worker", started.append)
    monkeypatch.setattr(fla, "survey_warnings", lambda flights: ["Rough: x"])

    getattr(dock, tool)()

    assert len(questions) == 1
    assert started == []
