# -*- coding: utf-8 -*-
"""How sharp an ALFS integral is where the animals are
(core.sharpness_metrics): the measures, and several animals as one
number."""
import numpy as np
import pytest

from bambi_wildlife_detection.core import sharpness_metrics as sm


def animal(size=64, blur=0, shift=0, contrast=200.0, alpha=255):
    """An integral of a warm animal on cold ground: a bright disc in the
    middle. *blur* smears it (a box filter that wide), as cameras that
    are off do; *shift* moves it."""
    y, x = np.mgrid[:size, :size]
    disc = ((x - size / 2 - shift) ** 2 + (y - size / 2) ** 2) < (size / 6) ** 2
    grey = 20.0 + contrast * disc
    for _ in range(blur):
        padded = np.pad(grey, 1, mode="edge")
        around = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        grey = (around + padded[1:-1, 1:-1]) / 5.0
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., :3] = np.clip(grey, 0, 255)[..., None]
    rgba[..., 3] = alpha
    return rgba


# ---------------------------------------------------------------------------
# The measures
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", list(sm.METRICS))
def test_a_sharp_animal_scores_higher_than_a_smeared_one(key):
    measure = sm.METRICS[key][1]

    scores = [measure(animal(blur=blur)) for blur in (0, 2, 6, 12)]

    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 2 * scores[-1]


@pytest.mark.parametrize("key", list(sm.METRICS))
def test_flat_ground_has_no_sharpness(key):
    flat = animal(contrast=0.0)

    assert sm.METRICS[key][1](flat) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("key", list(sm.METRICS))
def test_too_little_covered_says_nothing(key):
    measure = sm.METRICS[key][1]

    assert np.isnan(measure(animal(alpha=0)))
    assert np.isnan(measure(np.zeros((2, 2, 4), np.uint8)))


def test_the_edge_of_what_the_frames_saw_is_not_detail():
    """Half the patch uncovered: the border between seen and unseen is as
    hard an edge as there is, and counts for nothing."""
    flat = animal(contrast=0.0)
    flat[:, 32:, 3] = 0
    flat[:, 32:, :3] = 0

    assert sm.laplacian_variance(flat) == pytest.approx(0.0, abs=1e-9)
    assert sm.acutance(flat) == pytest.approx(0.0, abs=1e-9)
    assert sm.brenner(flat) == pytest.approx(0.0, abs=1e-9)


def test_the_combined_measure_is_autocors_weighting():
    picture = animal(blur=1)

    fine, steep = sm.laplacian_variance(picture), sm.acutance(picture)
    assert sm.combined(picture) == pytest.approx(
        (1.5 * fine + 1.0 * steep) / 2.5)
    assert list(sm.METRICS)[0] == "combined"


def test_brenner_has_no_preferred_direction():
    picture = animal(blur=1)

    assert sm.brenner(picture) == pytest.approx(
        sm.brenner(np.transpose(picture, (1, 0, 2))))


def test_a_grey_picture_without_coverage_is_all_covered():
    grey = animal()[..., 0].astype(float)

    assert sm.laplacian_variance(grey) > 0.0


# ---------------------------------------------------------------------------
# Where the animal is
# ---------------------------------------------------------------------------

def test_the_middle_of_the_patch():
    picture = np.arange(100 * 80 * 4).reshape(100, 80, 4)

    middle = sm.crop_centre(picture, 0.5)

    assert middle.shape == (50, 40, 4)
    assert middle[0, 0, 0] == picture[25, 20, 0]
    assert sm.crop_centre(picture, 1.0) is picture
    assert sm.crop_centre(picture, 0.0).shape[0] >= 3


def test_the_animal_counts_not_the_ground_beside_it():
    """Something sharp at the edge of the patch - a stone, a tree - does
    not make a smeared animal look sharp."""
    smeared = animal(size=96, blur=10)
    with_stone = smeared.copy()
    with_stone[4:10, 4:10, :3] = 255

    whole = sm.Scorer(regions=None)
    middle = sm.Scorer(regions=[0.4])

    assert whole.window_score(0, with_stone) > 2 * whole.window_score(
        0, smeared)
    assert middle.window_score(0, with_stone) == pytest.approx(
        middle.window_score(0, smeared))


# ---------------------------------------------------------------------------
# Several animals, one number
# ---------------------------------------------------------------------------

class TestAggregation:
    def test_the_huber_mean_is_the_mean_of_values_that_agree(self):
        assert sm.huber_mean([1.0, 1.1, 0.9, 1.05, 0.95]) == pytest.approx(
            1.0, abs=0.01)

    def test_one_far_off_does_not_pull_it_along(self):
        agreeing = [1.2, 1.25, 1.3, 1.22, 1.28]

        with_outlier = sm.huber_mean(agreeing + [9.0])

        assert with_outlier < 1.5
        assert np.mean(agreeing + [9.0]) > 2.5

    def test_values_that_are_all_alike(self):
        assert sm.huber_mean([2.0, 2.0, 2.0]) == 2.0
        assert sm.huber_mean([2.0, 2.0, 2.0, 5.0]) == 2.0

    def test_the_trimmed_mean_drops_both_ends(self):
        values = [0.0] + [1.0] * 8 + [100.0]

        assert sm.trimmed_mean(values, cut=0.15) == 1.0
        assert sm.trimmed_mean([1.0, 3.0], cut=0.15) == 2.0

    @pytest.mark.parametrize("key", list(sm.AGGREGATIONS))
    def test_what_could_not_be_measured_is_left_out(self, key):
        aggregate = sm.AGGREGATIONS[key][1]

        assert aggregate([1.0, float("nan"), 1.0]) == pytest.approx(1.0)
        assert np.isnan(aggregate([float("nan")]))
        assert np.isnan(aggregate([]))

    def test_each_animal_against_its_own_start(self):
        gains = sm.relative([20.0, 3.0, 5.0, 1.0], [10.0, 2.0, 0.0,
                                                    float("nan")])

        assert gains[:2].tolist() == [2.0, 1.5]
        assert np.isnan(gains[2]) and np.isnan(gains[3])


class TestScorer:
    def test_the_start_is_one(self):
        scorer = sm.Scorer()

        assert scorer([120.0, 4.0, 33.0]) == 1.0

    def test_a_high_contrast_animal_does_not_decide_alone(self):
        """A stag with a hundred times the contrast of two hares: the
        hares getting twice as sharp counts for more than the stag losing
        a tenth - by raw scores it would be the other way round."""
        scorer = sm.Scorer(aggregation="mean")
        scorer([1000.0, 10.0, 10.0])

        better = scorer([900.0, 20.0, 20.0])

        assert better > 1.0
        assert sum([900.0, 20.0, 20.0]) < sum([1000.0, 10.0, 10.0])

    def test_an_animal_that_stays_blurred_does_not_hold_the_others_back(
            self):
        scorer = sm.Scorer(aggregation="huber")
        scorer([10.0] * 6)

        value = scorer([20.0, 21.0, 19.0, 20.5, 19.5, 2.0])

        assert value == pytest.approx(2.0, abs=0.15)

    def test_nothing_to_measure_is_nought(self):
        scorer = sm.Scorer()

        assert scorer([float("nan"), float("nan")]) == 0.0

    def test_unknown_names_are_refused(self):
        with pytest.raises(ValueError, match="measure"):
            sm.Scorer(metric="sparkle")
        with pytest.raises(ValueError, match="aggregation"):
            sm.Scorer(aggregation="vibes")

    def test_a_sharper_set_of_animals_scores_higher(self):
        scorer = sm.Scorer(regions=[0.8, 0.8])
        start = [scorer.window_score(i, animal(blur=8)) for i in range(2)]
        scorer(start)

        sharper = scorer([scorer.window_score(i, animal(blur=2))
                          for i in range(2)])
        worse = scorer([scorer.window_score(i, animal(blur=14))
                        for i in range(2)])

        assert sharper > 1.0 > worse
