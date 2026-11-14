"""Unit checks for the paper statistics, without the full experiment logs."""

from pathlib import Path

import numpy as np
import pytest

from endogenous_neat.paper_stats import (
    cliffs_delta,
    hodges_lehmann,
    holm,
    is_success,
    load_best_fitness,
    score_of,
    wilson_interval,
)


def test_wilson_zero_and_all_successes():
    lo, hi = wilson_interval(0, 50)
    assert lo == 0.0
    assert hi == pytest.approx(0.071, abs=0.001)
    lo, hi = wilson_interval(50, 50)
    assert lo == pytest.approx(0.929, abs=0.001)
    assert hi == 1.0


def test_holm_orders_and_caps_at_one():
    adjusted = holm([0.04, 0.001, 0.5])
    assert adjusted[1] == pytest.approx(0.003)
    assert adjusted[0] == pytest.approx(0.08)
    assert adjusted[2] == pytest.approx(0.5)
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_effect_sizes_use_pairwise_differences():
    left = np.array([1.0, 2.0, 3.0])
    right = np.array([0.0, 2.0, 2.0])
    assert hodges_lehmann(left, right) == pytest.approx(1.0)
    assert cliffs_delta(left, right) == pytest.approx(5 / 9 - 2 / 9)


def test_guess_word_uses_the_last_row_and_any_exact_score(tmp_path: Path):
    path = tmp_path / "fitness.csv"
    path.write_text("generation,best_fitness,mean_fitness\n0,-3, -4\n1,0, -1\n2,-1,-2\n")
    curve = load_best_fitness(path)
    assert score_of(curve, "endpoint") == pytest.approx(-1.0)
    assert score_of(curve, "peak") == pytest.approx(0.0)
    assert is_success(curve, "endpoint", 0.0)
    assert not is_success(np.array([-2.0, -1.0]), "endpoint", 0.0)


def test_sum_of_squares_success_is_the_historical_peak():
    curve = np.array([23.0, 24.6, 24.2])
    assert score_of(curve, "peak") == pytest.approx(24.6)
    assert is_success(curve, "peak", 24.5)
    assert not is_success(np.array([23.0, 24.4]), "peak", 24.5)
