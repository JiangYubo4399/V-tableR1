import numpy as np

from recipe.v_table_r1.reward import (
    answer_is_correct,
    interval_gated_reward,
    parse_anchored_response,
)
from verl.trainer.ppo.pgpo import length_aware_active_set


def test_interval_gated_reward_buckets():
    assert interval_gated_reward(1, 0, 0.9) == 1.0
    assert interval_gated_reward(1, 1, 0.4) == 1.2
    assert interval_gated_reward(1, 1, 0.6) == 2.0
    assert interval_gated_reward(1, 1, 0.9) == 2.5


def test_parse_and_answer_checks():
    response = (
        '<think>The value 75 is at <cell: Row 2, Col 3>.</think>'
        '<answer>{"answer": ["75"]}</answer>'
    )
    format_ok, answer, _ = parse_anchored_response(response)
    assert format_ok
    assert answer_is_correct("tqa", answer, [75])
    assert answer_is_correct("tfv", "entailed", "Entailed")


def test_length_aware_active_set_matches_paper_bands():
    lengths = np.arange(1, 17)
    groups = np.array(["query-1"] * 16, dtype=object)
    active = length_aware_active_set(lengths, groups)
    expected = np.zeros(16, dtype=bool)
    expected[[0, 1, 2, 3, 9, 10, 11, 12]] = True
    np.testing.assert_array_equal(active, expected)
