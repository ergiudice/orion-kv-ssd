"""Trace-only controls for the Qwen4 expert study."""
from scripts.qwen_moe_replay import replay


def test_replay_counts_bytes_only_after_prompt_and_handles_shrink():
    steps = [
        (0, False, [[0], [1]], [1, 1]),
        (1, True, [[0], [2]], [1, 1]),
        (2, True, [[0], [2]], [0, 0]),
    ]
    for policy in ("orion", "lru", "age32", "admit32", "global_lru", "global8", "global32"):
        result = replay([2, 3], steps, policy)
        assert result["requests"] == 4 and result["hits"] == 1
        assert result["miss_bytes"] == 3 + 2 + 3
        assert result["mean_held_bytes"] == 2.5


def test_admission_does_not_skip_miss_or_pollute_hot_slot():
    steps = [(t, t >= 3, [[expert]], [1]) for t, expert in enumerate([2, 2, 2, 1, 2])]
    assert replay([7], steps, "orion")["miss_bytes"] == 14
    assert replay([7], steps, "admit32")["miss_bytes"] == 7


def test_global_budget_can_move_to_another_layer():
    steps = [(t, True, [[t%2], [4]], [1, 2]) for t in range(6)]
    assert replay([1, 1], steps, "global_lru")["miss_bytes"] == 3
    assert replay([1, 1], steps, "orion")["miss_bytes"] == 7
