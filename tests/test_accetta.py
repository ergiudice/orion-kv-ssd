from types import SimpleNamespace
import pytest
from ssd_kv.speculative import ExactLookup


def test_only_aligned_predictions_change_confidence():
    x = ExactLookup(SimpleNamespace(), [])
    assert x._agreement(1, [2, 3, 4, 5], [.5]*4) == [.5]*4
    x.fed = [1, 2]
    q = x._agreement(3, [4, 8, 6], [.5]*3)
    assert q == pytest.approx([.5 ** (2/3), .25, .5])
    assert x.previous == (2, [4, 8, 6])


@pytest.mark.parametrize("fed,anchor", [([1, 9], 3), ([1], 9), ([1, 2, 3, 4], 5)])
def test_wrong_or_expired_prefix_never_boosts_a_guess(fed, anchor):
    x = ExactLookup(SimpleNamespace(), [])
    x._agreement(1, [2, 3, 4], [.5]*3)
    x.fed = fed
    assert x._agreement(anchor, [4], [.5])[0] < .5
