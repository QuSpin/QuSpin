import numpy as np
import pytest

from quspin.tools.misc import KL_div


@pytest.mark.parametrize(
    "p, q, expected",
    [
        ([1, 0], [1, 0], 0.0),
        ([1, 0], [0.5, 0.5], np.log(2)),
        ([0.5, 0.5], [1, 0], np.inf),
        ([0.5, 0.5], [0.5, 0.5], 0.0),
    ],
)
def test_kl_support(p, q, expected):
    assert KL_div(p, q) == pytest.approx(expected)
