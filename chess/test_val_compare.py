import numpy as np

from val_compare import windows


def test_windows_cover_every_char_once_and_shift_targets_by_one():
    tokens = np.arange(10)
    pairs = list(windows(tokens, 4))
    assert len(pairs) == 2  # (10 - 1) // 4
    assert pairs[0][0].tolist() == [0, 1, 2, 3] and pairs[0][1].tolist() == [1, 2, 3, 4]
    assert pairs[1][0].tolist() == [4, 5, 6, 7] and pairs[1][1].tolist() == [5, 6, 7, 8]
