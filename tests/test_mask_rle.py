import numpy as np

from final_warning.teachers import decode_binary_mask_rle, encode_binary_mask_rle


def test_mask_rle_round_trip_multiple_disconnected_runs() -> None:
    mask = np.zeros((7, 9), dtype=np.bool_)
    mask[1:3, 2:5] = True
    mask[4:7, 0] = True
    mask[5, 7:9] = True
    encoded = encode_binary_mask_rle(mask)
    assert sum(encoded["counts"]) == mask.size
    assert np.array_equal(decode_binary_mask_rle(encoded), mask)


def test_mask_rle_all_background_and_all_foreground() -> None:
    for mask in (np.zeros((3, 4), dtype=np.bool_), np.ones((3, 4), dtype=np.bool_)):
        assert np.array_equal(decode_binary_mask_rle(encode_binary_mask_rle(mask)), mask)
