import pytest

from index import chunk_units


def units(n, page=1):
    return [(list(range(n)), page)]


def test_overlap_zero_gives_disjoint_windows():
    out = chunk_units(units(10), size=4, overlap=0)
    assert [w for w, _, _ in out] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_overlap_repeats_tail_of_previous_window():
    out = chunk_units(units(10), size=4, overlap=2)
    windows = [w for w, _, _ in out]
    assert windows[0] == [0, 1, 2, 3] and windows[1] == [2, 3, 4, 5]
    assert windows[-1][-1] == 9                       # nothing is lost at the end


def test_exact_multiple_has_no_empty_tail():
    assert len(chunk_units(units(8), size=4, overlap=0)) == 2


def test_pages_tracked_across_units():
    out = chunk_units([([1, 2, 3], 4), ([4, 5, 6], 5)], size=4, overlap=0)
    assert out[0][1:] == (4, 5) and out[1][1:] == (5, 5)


def test_short_section_single_chunk():
    assert len(chunk_units(units(3), size=400, overlap=50)) == 1


@pytest.mark.parametrize("size,overlap", [(4, 4), (4, 5), (0, 0), (4, -1)])
def test_invalid_settings_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_units(units(10), size=size, overlap=overlap)
