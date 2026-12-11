from brltok.boundaries import align_path, intact_words, project_boundaries

A, B, C, D, E = "⠁⠃⠉⠙⠑"


def test_identical():
    s = f"{A}{B} {C}{D} {E}"
    assert project_boundaries(s, s) == [A + B, C + D, E]
    assert intact_words(s, s) == [True, True, True]


def test_merged_words_are_split():
    assert project_boundaries(f"{A}{B}{C}{D}", f"{A}{B} {C}{D}") == [A + B, C + D]
    assert intact_words(f"{A}{B}{C}{D}", f"{A}{B} {C}{D}") == [False, False]


def test_split_word_is_joined():
    assert project_boundaries(f"{A} {B}{C} {D}", f"{A}{B}{C} {D}") == [A + B + C, D]
    assert intact_words(f"{A} {B}{C} {D}", f"{A}{B}{C} {D}") == [False, True]


def test_substitution_and_missing_cell():
    assert project_boundaries(f"{A}{E} {C}", f"{A}{B} {C}{D}") == [A + E, C]


def test_empty_segment_when_word_missing():
    segs = project_boundaries(f"{A}{B}", f"{A}{B} {C}")
    assert segs == [A + B, ""] and intact_words(f"{A}{B}", f"{A}{B} {C}") == [True, False]


def test_path_ends():
    p = align_path(A + B, A + C + B)
    assert p[0] == (0, 0) and p[-1] == (2, 3)
