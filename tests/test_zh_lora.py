from brltok.zh_lora import clean_hyp, format_braille, restore_spaces, step_indices, token_chunks, user_turn

B = "⠍⠮ ⠝⠩ ⠓⠾⠋⠮"


def test_unicode_is_identity():
    assert format_braille(B, "unicode") == B


def test_ascii_is_one_character_per_cell_and_keeps_spaces():
    a = format_braille(B, "ascii")
    assert len(a) == len(B) and a.count(" ") == B.count(" ")
    assert all(ord(c) < 128 for c in a)


def test_user_turn_holds_the_formatted_braille():
    assert user_turn(B, "ascii").endswith(format_braille(B, "ascii"))


def test_clean_hyp():
    assert clean_hyp("<think>\n\n</think>\n\n每年学费。\n\n多余") == "每年学费。"
    assert clean_hyp("  \n") == ""


def test_step_indices_deterministic_and_distinct():
    a = step_indices(1000, 32, 0, 7)
    assert a == step_indices(1000, 32, 0, 7) and a != step_indices(1000, 32, 0, 8)
    assert len(set(a)) == 32


def test_restore_spaces_puts_tones_before_the_space():
    full = "⠳⠄⠙⠢⠙⠊⠆⠋⠦⠁⠐⠆"
    assert restore_spaces(full, "⠳⠙⠢ ⠙⠊⠋⠦⠁ ⠐⠆") == "⠳⠄⠙⠢ ⠙⠊⠆⠋⠦⠁ ⠐⠆"
    assert restore_spaces(full, "⠳⠄⠙⠢ ⠙⠊⠆⠋⠦⠁ ⠐⠆") == "⠳⠄⠙⠢ ⠙⠊⠆⠋⠦⠁ ⠐⠆"


def test_restore_spaces_result_minus_spaces_is_full():
    full = "⠍⠮⠄⠝⠩⠂⠓⠾⠂⠋⠮⠆"
    got = restore_spaces(full, "⠍⠮ ⠝⠩ ⠓⠾⠋⠮")
    assert got.replace(" ", "") == full and got.count(" ") == 2 and got.endswith("⠆")


def test_restore_spaces_rejects_other_differences():
    assert restore_spaces("⠍⠮⠄⠝⠩", "⠍⠮ ⠓⠩") is None
    assert restore_spaces("⠍⠮⠄⠝⠩⠓", "⠍⠮ ⠝⠩") is None
    assert restore_spaces("⠍⠮", "⠍⠮ ⠝") is None


def test_token_chunks_cover_everything_within_budget():
    lens = [900, 30, 400, 50, 60, 1200]
    ch = token_chunks(lens, 1000)
    assert sorted(i for c in ch for i in c) == list(range(6))
    assert all(len(c) == 1 or len(c) * max(lens[i] for i in c) <= 1000 for c in ch)
    assert token_chunks([10, 10], 1000) == [[0, 1]]
