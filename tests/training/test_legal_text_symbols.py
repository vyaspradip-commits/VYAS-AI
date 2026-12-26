from pathlib import Path


SOURCE = Path(
    "legal_data/processed/english/"
    "constitution_of_india_unsorted_clean.txt"
)

CORRECTED = Path(
    "legal_data/processed/english/"
    "constitution_of_india_unsorted_clean_symbols.txt"
)


def test_symbol_correction_matches_expected_replacement():
    original = SOURCE.read_text(encoding="utf-8")
    corrected = CORRECTED.read_text(encoding="utf-8")

    assert corrected == original.replace("\uf02a", "*")


def test_symbol_correction_preserves_character_count():
    original = SOURCE.read_text(encoding="utf-8")
    corrected = CORRECTED.read_text(encoding="utf-8")

    assert len(original) == len(corrected)


def test_corrected_text_has_no_private_use_glyph():
    corrected = CORRECTED.read_text(encoding="utf-8")

    assert "\uf02a" not in corrected


def test_corrected_text_has_no_replacement_or_null_characters():
    corrected = CORRECTED.read_text(encoding="utf-8")

    assert "\ufffd" not in corrected
    assert "\x00" not in corrected


def test_corrected_text_retains_important_legal_markers():
    corrected = CORRECTED.read_text(encoding="utf-8").lower()

    markers = [
        "1. name and territory of the union",
        "202.",
        "370.",
        "one hundred and sixth amendment",
        "330a.",
        "332a.",
        "334a.",
        "schedules",
    ]

    for marker in markers:
        assert marker in corrected, f"Missing legal marker: {marker}"
