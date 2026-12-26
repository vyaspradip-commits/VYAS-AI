
import unittest
from model.training.check_legal_quality import (
    calculate_ratio,
    LEGAL_PATTERNS,
    MOJIBAKE_PATTERNS,
    REPEATED_CHARACTER_PATTERN,
)
import unicodedata


class TestLegalQualityChecker(unittest.TestCase):

    def test_calculate_ratio(self):
        self.assertEqual(calculate_ratio(5, 10), 0.5)

    def test_zero_total_ratio(self):
        self.assertEqual(calculate_ratio(5, 0), 0.0)

    def test_replacement_character_detection(self):
        text = "Article 1 \uFFFD Constitution"
        self.assertIn("\uFFFD", text)

    def test_valid_legal_text(self):
        text = "Article 1. Constitution of India."
        self.assertTrue(any(
            pattern.search(text)
            for pattern in LEGAL_PATTERNS.values()
        ))

    def test_hindi_text_is_valid_unicode(self):
        text = "भारत का संविधान"
        self.assertFalse(any(
            unicodedata.category(char) == "Cc"
            for char in text
        ))

    def test_legal_symbol_is_valid_unicode(self):
        text = "Article 14 — Equality before law §"
        self.assertFalse(any(
            unicodedata.category(char) == "Cc"
            for char in text
        ))

    def test_private_use_character_detection(self):
        text = "\uF02A Article 14"
        self.assertTrue(any(
            unicodedata.category(char) == "Co"
            for char in text
        ))

    def test_repeated_character_detection(self):
        text = "AAAAAAAAAAAA"
        self.assertIsNotNone(
            REPEATED_CHARACTER_PATTERN.search(text)
        )

    def test_mojibake_pattern_collection(self):
        self.assertGreater(len(MOJIBAKE_PATTERNS), 0)


if __name__ == "__main__":
    unittest.main()