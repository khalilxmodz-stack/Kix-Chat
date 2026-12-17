import tempfile
import unittest
from pathlib import Path

from training.clean_corpus import clean_corpus, clean_text, language_hint


class CleanCorpusTests(unittest.TestCase):
    def test_wikitext_cleanup_and_arabic_normalization(self):
        result = clean_text("'''مرحبا''' [[العالم|بالعالم]] <ref>مصدر</ref>\n")
        self.assertIn("بالعالم", result)
        self.assertNotIn("<ref>", result)

    def test_language_hint(self):
        self.assertEqual(language_hint("هذه جملة عربية طويلة"), "ar")
        self.assertEqual(language_hint("This is a long English sentence"), "en")

    def test_exact_duplicates_and_pii_are_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "in.txt"
            out = root / "out.txt"
            document = ("هذه وثيقة عربية تعليمية تحتوي على معلومات عامة ومفيدة للغاية. " * 5)
            src.write_text(document + "\n\n" + document + "\n\n" +
                           ("Contact me at test@example.com for private matters. " * 4),
                           encoding="utf-8")
            report = clean_corpus(src, out, min_chars=40)
            text = out.read_text(encoding="utf-8")
            self.assertEqual(report["kept"], 1)
            self.assertEqual(report["exact_duplicate"], 1)
            self.assertNotIn("test@example.com", text)


if __name__ == "__main__":
    unittest.main()
