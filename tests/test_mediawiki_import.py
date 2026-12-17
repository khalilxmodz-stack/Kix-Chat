import bz2
import tempfile
import unittest
from pathlib import Path

from training.import_mediawiki_xml import extract_dump


XML = """<?xml version="1.0" encoding="UTF-8"?>
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page>
    <title>مرحبا</title><ns>0</ns><id>10</id>
    <revision><id>99</id><contributor><username>Editor</username></contributor>
      <text xml:space="preserve">هذا نص عربي للاختبار.</text>
    </revision>
  </page>
  <page>
    <title>Talk:مرحبا</title><ns>1</ns><id>11</id>
    <revision><id>100</id><text>يجب تجاهل صفحة النقاش.</text></revision>
  </page>
  <page>
    <title>تحويل</title><ns>0</ns><id>12</id><redirect title="مرحبا"/>
    <revision><id>101</id><text>يجب تجاهل التحويل.</text></revision>
  </page>
</mediawiki>
"""


class MediaWikiImportTests(unittest.TestCase):
    def test_stream_extracts_article_and_attribution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump = root / "mini.xml.bz2"
            dump.write_bytes(bz2.compress(XML.encode("utf-8")))
            output = root / "arwiki.txt"
            attribution = root / "arwiki.attribution.jsonl"

            report = extract_dump(
                dump=dump,
                output=output,
                attribution_output=attribution,
                wiki_code="ar",
                source_url="https://dumps.wikimedia.org/test/mini.xml.bz2",
                license_id="CC-BY-SA-4.0",
            )

            text = output.read_text(encoding="utf-8")
            metadata = attribution.read_text(encoding="utf-8")
            self.assertIn("هذا نص عربي", text)
            self.assertNotIn("صفحة النقاش", text)
            self.assertNotIn("يجب تجاهل التحويل", text)
            self.assertIn("oldid=99", metadata)
            self.assertEqual(report["pages"], 1)
            self.assertFalse(report["rights_confirmed"])
            self.assertTrue(report["review_required"])

    def test_rejects_unsupported_license_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump = root / "mini.xml"
            dump.write_text(XML, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires a reviewed"):
                extract_dump(
                    dump, root / "out.txt", root / "attr.jsonl",
                    "en", "https://example.org/dump.xml", "Unknown",
                )


if __name__ == "__main__":
    unittest.main()
