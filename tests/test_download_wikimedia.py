import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from training.download_wikimedia import write_metadata


class WikimediaDownloadMetadataTests(unittest.TestCase):
    def test_download_metadata_never_auto_approves_rights(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "arwiki-dump.xml.bz2"
            target.write_bytes(b"sample dump")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            record = write_metadata(
                "ar", target, "https://dumps.wikimedia.org/arwiki/latest/file.bz2",
                digest, reused=False,
            )
            saved = json.loads(target.with_suffix(target.suffix + ".source.json").read_text())
            self.assertEqual(saved["sha256"], digest)
            self.assertEqual(record["license_candidate"], "CC-BY-SA-4.0")
            self.assertFalse(record["rights_confirmed"])
            self.assertTrue(record["review_required"])
            self.assertTrue(record["attribution_required"])


if __name__ == "__main__":
    unittest.main()
