import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from training.prepare_corpus import prepare_corpus


class DatasetPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_root = self.root / "sources"
        self.data_root.mkdir()
        self.source = self.data_root / "arabic.txt"
        self.source.write_text("مرحبا بك في كيكس شات", encoding="utf-8")
        self.manifest = self.root / "manifest.json"
        self.output = self.root / "corpus.txt"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_manifest(self, **overrides) -> None:
        record = {
            "path": "arabic.txt",
            "source": "https://example.invalid/open-text",
            "license": "CC-BY-4.0",
            "language": "ar",
            "sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
            "rights_confirmed": True,
        }
        record.update(overrides)
        self.manifest.write_text(
            json.dumps({"format": "kix-dataset-manifest-v1", "datasets": [record]}),
            encoding="utf-8",
        )

    def test_verified_dataset_is_included_and_reported(self) -> None:
        self.write_manifest()
        report = prepare_corpus(self.manifest, self.data_root, self.output)
        self.assertIn("مرحبا", self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["dataset_count"], 1)
        self.assertTrue(self.output.with_suffix(".txt.report.json").is_file())

    def test_unconfirmed_rights_are_rejected(self) -> None:
        self.write_manifest(rights_confirmed=False)
        with self.assertRaisesRegex(ValueError, "Rights are not confirmed"):
            prepare_corpus(self.manifest, self.data_root, self.output)

    def test_unknown_license_is_rejected(self) -> None:
        self.write_manifest(license="Unknown-License")
        with self.assertRaisesRegex(ValueError, "not in the reviewed allowlist"):
            prepare_corpus(self.manifest, self.data_root, self.output)

    def test_path_traversal_is_rejected(self) -> None:
        self.write_manifest(path="../manifest.json")
        with self.assertRaisesRegex(ValueError, "escapes"):
            prepare_corpus(self.manifest, self.data_root, self.output)


if __name__ == "__main__":
    unittest.main()
