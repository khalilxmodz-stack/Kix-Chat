import tempfile
import unittest
from pathlib import Path

import torch

from training.kix_model import KixLanguageModel, ModelConfig
from training.model_format import (validate_kix_model, write_kix_model, write_kix_quantized_model)


class KixModelFormatTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        config = ModelConfig(
            vocab_size=256,
            block_size=24,
            n_layer=2,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        )
        self.model = KixLanguageModel(config).eval()
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "sample.kix"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_export_and_validate_round_trip(self) -> None:
        written = write_kix_model(self.model, self.path)
        self.assertTrue(self.path.is_file())
        self.assertGreater(written["bytes"], 36)
        report = validate_kix_model(self.path)
        self.assertEqual(report["format"], "KIXM v1 FP32")
        self.assertEqual(report["vocab_size"], 256)
        self.assertEqual(report["layers"], 2)
        self.assertEqual(report["tensor_count"], 28)

    def test_corrupt_payload_is_rejected(self) -> None:
        write_kix_model(self.model, self.path)
        content = bytearray(self.path.read_bytes())
        content[-1] ^= 0x5A
        self.path.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "corrupt"):
            validate_kix_model(self.path)

    def test_unsupported_vocabulary_is_rejected(self) -> None:
        self.model.config.vocab_size = 300
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            write_kix_model(self.model, self.path)


if __name__ == "__main__":
    unittest.main()
