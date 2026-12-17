import unittest

import torch

from training.byte_tokenizer import ByteTokenizer
from training.kix_model import KixLanguageModel, ModelConfig


class ByteTokenizerTests(unittest.TestCase):
    def test_round_trip_arabic_and_english(self) -> None:
        source = "Kix Chat — مرحباً بالعالم"
        self.assertEqual(ByteTokenizer.decode(ByteTokenizer.encode(source)), source)

    def test_rejects_invalid_token(self) -> None:
        with self.assertRaises(ValueError):
            ByteTokenizer.decode([256])


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.config = ModelConfig(
            vocab_size=ByteTokenizer.vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )
        self.model = KixLanguageModel(self.config)

    def test_forward_and_loss(self) -> None:
        inputs = torch.randint(0, 256, (2, 12), dtype=torch.long)
        targets = torch.randint(0, 256, (2, 12), dtype=torch.long)
        logits, loss = self.model(inputs, targets)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_backward_produces_gradients(self) -> None:
        inputs = torch.randint(0, 256, (2, 12), dtype=torch.long)
        _, loss = self.model(inputs, inputs)
        assert loss is not None
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in self.model.parameters()))

    def test_generation_appends_tokens(self) -> None:
        seed = torch.tensor([[65, 66, 67]], dtype=torch.long)
        generated = self.model.generate(seed, max_new_tokens=4, temperature=1.0)
        self.assertEqual(tuple(generated.shape), (1, 7))


if __name__ == "__main__":
    unittest.main()
