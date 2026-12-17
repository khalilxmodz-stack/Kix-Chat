import unittest

from training.instruction_tune import encode_conversation, make_windows


class InstructionDataTests(unittest.TestCase):
    def test_only_assistant_body_is_supervised(self):
        tokens, mask = encode_conversation({"messages": [
            {"role": "user", "content": "ما هو KIX؟"},
            {"role": "assistant", "content": "محرك ذكاء اصطناعي."},
        ]})
        self.assertEqual(len(tokens), len(mask))
        self.assertTrue(any(mask))
        self.assertFalse(all(mask))
        windows = make_windows(tokens, mask, 24)
        self.assertTrue(windows)
        self.assertTrue(any(window[2].sum().item() > 0 for window in windows))

    def test_rejects_missing_assistant(self):
        with self.assertRaisesRegex(ValueError, "no assistant"):
            encode_conversation({"messages": [
                {"role": "user", "content": "Hello"}
            ]})


if __name__ == "__main__":
    unittest.main()
