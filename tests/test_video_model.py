from __future__ import annotations

import unittest

import numpy as np
import torch

from training.train_video_model import (
    INPUT_SIZE,
    OUTPUT_SIZE,
    VideoMotionNetwork,
    build_training_data,
    prompt_features,
)


class VideoMotionTrainingTests(unittest.TestCase):
    def test_prompt_features_are_repeatable_and_finite(self) -> None:
        first = prompt_features("A chicken drives a purple bus on the moon")
        second = prompt_features("A chicken drives a purple bus on the moon")
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (24,))
        self.assertTrue(np.isfinite(first).all())

    def test_synthetic_dataset_is_reproducible(self) -> None:
        features_a, targets_a = build_training_data(640, 1234)
        features_b, targets_b = build_training_data(640, 1234)
        np.testing.assert_array_equal(features_a, features_b)
        np.testing.assert_array_equal(targets_a, targets_b)
        self.assertEqual(features_a.shape, (640, INPUT_SIZE))
        self.assertEqual(targets_a.shape, (640, OUTPUT_SIZE))
        self.assertTrue(np.isfinite(features_a).all())
        self.assertTrue(np.isfinite(targets_a).all())

    def test_network_predicts_frame_parameters(self) -> None:
        model = VideoMotionNetwork()
        output = model(torch.zeros((3, INPUT_SIZE), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (3, OUTPUT_SIZE))
        self.assertTrue(torch.all(output >= -1.0))
        self.assertTrue(torch.all(output <= 1.0))


if __name__ == "__main__":
    unittest.main()
