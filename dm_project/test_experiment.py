from __future__ import annotations

import unittest

import numpy as np
import torch

from interaction import (
    ExperimentConfig,
    InteractionAutoencoder,
    evaluate_clustering,
    fit_improved_shade,
    fit_original_shade,
)


class InteractionAutoencoderTests(unittest.TestCase):
    def test_interaction_and_control_have_expected_shapes_and_equal_capacity(self) -> None:
        interaction = InteractionAutoencoder(6, embedding_size=3, interaction_rank=2)
        control = InteractionAutoencoder(
            6, embedding_size=3, interaction_rank=2, interaction=False
        )
        batch = torch.randn(5, 6)

        embedding, reconstruction = interaction(batch)
        self.assertEqual(tuple(embedding.shape), (5, 3))
        self.assertEqual(tuple(reconstruction.shape), (5, 6))
        self.assertEqual(
            sum(parameter.numel() for parameter in interaction.parameters()),
            sum(parameter.numel() for parameter in control.parameters()),
        )
        self.assertTrue(torch.isfinite(interaction.regularization_loss()))

    def test_model_training_smoke_and_label_metrics(self) -> None:
        generator = np.random.default_rng(42)
        x = np.concatenate(
            (
                generator.normal(-2, 0.25, size=(40, 4)),
                generator.normal(2, 0.25, size=(40, 4)),
            )
        ).astype(np.float32)
        labels, embedding, _, _ = fit_improved_shade(
            x,
            seed=5,
            config=ExperimentConfig(batch_size=20, embedding_size=2, epochs=1),
            model_kind="sparse",
            interaction_rank=2,
            gamma=1e-4,
            device=torch.device("cpu"),
        )
        before = labels.copy()
        metrics = evaluate_clustering(
            x, embedding, np.repeat([0, 1], 40), labels, 5, seed=5
        )
        np.testing.assert_array_equal(labels, before)
        self.assertEqual(len(labels), len(x))
        self.assertIn("ari", metrics)
        self.assertIn("dcsi_embedding", metrics)

    def test_original_shade_baseline_smoke(self) -> None:
        generator = np.random.default_rng(7)
        x = np.concatenate(
            (
                generator.normal(-1, 0.3, size=(30, 3)),
                generator.normal(1, 0.3, size=(30, 3)),
            )
        ).astype(np.float32)
        labels, embedding, parameters, _ = fit_original_shade(
            x,
            seed=8,
            config=ExperimentConfig(batch_size=20, embedding_size=2, epochs=1),
            device=torch.device("cpu"),
        )
        self.assertEqual(len(labels), len(x))
        self.assertEqual(embedding.shape, (len(x), 2))
        self.assertGreater(parameters, 0)

    def test_interaction_and_capacity_models_train(self) -> None:
        generator = np.random.default_rng(9)
        x = np.concatenate(
            (
                generator.normal(-1, 0.3, size=(30, 3)),
                generator.normal(1, 0.3, size=(30, 3)),
            )
        ).astype(np.float32)
        parameter_counts = []
        for model_kind in ("interaction", "capacity"):
            labels, embedding, parameters, _ = fit_improved_shade(
                x,
                seed=10,
                config=ExperimentConfig(batch_size=20, embedding_size=2, epochs=1),
                model_kind=model_kind,
                interaction_rank=2,
                device=torch.device("cpu"),
            )
            self.assertEqual(len(labels), len(x))
            self.assertEqual(embedding.shape, (len(x), 2))
            parameter_counts.append(parameters)
        self.assertEqual(parameter_counts[0], parameter_counts[1])


if __name__ == "__main__":
    unittest.main()
