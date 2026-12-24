
import unittest

import torch

from model.architecture.config import VyasConfig
from model.architecture.model import (
    VyasTransformer,
    CausalSelfAttention,
)


def create_test_config():
    return VyasConfig(
        vocab_size=64,
        context_length=16,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        feedforward_multiplier=4,
        dropout=0.0,
    )


class TestVyasTransformer(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.config = create_test_config()
        self.model = VyasTransformer(self.config)
        self.model.eval()

    def test_output_shape(self):
        input_ids = torch.randint(0, 64, (2, 8))

        with torch.no_grad():
            output = self.model(input_ids)

        self.assertEqual(tuple(output.shape), (2, 8, 64))

    def test_causal_mask_prevents_future_access(self):
        attention = CausalSelfAttention(self.config)
        attention.eval()

        first_input = torch.randn(1, 8, 32)
        second_input = first_input.clone()

        # Change only future tokens.
        second_input[:, 4:, :] = torch.randn(1, 4, 32)

        with torch.no_grad():
            first_output = attention(first_input)
            second_output = attention(second_input)

        # Earlier positions must remain unchanged.
        torch.testing.assert_close(
            first_output[:, :4, :],
            second_output[:, :4, :],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_gradient_propagation(self):
        self.model.train()

        input_ids = torch.randint(0, 64, (2, 8))
        output = self.model(input_ids)

        loss = output.square().mean()
        loss.backward()

        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]

        self.assertTrue(
            all(gradient is not None for gradient in gradients)
        )

        self.assertTrue(
            all(torch.isfinite(gradient).all() for gradient in gradients)
        )

    def test_invalid_token_ids_are_rejected(self):
        invalid_input = torch.tensor([[0, 1, 64]])

        with self.assertRaises(ValueError):
            self.model(invalid_input)

    def test_negative_token_ids_are_rejected(self):
        invalid_input = torch.tensor([[0, -1, 2]])

        with self.assertRaises(ValueError):
            self.model(invalid_input)

    def test_excessive_sequence_length_is_rejected(self):
        input_ids = torch.randint(0, 64, (1, 17))

        with self.assertRaises(ValueError):
            self.model(input_ids)

    def test_empty_sequence_is_rejected(self):
        input_ids = torch.empty((1, 0), dtype=torch.long)

        with self.assertRaises(ValueError):
            self.model(input_ids)

    def test_wrong_input_dimensions_are_rejected(self):
        input_ids = torch.randint(0, 64, (8,))

        with self.assertRaises(ValueError):
            self.model(input_ids)

    def test_parameter_count(self):
        count = self.model.count_parameters()

        self.assertGreater(count, 0)
        self.assertEqual(
            count,
            sum(
                parameter.numel()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
        )

    def test_parameters_are_finite(self):
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)