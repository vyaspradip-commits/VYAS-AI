
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

from model.architecture.config import VyasConfig
from model.architecture.model import VyasTransformer
from model.training.trainer import VyasTrainer, set_seed


def create_model():
    """Create a small Transformer for fast CPU tests."""
    config = VyasConfig(
        vocab_size=16,
        context_length=8,
        embedding_dim=16,
        num_heads=2,
        num_layers=1,
        feedforward_multiplier=2,
        dropout=0.0,
        pad_token_id=0,
        unk_token_id=1,
        bos_token_id=2,
        eos_token_id=3,
    )
    config.validate()
    return VyasTransformer(config)


def create_dataset():
    inputs = torch.tensor([
        [2, 4, 5, 6],
        [2, 7, 8, 9],
        [2, 5, 6, 7],
        [2, 8, 9, 4],
    ], dtype=torch.long)

    targets = torch.tensor([
        [4, 5, 6, 3],
        [7, 8, 9, 3],
        [5, 6, 7, 3],
        [8, 9, 4, 3],
    ], dtype=torch.long)

    return TensorDataset(inputs, targets)


class TestVyasTrainer(unittest.TestCase):

    def setUp(self):
        set_seed(42)
        self.model = create_model()
        self.dataset = create_dataset()

        self.temp_dir = tempfile.TemporaryDirectory()
        self.checkpoint_dir = Path(self.temp_dir.name)

        self.trainer = VyasTrainer(
            model=self.model,
            training_dataset=self.dataset,
            batch_size=2,
            learning_rate=1e-3,
            device="cpu",
            checkpoint_dir=self.checkpoint_dir,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_training_epoch_updates_parameters(self):
        before = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        loss = self.trainer.train_epoch()

        after = list(self.model.parameters())

        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater(self.trainer.global_step, 0)

        changed = any(
            not torch.equal(old, new.detach())
            for old, new in zip(before, after)
        )

        self.assertTrue(changed)

    def test_padding_is_ignored_in_loss(self):
        logits = torch.randn(1, 3, 16)

        targets = torch.tensor([
            [4, 0, 5]
        ])

        loss, loss_sum, token_count = (
            self.trainer._calculate_loss(logits, targets)
        )

        expected = F.cross_entropy(
            logits[0, [0, 2]],
            torch.tensor([4, 5]),
        )

        self.assertTrue(torch.allclose(loss, expected))
        self.assertEqual(token_count.item(), 2)
        self.assertAlmostEqual(
            loss.item(),
            (loss_sum / token_count).item(),
            places=6,
        )

    def test_all_padding_targets_raise_error(self):
        logits = torch.randn(1, 3, 16)
        targets = torch.zeros((1, 3), dtype=torch.long)

        with self.assertRaises(ValueError):
            self.trainer._calculate_loss(logits, targets)

    def test_evaluation_returns_finite_loss(self):
        validation_dataset = create_dataset()

        trainer = VyasTrainer(
            model=create_model(),
            training_dataset=self.dataset,
            validation_dataset=validation_dataset,
            device="cpu",
            checkpoint_dir=self.checkpoint_dir,
        )

        loss = trainer.evaluate()

        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_evaluation_restores_training_mode(self):
        trainer = VyasTrainer(
            model=create_model(),
            training_dataset=self.dataset,
            validation_dataset=create_dataset(),
            device="cpu",
            checkpoint_dir=self.checkpoint_dir,
        )

        trainer.model.train()
        trainer.evaluate()
        self.assertTrue(trainer.model.training)

        trainer.model.eval()
        trainer.evaluate()
        self.assertFalse(trainer.model.training)

    def test_checkpoint_restores_model_and_training_state(self):
        self.trainer.train_epoch()

        self.trainer.best_validation_loss = 1.25

        checkpoint_path = self.checkpoint_dir / "test_checkpoint.pt"

        self.trainer.save_checkpoint(
            checkpoint_path,
            epoch=0,
            training_loss=2.0,
            validation_loss=1.25,
        )

        restored_model = create_model()

        restored_trainer = VyasTrainer(
            model=restored_model,
            training_dataset=self.dataset,
            device="cpu",
            checkpoint_dir=self.checkpoint_dir,
        )

        restored_trainer.load_checkpoint(checkpoint_path)

        for original, restored in zip(
            self.model.parameters(),
            restored_model.parameters(),
        ):
            self.assertTrue(
                torch.equal(original.detach(), restored.detach())
            )

        self.assertEqual(restored_trainer.start_epoch, 1)
        self.assertEqual(
            restored_trainer.global_step,
            self.trainer.global_step,
        )
        self.assertEqual(
            restored_trainer.best_validation_loss,
            1.25,
        )
        self.assertTrue(restored_trainer.optimizer.state)

    def test_empty_training_dataset_is_rejected(self):
        empty_dataset = TensorDataset(
            torch.empty((0, 4), dtype=torch.long),
            torch.empty((0, 4), dtype=torch.long),
        )

        with self.assertRaises(ValueError):
            VyasTrainer(
                model=create_model(),
                training_dataset=empty_dataset,
                device="cpu",
                checkpoint_dir=self.checkpoint_dir,
            )

    def test_all_padding_training_batch_is_rejected(self):
        inputs = torch.tensor([[2, 4, 5, 6]])
        targets = torch.zeros((1, 4), dtype=torch.long)

        dataset = TensorDataset(inputs, targets)

        trainer = VyasTrainer(
            model=create_model(),
            training_dataset=dataset,
            batch_size=1,
            device="cpu",
            checkpoint_dir=self.checkpoint_dir,
        )

        with self.assertRaises(ValueError):
            trainer.train_epoch()


if __name__ == "__main__":
    unittest.main()