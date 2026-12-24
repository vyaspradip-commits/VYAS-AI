
import csv
import os
import random
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader


def set_seed(seed=42):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class VyasTrainer:
    """Training engine for the original Vyas Transformer."""

    def __init__(
        self,
        model,
        training_dataset,
        validation_dataset=None,
        batch_size=2,
        learning_rate=3e-4,
        weight_decay=0.01,
        max_grad_norm=1.0,
        device=None,
        seed=42,
        checkpoint_dir=None,
    ):

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if weight_decay < 0:
            raise ValueError("Weight decay cannot be negative.")

        if max_grad_norm <= 0:
            raise ValueError("Maximum gradient norm must be positive.")

        if len(training_dataset) == 0:
            raise ValueError("Training dataset is empty.")

        if validation_dataset is not None and len(validation_dataset) == 0:
            validation_dataset = None

        self.model = model
        self.config = model.config
        self.seed = seed

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model.to(self.device)

        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

        self.training_loader = DataLoader(
            training_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            generator=self.generator,
        )

        self.validation_loader = None

        if validation_dataset is not None:
            self.validation_loader = DataLoader(
                validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=self.device.type == "cuda",
            )

        if checkpoint_dir is None:
            checkpoint_dir = (
                Path(__file__).resolve().parent
                / "checkpoints"
            )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.log_path = self.checkpoint_dir / "training_log.csv"

        self.start_epoch = 0
        self.global_step = 0
        self.best_validation_loss = float("inf")

        self.pad_token_id = self.config.pad_token_id

    def _calculate_loss(self, logits, targets):
        """Calculate next-token loss while ignoring padding."""

        valid_tokens = targets.ne(self.pad_token_id).sum()

        if valid_tokens.item() == 0:
            raise ValueError(
                "Batch contains no valid target tokens."
            )

        loss_sum = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            targets.reshape(-1),
            ignore_index=self.pad_token_id,
            reduction="sum",
        )

        loss = loss_sum / valid_tokens

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss detected."
            )

        return loss, loss_sum.detach(), valid_tokens.detach()

    def train_epoch(self):

        self.model.train()

        total_loss = 0.0
        total_tokens = 0

        for input_ids, target_ids in self.training_loader:

            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            logits = self.model(input_ids)

            loss, loss_sum, token_count = self._calculate_loss(
                logits,
                target_ids,
            )

            loss.backward()

            clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm,
            )

            self.optimizer.step()

            total_loss += loss_sum.item()
            total_tokens += token_count.item()

            self.global_step += 1

        if total_tokens == 0:
            raise ValueError(
                "Training epoch contained no valid target tokens."
            )

        return total_loss / total_tokens

    @torch.no_grad()
    def evaluate(self):

        if self.validation_loader is None:
            return None

        previous_mode = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        try:
            for input_ids, target_ids in self.validation_loader:

                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)

                logits = self.model(input_ids)

                _, loss_sum, token_count = self._calculate_loss(
                    logits,
                    target_ids,
                )

                total_loss += loss_sum.item()
                total_tokens += token_count.item()

        finally:
            self.model.train(previous_mode)

        if total_tokens == 0:
            raise ValueError(
                "Validation dataset contains no valid target tokens."
            )

        return total_loss / total_tokens

    def _write_log(
        self,
        epoch,
        training_loss,
        validation_loss,
    ):

        file_exists = self.log_path.exists()

        with open(
            self.log_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            if not file_exists:
                writer.writerow([
                    "epoch",
                    "training_loss",
                    "validation_loss",
                    "global_step",
                ])

            writer.writerow([
                epoch + 1,
                training_loss,
                validation_loss,
                self.global_step,
            ])

    def save_checkpoint(
        self,
        path,
        epoch,
        training_loss,
        validation_loss,
    ):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "checkpoint_version": 1,
            "epoch": epoch,
            "global_step": self.global_step,
            "model_config": asdict(self.config),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_loss": training_loss,
            "validation_loss": validation_loss,
            "best_validation_loss": self.best_validation_loss,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": self.generator.get_state(),
        }

        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

        temporary_path = path.with_name(path.name + ".tmp")

        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load_checkpoint(self, path):
        """Resume from a checkpoint created by this trainer.

        Only load checkpoints you created and trust.
        """

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        if checkpoint.get("checkpoint_version") != 1:
            raise ValueError("Unsupported checkpoint version.")

        if checkpoint.get("model_config") != asdict(self.config):
            raise ValueError(
                "Checkpoint model configuration does not match."
            )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.start_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]

        self.best_validation_loss = checkpoint[
            "best_validation_loss"
        ]

        random.setstate(checkpoint["python_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])

        self.generator.set_state(
            checkpoint["loader_rng_state"]
        )

        if (
            torch.cuda.is_available()
            and "cuda_rng_state" in checkpoint
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print("Checkpoint restored successfully.")
        print("Next epoch:", self.start_epoch + 1)
        print("Global step:", self.global_step)

    def fit(self, epochs):

        if epochs <= 0:
            raise ValueError("Epoch count must be positive.")

        print("VYAS AI TRAINING")
        print("-" * 40)
        print("Device:", self.device)
        print("Parameters:", f"{self.model.count_parameters():,}")
        print("Batch size:", self.batch_size)
        print("Starting epoch:", self.start_epoch + 1)
        print("Epochs to run:", epochs)
        print("-" * 40)

        for epoch in range(
            self.start_epoch,
            self.start_epoch + epochs,
        ):

            training_loss = self.train_epoch()
            validation_loss = self.evaluate()

            if validation_loss is not None:
                if validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss

                    self.save_checkpoint(
                        self.checkpoint_dir / "best.pt",
                        epoch,
                        training_loss,
                        validation_loss,
                    )

            self.save_checkpoint(
                self.checkpoint_dir / "latest.pt",
                epoch,
                training_loss,
                validation_loss,
            )

            self._write_log(
                epoch,
                training_loss,
                validation_loss,
            )

            print(f"\nEpoch {epoch + 1}")
            print(f"Training loss: {training_loss:.6f}")

            if validation_loss is not None:
                print(
                    f"Validation loss: {validation_loss:.6f}"
                )
            else:
                print("Validation loss: unavailable")

            print("Global steps:", self.global_step)

        print("\nTraining session completed.")
        print("Checkpoints:", self.checkpoint_dir)
        print("Training log:", self.log_path)