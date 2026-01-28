"""
Training loop implementation for HDRNet.

Handles training orchestration, logging, checkpointing, and validation.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from hdrnet.config import TrainingConfig
from hdrnet.model.losses import HDRNetLoss
from hdrnet.utils import ensure_dir, count_parameters, format_number


logger = logging.getLogger(__name__)


class HDRNetTrainer:
    """
    Training orchestration for HDRNet.

    Handles the training loop, validation, logging, and checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: TrainingConfig,
        output_dir: str,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            model: HDRNet model
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            config: Training configuration
            output_dir: Output directory for checkpoints and logs
            device: Device to train on (auto-detected if None)
        """
        self.config = config
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        # Setup device
        if device is None:
            if config.device == "auto":
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                device = torch.device(config.device)
        self.device = device

        # Model
        self.model = model.to(self.device)
        logger.info(f"Model parameters: {format_number(count_parameters(model))}")

        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Learning rate scheduler
        if config.lr_scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config.epochs - config.lr_warmup_epochs,
                eta_min=config.learning_rate * 0.01,
            )
        elif config.lr_scheduler == "step":
            self.scheduler = StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1,
            )
        else:
            self.scheduler = None

        # Loss function
        self.criterion = HDRNetLoss(
            l1_weight=config.l1_weight,
            perceptual_weight=config.perceptual_weight,
            ssim_weight=config.ssim_weight,
        )

        # Setup checkpoint directory
        self.checkpoint_dir = ensure_dir(self.output_dir / config.checkpoint_dir)

        # Metrics tracking
        self.best_val_loss = float("inf")
        self.metrics_history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }

        # Progress logger for console output
        self.progress = logging.getLogger("progress")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of average metrics for the epoch
        """
        self.model.train()
        epoch_losses: Dict[str, List[float]] = {}
        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            ambient = batch["ambient"].to(self.device)
            flash = batch["flash"].to(self.device)
            lights_on = batch["lights_on"].to(self.device)
            target = batch["target"].to(self.device)

            # Handle batch dimension (batch_size=1 for variable-length)
            if ambient.dim() == 5:
                # Padded batch: (B, N, C, H, W) -> process first sample only
                ambient = ambient[0]
                flash = flash[0]
                lights_on = lights_on[0]
                target = target[0]

            # Forward pass
            self.optimizer.zero_grad()
            output, intermediates = self.model(ambient, flash, lights_on)

            # Compute loss
            # Add batch dimension for loss computation
            output_batch = output.unsqueeze(0)
            target_batch = target.unsqueeze(0)
            loss, loss_dict = self.criterion(output_batch, target_batch)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.config.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )

            self.optimizer.step()

            # Track losses
            for key, value in loss_dict.items():
                if key not in epoch_losses:
                    epoch_losses[key] = []
                epoch_losses[key].append(value.item())

            # Log progress
            if (batch_idx + 1) % max(1, num_batches // 10) == 0:
                logger.debug(
                    f"Epoch {epoch} [{batch_idx + 1}/{num_batches}] "
                    f"Loss: {loss.item():.4f}"
                )

        # Compute average metrics
        avg_metrics = {key: sum(values) / len(values) for key, values in epoch_losses.items()}

        return avg_metrics

    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate the model.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of average validation metrics
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        val_losses: Dict[str, List[float]] = {}

        with torch.no_grad():
            for batch in self.val_loader:
                # Move data to device
                ambient = batch["ambient"].to(self.device)
                flash = batch["flash"].to(self.device)
                lights_on = batch["lights_on"].to(self.device)
                target = batch["target"].to(self.device)

                # Handle batch dimension
                if ambient.dim() == 5:
                    ambient = ambient[0]
                    flash = flash[0]
                    lights_on = lights_on[0]
                    target = target[0]

                # Forward pass
                output, _ = self.model(ambient, flash, lights_on)

                # Compute loss
                output_batch = output.unsqueeze(0)
                target_batch = target.unsqueeze(0)
                loss, loss_dict = self.criterion(output_batch, target_batch)

                # Track losses
                for key, value in loss_dict.items():
                    if key not in val_losses:
                        val_losses[key] = []
                    val_losses[key].append(value.item())

        # Compute average metrics
        avg_metrics = {key: sum(values) / len(values) for key, values in val_losses.items()}

        return avg_metrics

    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ) -> Path:
        """
        Save a checkpoint.

        Args:
            epoch: Current epoch number
            metrics: Current metrics
            is_best: Whether this is the best model so far

        Returns:
            Path to saved checkpoint
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "metrics": metrics,
            "config": self.config,
            "best_val_loss": self.best_val_loss,
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")

        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Epoch to resume from
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

        return checkpoint["epoch"] + 1

    def _warmup_lr(self, epoch: int):
        """Apply learning rate warmup."""
        if epoch < self.config.lr_warmup_epochs:
            warmup_factor = (epoch + 1) / self.config.lr_warmup_epochs
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.config.learning_rate * warmup_factor

    def train(self, start_epoch: int = 0):
        """
        Main training loop.

        Args:
            start_epoch: Epoch to start from (for resuming)
        """
        self.progress.info("=" * 60)
        self.progress.info("Starting HDRNet Training")
        self.progress.info("=" * 60)
        self.progress.info(f"Device: {self.device}")
        self.progress.info(f"Epochs: {self.config.epochs}")
        self.progress.info(f"Learning rate: {self.config.learning_rate}")
        self.progress.info(f"Train samples: {len(self.train_loader)}")
        if self.val_loader:
            self.progress.info(f"Val samples: {len(self.val_loader)}")
        self.progress.info("")

        start_time = time.time()

        for epoch in range(start_epoch, self.config.epochs):
            epoch_start = time.time()

            # Learning rate warmup
            self._warmup_lr(epoch)

            # Train
            train_metrics = self.train_epoch(epoch)
            self.metrics_history["train_loss"].append(train_metrics["total"])

            # Validate
            val_metrics = {}
            is_best = False
            if self.val_loader and (epoch + 1) % self.config.val_every == 0:
                val_metrics = self.validate(epoch)
                self.metrics_history["val_loss"].append(val_metrics.get("total", 0))

                # Track best model
                if val_metrics.get("total", float("inf")) < self.best_val_loss:
                    self.best_val_loss = val_metrics["total"]
                    is_best = True

            # Update learning rate
            if self.scheduler and epoch >= self.config.lr_warmup_epochs:
                self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.metrics_history["learning_rate"].append(current_lr)

            # Log epoch results
            epoch_time = time.time() - epoch_start
            log_msg = (
                f"Epoch {epoch + 1}/{self.config.epochs} "
                f"({epoch_time:.1f}s) - "
                f"Train: {train_metrics['total']:.4f}"
            )
            if val_metrics:
                log_msg += f" - Val: {val_metrics['total']:.4f}"
                if is_best:
                    log_msg += " (best)"
            log_msg += f" - LR: {current_lr:.2e}"

            self.progress.info(log_msg)
            logger.info(log_msg)

            # Save checkpoint
            if (epoch + 1) % self.config.checkpoint_every == 0:
                self.save_checkpoint(
                    epoch + 1,
                    {"train": train_metrics, "val": val_metrics},
                    is_best=is_best,
                )

            # Save best model separately
            if is_best and self.config.save_best:
                self.save_checkpoint(
                    epoch + 1,
                    {"train": train_metrics, "val": val_metrics},
                    is_best=True,
                )

        total_time = time.time() - start_time
        self.progress.info("")
        self.progress.info("=" * 60)
        self.progress.info(f"Training complete! Total time: {total_time / 60:.1f} minutes")
        self.progress.info(f"Best validation loss: {self.best_val_loss:.4f}")
        self.progress.info("=" * 60)

        # Save final checkpoint
        final_path = self.checkpoint_dir / "final_model.pt"
        torch.save(
            {
                "epoch": self.config.epochs,
                "model_state_dict": self.model.state_dict(),
                "metrics_history": self.metrics_history,
                "best_val_loss": self.best_val_loss,
            },
            final_path,
        )
        logger.info(f"Saved final model: {final_path}")
