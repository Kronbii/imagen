"""
Trainer for Flambient Fusion Model with mixed precision support.
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

import numpy as np

# Optional imports for logging
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# Import validation metrics
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from losses.gradient_loss import SSIMLoss
try:
    from losses.perceptual import LPIPSLoss
    HAS_LPIPS = True
except:
    HAS_LPIPS = False


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute PSNR between predicted and target images."""
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return psnr.item()


class FlambientTrainer:
    """
    Trainer for Flambient Fusion Model.
    
    Features:
    - Mixed precision training (AMP)
    - Gradient accumulation
    - Learning rate scheduling
    - Checkpoint saving/loading
    - TensorBoard/WandB logging
    - Brightness histogram logging
    """
    
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        # Optimizer settings
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        betas: Tuple[float, float] = (0.9, 0.999),
        # Training settings
        num_epochs: int = 100,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        # Mixed precision
        use_amp: bool = True,
        # Scheduler
        scheduler_type: str = 'cosine',  # 'cosine', 'onecycle', 'none'
        warmup_epochs: int = 5,
        # Checkpointing
        checkpoint_dir: str = './checkpoints',
        save_every_n_epochs: int = 5,
        save_best: bool = True,
        # Logging
        log_dir: str = './logs',
        log_every_n_steps: int = 100,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: str = 'flambient-fusion',
        wandb_run_name: Optional[str] = None,
        # Validation
        val_every_n_epochs: int = 1,
        # Device
        device: Optional[str] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model: FlambientFusionModel instance
            loss_fn: Combined loss function
            train_loader: Training data loader
            val_loader: Optional validation data loader
            learning_rate: Initial learning rate
            weight_decay: Weight decay for AdamW
            betas: Adam betas
            num_epochs: Total training epochs
            gradient_accumulation_steps: Accumulate gradients over N steps
            max_grad_norm: Max gradient norm for clipping
            use_amp: Use automatic mixed precision
            scheduler_type: LR scheduler type
            warmup_epochs: Number of warmup epochs
            checkpoint_dir: Directory for saving checkpoints
            save_every_n_epochs: Save checkpoint every N epochs
            save_best: Save best model based on validation loss
            log_dir: Directory for logs
            log_every_n_steps: Log metrics every N steps
            use_tensorboard: Use TensorBoard logging
            use_wandb: Use Weights & Biases logging
            wandb_project: W&B project name
            wandb_run_name: W&B run name
            val_every_n_epochs: Run validation every N epochs
            device: Device to train on
        """
        # Device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        
        # Model
        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
        )
        
        # Settings
        self.num_epochs = num_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.use_amp = use_amp and self.device.type == 'cuda'
        self.val_every_n_epochs = val_every_n_epochs
        self.log_every_n_steps = log_every_n_steps
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler(
            scheduler_type, warmup_epochs, len(train_loader)
        )
        
        # Checkpointing
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_n_epochs = save_every_n_epochs
        self.save_best = save_best
        self.best_val_loss = float('inf')
        
        # Logging
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = None
        if use_tensorboard and HAS_TENSORBOARD:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        if use_wandb and HAS_WANDB:
            wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config={
                    'learning_rate': learning_rate,
                    'num_epochs': num_epochs,
                    'batch_size': train_loader.batch_size,
                    'use_amp': use_amp,
                }
            )
            self.use_wandb = True
        else:
            self.use_wandb = False
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)
        
        # Validation metrics
        self.ssim_loss = SSIMLoss(size_average=True).to(self.device)
        if HAS_LPIPS:
            self.lpips_loss = LPIPSLoss().to(self.device)
        else:
            self.lpips_loss = None
    
    def _create_scheduler(
        self,
        scheduler_type: str,
        warmup_epochs: int,
        steps_per_epoch: int,
    ):
        """Create learning rate scheduler."""
        total_steps = self.num_epochs * steps_per_epoch
        
        if scheduler_type == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=1e-7,
            )
        elif scheduler_type == 'onecycle':
            return OneCycleLR(
                self.optimizer,
                max_lr=self.optimizer.param_groups[0]['lr'],
                total_steps=total_steps,
                pct_start=warmup_epochs / self.num_epochs,
            )
        else:
            return None
    
    def _compute_brightness_histogram(
        self,
        images: torch.Tensor,
        num_bins: int = 64,
    ) -> np.ndarray:
        """Compute brightness histogram for logging."""
        # Convert to luminance
        weights = torch.tensor([0.2126, 0.7152, 0.0722], device=images.device)
        luminance = (images * weights.view(1, 3, 1, 1)).sum(dim=1)
        
        # Flatten and compute histogram
        flat = luminance.flatten().cpu().numpy()
        hist, _ = np.histogram(flat, bins=num_bins, range=(0, 1))
        
        return hist / (hist.sum() + 1e-8)
    
    def _log_metrics(
        self,
        metrics: Dict[str, float],
        step: int,
        prefix: str = 'train',
    ):
        """Log metrics to TensorBoard and/or WandB."""
        # TensorBoard
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(f'{prefix}/{name}', value, step)
        
        # WandB
        if self.use_wandb:
            wandb.log({f'{prefix}/{name}': value for name, value in metrics.items()}, step=step)
    
    def _log_images(
        self,
        images: Dict[str, torch.Tensor],
        step: int,
        prefix: str = 'train',
    ):
        """Log images to TensorBoard and/or WandB."""
        if self.writer is not None:
            for name, img in images.items():
                # Ensure proper format
                if img.dim() == 4:
                    img = img[0]  # Take first in batch
                img = torch.clamp(img, 0, 1)
                self.writer.add_image(f'{prefix}/{name}', img, step)
        
        if self.use_wandb:
            wandb_images = {}
            for name, img in images.items():
                if img.dim() == 4:
                    img = img[0]
                img = torch.clamp(img, 0, 1)
                img_np = img.permute(1, 2, 0).cpu().numpy()
                wandb_images[f'{prefix}/{name}'] = wandb.Image(img_np)
            wandb.log(wandb_images, step=step)
    
    def _log_histograms(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        step: int,
        prefix: str = 'train',
    ):
        """Log brightness histograms."""
        pred_hist = self._compute_brightness_histogram(pred)
        target_hist = self._compute_brightness_histogram(target)
        
        if self.writer is not None:
            # Log as bar chart approximation
            for i, (p, t) in enumerate(zip(pred_hist, target_hist)):
                self.writer.add_scalars(
                    f'{prefix}/brightness_histogram',
                    {'pred': p, 'target': t},
                    step * len(pred_hist) + i
                )
    
    def train_epoch(self) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        
        epoch_losses = defaultdict(list)
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            ambient_stack = batch['ambient_stack'].to(self.device)
            flash_stack = batch['flash_stack'].to(self.device)
            target = batch['target'].to(self.device)
            flash_available = batch['flash_available'].to(self.device)
            lights_on = batch['lights_on'].to(self.device)
            
            # Get flash_mask for variable flash count handling
            flash_mask = batch.get('flash_mask', None)
            if flash_mask is not None:
                flash_mask = flash_mask.to(self.device)
            
            # Get masks if available
            window_mask = batch.get('window_mask', None)
            shadow_mask = batch.get('shadow_mask', None)
            if window_mask is not None:
                window_mask = window_mask.to(self.device)
            if shadow_mask is not None:
                shadow_mask = shadow_mask.to(self.device)
            
            # Check if we need to log images before forward pass
            should_log_images = (self.global_step % (self.log_every_n_steps * 10) == 0)
            
            # Forward pass with AMP
            with autocast(enabled=self.use_amp):
                final, base_linear, tone_map = self.model(
                    ambient_stack,
                    flash_stack,
                    flash_available,
                    lights_on,
                    flash_mask=flash_mask,
                )
                
                # Compute loss (pass masks if available)
                loss, loss_dict = self.loss_fn(
                    final, target, ambient_stack, base_linear,
                    window_mask=window_mask,
                    shadow_mask=shadow_mask,
                )
                loss = loss / self.gradient_accumulation_steps
                
                # Store predictions for logging if needed (detached and moved to CPU to save GPU memory)
                if should_log_images:
                    log_final = final.detach().cpu()
                    log_base_linear = base_linear.detach().cpu()
                    log_target = target.detach().cpu()
                else:
                    log_final = None
                    log_base_linear = None
                    log_target = None
            
            # Delete intermediate tensors to free memory (after saving for logging)
            # Note: Keep final, base_linear for backward pass - they may have gradients
            # We'll delete them after backward
            if 'tone_map' in locals():
                del tone_map
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Delete outputs after backward (gradients computed)
            del final, base_linear, loss
            
            # Optimizer step (with gradient accumulation)
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm
                    )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Delete input tensors after optimizer step
                del ambient_stack, flash_stack, target
                if window_mask is not None:
                    del window_mask
                if shadow_mask is not None:
                    del shadow_mask
                if flash_mask is not None:
                    del flash_mask
                
                # Clear cache after optimizer step
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                
                if self.scheduler is not None:
                    self.scheduler.step()
            
            # Record losses
            for key, value in loss_dict.items():
                if isinstance(value, torch.Tensor) and value.dim() == 0:
                    epoch_losses[key].append(value.item())
            
            # Logging
            if self.global_step % self.log_every_n_steps == 0:
                log_metrics = {k: np.mean(v[-self.log_every_n_steps:])
                             for k, v in epoch_losses.items() if v}
                log_metrics['lr'] = self.optimizer.param_groups[0]['lr']
                
                self._log_metrics(log_metrics, self.global_step, 'train')
                
                # Log example images periodically
                if should_log_images and log_final is not None:
                    self._log_images(
                        {
                            'prediction': log_final,
                            'target': log_target,
                            'base_linear': log_base_linear,
                        },
                        self.global_step,
                        'train'
                    )
                    self._log_histograms(
                        log_final, log_target,
                        self.global_step, 'train'
                    )
                    # Clear logging tensors
                    del log_final, log_base_linear, log_target
            
            self.global_step += 1
            
            # Progress
            if batch_idx % 50 == 0:
                print(f'  Batch {batch_idx}/{num_batches}, '
                      f'Loss: {loss_dict["total"].item():.4f}, '
                      f'LR: {self.optimizer.param_groups[0]["lr"]:.2e}')
        
        # Compute epoch averages
        return {k: np.mean(v) for k, v in epoch_losses.items()}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation with metrics."""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        val_losses = defaultdict(list)
        val_metrics = defaultdict(list)
        
        # Save validation images directory
        val_img_dir = self.log_dir / f'val_epoch_{self.current_epoch}'
        val_img_dir.mkdir(parents=True, exist_ok=True)
        
        for batch_idx, batch in enumerate(self.val_loader):
            ambient_stack = batch['ambient_stack'].to(self.device)
            flash_stack = batch['flash_stack'].to(self.device)
            target = batch['target'].to(self.device)
            flash_available = batch['flash_available'].to(self.device)
            lights_on = batch['lights_on'].to(self.device)
            
            # Get masks if available
            window_mask = batch.get('window_mask', None)
            shadow_mask = batch.get('shadow_mask', None)
            if window_mask is not None:
                window_mask = window_mask.to(self.device)
            if shadow_mask is not None:
                shadow_mask = shadow_mask.to(self.device)
            
            with autocast(enabled=self.use_amp):
                final, base_linear, tone_map = self.model(
                    ambient_stack,
                    flash_stack,
                    flash_available,
                    lights_on,
                )
                
                # Clamp for metrics
                final_clamped = torch.clamp(final, 0, 1)
                target_clamped = torch.clamp(target, 0, 1)
                
                # Compute loss (pass masks if available)
                loss, loss_dict = self.loss_fn(
                    final_clamped, target_clamped, ambient_stack, base_linear,
                    window_mask=window_mask,
                    shadow_mask=shadow_mask,
                )
            
            # Record losses
            for key, value in loss_dict.items():
                if isinstance(value, torch.Tensor) and value.dim() == 0:
                    val_losses[key].append(value.item())
            
            # Compute metrics
            # PSNR
            psnr = compute_psnr(final_clamped, target_clamped)
            val_metrics['psnr'].append(psnr)
            
            # SSIM
            ssim_val = 1.0 - self.ssim_loss(final_clamped, target_clamped).item()
            val_metrics['ssim'].append(ssim_val)
            
            # LPIPS
            if self.lpips_loss is not None:
                lpips_val = self.lpips_loss(final_clamped, target_clamped).item()
                val_metrics['lpips'].append(lpips_val)
            
            # Save images for first batch
            if batch_idx == 0:
                # Save base images
                from utils.debug_visuals import save_debug_visuals
                save_debug_visuals(
                    final_clamped,
                    target_clamped,
                    window_mask,
                    shadow_mask,
                    save_dir=str(val_img_dir),
                    prefix='val',
                    epoch=self.current_epoch,
                    step=batch_idx,
                )
        
        # Combine losses and metrics
        results = {k: np.mean(v) for k, v in val_losses.items()}
        results.update({k: np.mean(v) for k, v in val_metrics.items()})
        
        # Log validation images to tensorboard
        self._log_images(
            {
                'prediction': final_clamped,
                'target': target_clamped,
                'base_linear': base_linear,
            },
            self.global_step,
            'val'
        )
        
        return results
    
    def save_checkpoint(
        self,
        filename: str,
        is_best: bool = False,
    ):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history),
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        print(f'Saved checkpoint: {path}')
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            print(f'Saved best model: {best_path}')
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint.
        
        Note: weights_only=False is required because checkpoints contain
        optimizer states, schedulers, and other non-weight objects.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.train_history = defaultdict(list, checkpoint.get('train_history', {}))
        self.val_history = defaultdict(list, checkpoint.get('val_history', {}))
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        print(f'Loaded checkpoint from epoch {self.current_epoch}')
    
    def train(self, resume_from: Optional[str] = None):
        """
        Run full training loop.
        
        Args:
            resume_from: Optional path to checkpoint to resume from
        """
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        
        print(f'Starting training on {self.device}')
        print(f'  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}')
        print(f'  Training samples: {len(self.train_loader.dataset)}')
        if self.val_loader:
            print(f'  Validation samples: {len(self.val_loader.dataset)}')
        print(f'  Epochs: {self.num_epochs}')
        print(f'  Mixed precision: {self.use_amp}')
        print()
        
        start_epoch = self.current_epoch
        
        for epoch in range(start_epoch, self.num_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            print(f'Epoch {epoch + 1}/{self.num_epochs}')
            
            # Training
            train_metrics = self.train_epoch()
            
            for k, v in train_metrics.items():
                self.train_history[k].append(v)
            
            epoch_time = time.time() - epoch_start
            print(f'  Train Loss: {train_metrics.get("total", 0):.4f}, '
                  f'Time: {epoch_time:.1f}s')
            
            # Validation
            if (epoch + 1) % self.val_every_n_epochs == 0:
                val_metrics = self.validate()
                
                for k, v in val_metrics.items():
                    self.val_history[k].append(v)
                
                self._log_metrics(val_metrics, self.global_step, 'val')
                
                val_loss = val_metrics.get('total', float('inf'))
                print(f'  Val Loss: {val_loss:.4f}')
                
                # Save best model
                if self.save_best and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best_model.pt', is_best=True)
            
            # Periodic checkpoint
            if (epoch + 1) % self.save_every_n_epochs == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pt')
            
            print()
        
        # Final checkpoint
        self.save_checkpoint('final_model.pt')
        
        # Close logging
        if self.writer is not None:
            self.writer.close()
        
        if self.use_wandb:
            wandb.finish()
        
        print('Training complete!')
        
        return self.train_history, self.val_history


class DistributedTrainer(FlambientTrainer):
    """
    Trainer with DistributedDataParallel support.
    For multi-GPU training.
    """
    
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        local_rank: int,
        **kwargs,
    ):
        # Set device based on local rank
        device = f'cuda:{local_rank}'
        kwargs['device'] = device
        
        super().__init__(model, loss_fn, train_loader, **kwargs)
        
        self.local_rank = local_rank
        
        # Wrap model in DDP
        self.model = torch.nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[local_rank],
            output_device=local_rank,
        )
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Only save from rank 0."""
        if self.local_rank == 0:
            super().save_checkpoint(filename, is_best)

