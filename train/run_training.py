#!/usr/bin/env python3
"""
Training script for Flambient Fusion Model.

Usage:
    python train/run_training.py --config train/config.yaml
    python train/run_training.py --config train/config.yaml --resume checkpoints/checkpoint_epoch_50.pt
"""

import argparse
import os
import sys
import random
from pathlib import Path

import yaml
import torch
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model import FlambientFusionModel
from losses import CombinedLoss, create_loss_function
from train.dataset import create_dataloader, create_train_val_dataloaders
from train.trainer import FlambientTrainer


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_model_from_config(config: dict) -> FlambientFusionModel:
    """Create model from configuration."""
    model_config = config.get('model', {})
    
    model = FlambientFusionModel(
        n_ambient=model_config.get('n_ambient', 5),
        n_flash=model_config.get('n_flash', 3),
        base_channels=model_config.get('base_channels', 64),
        num_levels=model_config.get('num_levels', 4),
        embedding_dim=model_config.get('embedding_dim', 512),
        tone_grid=model_config.get('tone_grid', 16),
        use_residual_decoder=model_config.get('use_residual_decoder', True),
        use_multiscale_hdr=model_config.get('use_multiscale_hdr', False),
        use_cross_attention_fusion=model_config.get('use_cross_attention_fusion', True),
    )
    
    return model


def create_dataloaders_from_config(config: dict):
    """Create data loaders from configuration.
    
    Returns:
        train_loader, val_loader, max_flash_frames
    """
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    
    train_root = data_config.get('train_root', './data/train')
    val_root = data_config.get('val_root', None)
    val_split = data_config.get('val_split', 0.1)
    
    image_size = tuple(data_config.get('image_size', [512, 512]))
    batch_size = data_config.get('batch_size', 4)
    num_workers = data_config.get('num_workers', 4)
    augment = data_config.get('augment', True)
    extract_masks = data_config.get('extract_masks', True)
    window_threshold = data_config.get('window_threshold', 0.6)
    shadow_threshold = data_config.get('shadow_threshold', 0.15)
    
    n_ambient = model_config.get('n_ambient', 5)
    n_flash = model_config.get('n_flash', 3)
    max_flash_frames = model_config.get('max_flash_frames', None)  # Auto-detect if None
    
    if val_root is not None and Path(val_root).exists():
        # Separate train and val directories
        train_loader = create_dataloader(
            data_root=train_root,
            batch_size=batch_size,
            n_ambient=n_ambient,
            n_flash=n_flash,
            max_flash_frames=max_flash_frames,
            image_size=image_size,
            augment=augment,
            num_workers=num_workers,
            shuffle=True,
            extract_masks=extract_masks,
            window_threshold=window_threshold,
            shadow_threshold=shadow_threshold,
        )
        
        val_loader = create_dataloader(
            data_root=val_root,
            batch_size=batch_size,
            n_ambient=n_ambient,
            n_flash=n_flash,
            max_flash_frames=max_flash_frames,
            image_size=image_size,
            augment=False,
            num_workers=num_workers,
            shuffle=False,
            extract_masks=extract_masks,
            window_threshold=window_threshold,
            shadow_threshold=shadow_threshold,
        )
        
        # Get max_flash_frames from train dataset
        max_flash_frames = train_loader.dataset.max_flash_frames
    else:
        # Split from single directory
        train_loader, val_loader = create_train_val_dataloaders(
            data_root=train_root,
            val_split=val_split,
            batch_size=batch_size,
            n_ambient=n_ambient,
            n_flash=n_flash,
            max_flash_frames=max_flash_frames,
            image_size=image_size,
            num_workers=num_workers,
            seed=config.get('hardware', {}).get('seed', 42),
            extract_masks=extract_masks,
            window_threshold=window_threshold,
            shadow_threshold=shadow_threshold,
        )
        
        # Get max_flash_frames from train dataset
        max_flash_frames = train_loader.dataset.max_flash_frames
    
    return train_loader, val_loader, max_flash_frames


def main():
    parser = argparse.ArgumentParser(
        description='Train Flambient Fusion Model'
    )
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Device override (cuda/cpu)'
    )
    parser.add_argument(
        '--wandb', action='store_true',
        help='Enable W&B logging'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print(f'Loading configuration from: {args.config}')
    config = load_config(args.config)
    
    # Set seed
    seed = config.get('hardware', {}).get('seed', 42)
    set_seed(seed)
    print(f'Random seed: {seed}')
    
    # Determine device
    if args.device:
        device = args.device
    else:
        device = config.get('hardware', {}).get('device', 'cuda')
        if device == 'cuda' and not torch.cuda.is_available():
            print('CUDA not available, falling back to CPU')
            device = 'cpu'
    print(f'Using device: {device}')
    
    # Create data loaders first (to get max_flash_frames)
    print('Creating data loaders...')
    train_loader, val_loader, max_flash_frames = create_dataloaders_from_config(config)
    print(f'Training samples: {len(train_loader.dataset)}')
    if val_loader:
        print(f'Validation samples: {len(val_loader.dataset)}')
    print(f'Detected max_flash_frames: {max_flash_frames}')
    
    # Create model with max_flash_frames from dataset
    print('Creating model...')
    model_config = config.get('model', {})
    model = FlambientFusionModel(
        n_ambient=model_config.get('n_ambient', 5),
        n_flash=max_flash_frames,  # Use detected max_flash_frames
        base_channels=model_config.get('base_channels', 64),
        num_levels=model_config.get('num_levels', 4),
        embedding_dim=model_config.get('embedding_dim', 512),
        tone_grid=model_config.get('tone_grid', 16),
        use_residual_decoder=model_config.get('use_residual_decoder', True),
        use_multiscale_hdr=model_config.get('use_multiscale_hdr', False),
        use_cross_attention_fusion=model_config.get('use_cross_attention_fusion', True),
    )
    
    # Print model info
    param_counts = model.get_num_parameters()
    print(f'Model parameters:')
    for name, count in param_counts.items():
        print(f'  {name}: {count:,}')
    
    # Create loss function
    print('Creating loss function...')
    loss_config = config.get('loss', {})
    loss_fn = create_loss_function(loss_config)
    
    # Training config
    training_config = config.get('training', {})
    checkpoint_config = config.get('checkpointing', {})
    logging_config = config.get('logging', {})
    paths_config = config.get('paths', {})
    
    # Override batch_size from training config if present
    if 'batch_size' in training_config:
        batch_size = training_config['batch_size']
    
    # Override resume if specified in command line
    resume_from = args.resume or checkpoint_config.get('resume_from')
    
    # Override wandb if specified
    use_wandb = args.wandb or logging_config.get('use_wandb', False)
    
    # Create trainer
    print('Creating trainer...')
    trainer = FlambientTrainer(
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        # Optimizer
        learning_rate=training_config.get('lr', training_config.get('learning_rate', 1e-4)),
        weight_decay=training_config.get('weight_decay', 1e-5),
        betas=tuple(training_config.get('betas', [0.9, 0.999])),
        # Training
        num_epochs=training_config.get('num_epochs', 100),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 1),
        max_grad_norm=training_config.get('max_grad_norm', 1.0),
        use_amp=training_config.get('use_amp', True),
        scheduler_type=training_config.get('scheduler_type', 'cosine'),
        warmup_epochs=training_config.get('warmup_epochs', 5),
        # Checkpointing
        checkpoint_dir=paths_config.get('save_dir', checkpoint_config.get('checkpoint_dir', './checkpoints')),
        save_every_n_epochs=training_config.get('save_every', checkpoint_config.get('save_every_n_epochs', 5)),
        save_best=checkpoint_config.get('save_best', True),
        # Logging
        log_dir=paths_config.get('log_dir', logging_config.get('log_dir', './logs')),
        log_every_n_steps=training_config.get('log_every', logging_config.get('log_every_n_steps', 100)),
        use_tensorboard=logging_config.get('use_tensorboard', True),
        use_wandb=use_wandb,
        wandb_project=logging_config.get('wandb_project', 'flambient-fusion'),
        wandb_run_name=logging_config.get('wandb_run_name'),
        val_every_n_epochs=logging_config.get('val_every_n_epochs', 1),
        # Device
        device=device,
    )
    
    # Start training
    print('\n' + '=' * 60)
    print('Starting training...')
    print('=' * 60 + '\n')
    
    train_history, val_history = trainer.train(resume_from=resume_from)
    
    # Save training history
    history_path = Path(checkpoint_config.get('checkpoint_dir', './checkpoints')) / 'history.yaml'
    with open(history_path, 'w') as f:
        yaml.dump({
            'train': {k: [float(v) for v in vals] for k, vals in train_history.items()},
            'val': {k: [float(v) for v in vals] for k, vals in val_history.items()},
        }, f)
    print(f'Saved training history to: {history_path}')


if __name__ == '__main__':
    main()

