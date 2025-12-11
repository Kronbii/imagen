"""
High-level API for running inference.
"""

import torch
from pathlib import Path
from typing import Optional, Dict

from .processor import FlambientInferenceProcessor


def run_inference(
    model_checkpoint: str,
    input_dir: str,
    output_dir: str,
    config_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict:
    """
    Load model and run inference on a folder.
    
    Args:
        model_checkpoint: Path to model checkpoint (.pt file)
        input_dir: Input directory with exposure stacks
        output_dir: Output directory for results
        config_path: Optional path to config.yaml (for model parameters)
        device: Optional device override ('cuda', 'cpu', 'cuda:0', etc.)
        
    Returns:
        Dictionary with processing results and metadata
    """
    import yaml
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from model import FlambientFusionModel
    
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    
    # Load config if provided
    config = {}
    if config_path is not None:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    
    # Get model parameters from config or defaults
    model_config = config.get('model', {})
    
    # Create model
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
    
    # Load checkpoint
    checkpoint = torch.load(model_checkpoint, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # Assume checkpoint is the state dict itself
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    # Create processor
    processor = FlambientInferenceProcessor(model, device, config)
    
    # Process folder
    result = processor.process_folder(input_dir, output_dir)
    
    return result

