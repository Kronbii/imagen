"""
Model export utilities for deployment.
Supports TorchScript and ONNX export.
"""

import torch
import yaml
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from model import FlambientFusionModel


def export_torchscript(
    model_checkpoint: str,
    config_path: str,
    out_path: str,
    device: Optional[str] = None,
    example_ambient_shape: tuple = (15, 512, 512),  # (3*5, H, W)
    example_flash_shape: tuple = (9, 512, 512),     # (3*3, H, W)
) -> str:
    """
    Export model to TorchScript for deployment.
    
    Args:
        model_checkpoint: Path to model checkpoint (.pt file)
        config_path: Path to config.yaml
        out_path: Output path for TorchScript model (.pt or .pth)
        device: Optional device override
        example_ambient_shape: Shape of example ambient input (C, H, W)
        example_flash_shape: Shape of example flash input (C, H, W)
        
    Returns:
        Path to exported model
    """
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get model parameters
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
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    # Create example inputs
    ambient_example = torch.randn(1, *example_ambient_shape, device=device)
    flash_example = torch.randn(1, *example_flash_shape, device=device)
    flash_available_example = torch.tensor([1.0], device=device)
    lights_on_example = torch.tensor([1.0], device=device)
    
    # Trace the model
    print("Tracing model...")
    try:
        traced_model = torch.jit.trace(
            model,
            (ambient_example, flash_example, flash_available_example, lights_on_example),
        )
        
        # Save
        out_path_obj = Path(out_path)
        out_path_obj.parent.mkdir(parents=True, exist_ok=True)
        traced_model.save(str(out_path_obj))
        
        print(f"TorchScript model exported to: {out_path}")
        return out_path
        
    except Exception as e:
        print(f"Error during TorchScript export: {e}")
        print("Trying script mode instead...")
        
        # Fallback to script mode
        try:
            scripted_model = torch.jit.script(model)
            scripted_model.save(str(out_path))
            print(f"TorchScript (scripted) model exported to: {out_path}")
            return out_path
        except Exception as e2:
            print(f"Error during TorchScript script export: {e2}")
            raise


def export_onnx(
    model_checkpoint: str,
    config_path: str,
    out_path: str,
    opset: int = 17,
    device: Optional[str] = None,
    example_ambient_shape: tuple = (15, 512, 512),
    example_flash_shape: tuple = (9, 512, 512),
) -> str:
    """
    Export model to ONNX format.
    
    Args:
        model_checkpoint: Path to model checkpoint (.pt file)
        config_path: Path to config.yaml
        out_path: Output path for ONNX model (.onnx)
        opset: ONNX opset version
        device: Optional device override
        example_ambient_shape: Shape of example ambient input (C, H, W)
        example_flash_shape: Shape of example flash input (C, H, W)
        
    Returns:
        Path to exported model
    """
    try:
        import onnx
        import onnxruntime
    except ImportError:
        raise ImportError(
            "ONNX export requires 'onnx' and 'onnxruntime' packages. "
            "Install with: pip install onnx onnxruntime"
        )
    
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get model parameters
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
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    # Create example inputs
    ambient_example = torch.randn(1, *example_ambient_shape, device=device)
    flash_example = torch.randn(1, *example_flash_shape, device=device)
    flash_available_example = torch.tensor([1.0], device=device)
    lights_on_example = torch.tensor([1.0], device=device)
    
    # Export to ONNX
    print("Exporting to ONNX...")
    out_path_obj = Path(out_path)
    out_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        (ambient_example, flash_example, flash_available_example, lights_on_example),
        str(out_path_obj),
        input_names=['ambient_stack', 'flash_stack', 'flash_available', 'lights_on'],
        output_names=['final', 'base_linear', 'tone_map_a', 'tone_map_b'],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes={
            'ambient_stack': {0: 'batch_size', 2: 'height', 3: 'width'},
            'flash_stack': {0: 'batch_size', 2: 'height', 3: 'width'},
            'final': {0: 'batch_size', 2: 'height', 3: 'width'},
            'base_linear': {0: 'batch_size', 2: 'height', 3: 'width'},
        },
    )
    
    print(f"ONNX model exported to: {out_path}")
    return out_path

