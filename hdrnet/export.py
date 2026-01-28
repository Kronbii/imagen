"""
Model export for deployment.

Exports trained HDRNet models to TorchScript or ONNX format for
production deployment.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from hdrnet.config import load_config
from hdrnet.model import create_model


logger = logging.getLogger(__name__)


class HDRNetExportWrapper(torch.nn.Module):
    """
    Wrapper for HDRNet that provides a clean export interface.

    Removes dictionary outputs and handles fixed input shapes for tracing.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        ambient: torch.Tensor,
        flash: torch.Tensor,
        lights_on: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass returning only the output tensor.

        Args:
            ambient: (Na, 3, H, W) ambient stack
            flash: (Nf, 3, H, W) flash stack
            lights_on: (Nl, 3, H, W) lights-on stack

        Returns:
            (3, H, W) output image
        """
        output, _ = self.model(ambient, flash, lights_on)
        return output


def export_model(
    checkpoint_path: str,
    config_path: str,
    output_path: str,
    format: str = "torchscript",
    example_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
) -> None:
    """
    Export trained model for deployment.

    Args:
        checkpoint_path: Path to trained checkpoint
        config_path: Path to configuration YAML
        output_path: Output path for exported model
        format: Export format ("torchscript" or "onnx")
        example_shapes: Dict with example input shapes for tracing
    """
    # Load configuration
    config = load_config(config_path)
    logger.info(f"Loaded configuration from: {config_path}")

    # Create model
    model = create_model(config.model)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    epoch = checkpoint.get("epoch", "unknown")
    logger.info(f"Loaded checkpoint from epoch {epoch}")

    # Wrap model for clean export
    export_model = HDRNetExportWrapper(model)

    # Default example shapes
    if example_shapes is None:
        example_shapes = {
            "ambient": (5, 3, 512, 512),  # 5 ambient exposures
            "flash": (1, 3, 512, 512),  # 1 flash image
            "lights_on": (0, 3, 512, 512),  # Empty lights_on set
        }

    # Create example inputs
    example_ambient = torch.randn(example_shapes["ambient"])
    example_flash = torch.randn(example_shapes["flash"])
    example_lights_on = torch.randn(example_shapes["lights_on"])

    # Handle empty tensor for lights_on
    if example_shapes["lights_on"][0] == 0:
        example_lights_on = torch.empty(0, 3, 512, 512)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "torchscript":
        _export_torchscript(
            export_model,
            (example_ambient, example_flash, example_lights_on),
            output_path,
        )
    elif format == "onnx":
        _export_onnx(
            export_model,
            (example_ambient, example_flash, example_lights_on),
            output_path,
        )
    else:
        raise ValueError(f"Unknown export format: {format}")


def _export_torchscript(
    model: torch.nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    output_path: Path,
) -> None:
    """
    Export model to TorchScript format.

    Args:
        model: Model to export
        example_inputs: Example inputs for tracing
        output_path: Output path
    """
    logger.info("Exporting to TorchScript...")

    try:
        # Try scripting first (preserves control flow)
        scripted = torch.jit.script(model)
        scripted.save(str(output_path))
        logger.info(f"Saved scripted model to: {output_path}")
    except Exception as e:
        logger.warning(f"Scripting failed ({e}), falling back to tracing...")

        # Fall back to tracing
        traced = torch.jit.trace(model, example_inputs)
        traced.save(str(output_path))
        logger.info(f"Saved traced model to: {output_path}")

    # Verify the exported model
    try:
        loaded = torch.jit.load(str(output_path))
        with torch.no_grad():
            output = loaded(*example_inputs)
        logger.info(f"Verification passed, output shape: {output.shape}")
    except Exception as e:
        logger.error(f"Verification failed: {e}")


def _export_onnx(
    model: torch.nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    output_path: Path,
) -> None:
    """
    Export model to ONNX format.

    Args:
        model: Model to export
        example_inputs: Example inputs for tracing
        output_path: Output path
    """
    logger.info("Exporting to ONNX...")

    # Export with dynamic axes for variable-length inputs
    dynamic_axes = {
        "ambient": {0: "num_ambient", 2: "height", 3: "width"},
        "flash": {0: "num_flash", 2: "height", 3: "width"},
        "lights_on": {0: "num_lights_on", 2: "height", 3: "width"},
        "output": {1: "height", 2: "width"},
    }

    torch.onnx.export(
        model,
        example_inputs,
        str(output_path),
        input_names=["ambient", "flash", "lights_on"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
    )

    logger.info(f"Saved ONNX model to: {output_path}")

    # Verify with ONNX runtime if available
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(output_path))
        inputs = {
            "ambient": example_inputs[0].numpy(),
            "flash": example_inputs[1].numpy(),
            "lights_on": example_inputs[2].numpy(),
        }
        outputs = session.run(None, inputs)
        logger.info(f"Verification passed, output shape: {outputs[0].shape}")
    except ImportError:
        logger.info("Install onnxruntime to verify ONNX export")
    except Exception as e:
        logger.warning(f"ONNX verification failed: {e}")


def main():
    """CLI entry point for export."""
    import argparse

    parser = argparse.ArgumentParser(description="Export HDRNet model for deployment")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Model checkpoint path"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument(
        "--output", type=str, required=True, help="Output path for exported model"
    )
    parser.add_argument(
        "--format",
        choices=["onnx", "torchscript"],
        default="torchscript",
        help="Export format",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    export_model(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        output_path=args.output,
        format=args.format,
    )


if __name__ == "__main__":
    main()
