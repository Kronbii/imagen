"""
Minimal Flask/FastAPI stub for web API integration.
This is a scaffolding example - not a full implementation.
"""

# Try FastAPI first, fallback to Flask
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

try:
    from flask import Flask, request, jsonify
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False

if not HAS_FASTAPI and not HAS_FLASK:
    raise ImportError(
        "Web API requires either 'fastapi' or 'flask'. "
        "Install with: pip install fastapi uvicorn OR pip install flask"
    )

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.api import run_inference


# Request/Response models
class InferenceRequest(BaseModel):
    """Request model for inference endpoint."""
    input_dir: str
    output_dir: str
    checkpoint: str
    config: str = None
    device: str = None


class InferenceResponse(BaseModel):
    """Response model for inference endpoint."""
    success: bool
    message: str
    metadata: dict = None


if HAS_FASTAPI:
    # FastAPI implementation
    app = FastAPI(
        title="Flambient Fusion API",
        description="API stub for Flambient Fusion Model inference",
        version="1.0.0",
    )
    
    @app.post("/infer-folder", response_model=InferenceResponse)
    async def infer_folder(request: InferenceRequest):
        """
        Run inference on a folder.
        
        Request body:
        {
            "input_dir": "/path/to/input",
            "output_dir": "/path/to/output",
            "checkpoint": "/path/to/checkpoint.pt",
            "config": "/path/to/config.yaml",  # optional
            "device": "cuda"  # optional
        }
        """
        try:
            result = run_inference(
                model_checkpoint=request.checkpoint,
                input_dir=request.input_dir,
                output_dir=request.output_dir,
                config_path=request.config,
                device=request.device,
            )
            
            return InferenceResponse(
                success=True,
                message="Inference completed successfully",
                metadata=result,
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Inference failed: {str(e)}"
            )
    
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "ok", "service": "flambient-fusion"}

elif HAS_FLASK:
    # Flask implementation
    app = Flask(__name__)
    
    @app.route("/infer-folder", methods=["POST"])
    def infer_folder():
        """
        Run inference on a folder.
        
        Request body (JSON):
        {
            "input_dir": "/path/to/input",
            "output_dir": "/path/to/output",
            "checkpoint": "/path/to/checkpoint.pt",
            "config": "/path/to/config.yaml",  # optional
            "device": "cuda"  # optional
        }
        """
        try:
            data = request.get_json()
            
            if not data:
                return jsonify({"success": False, "message": "No JSON data provided"}), 400
            
            required_fields = ["input_dir", "output_dir", "checkpoint"]
            for field in required_fields:
                if field not in data:
                    return jsonify({"success": False, "message": f"Missing field: {field}"}), 400
            
            result = run_inference(
                model_checkpoint=data["checkpoint"],
                input_dir=data["input_dir"],
                output_dir=data["output_dir"],
                config_path=data.get("config"),
                device=data.get("device"),
            )
            
            return jsonify({
                "success": True,
                "message": "Inference completed successfully",
                "metadata": result,
            })
        except Exception as e:
            return jsonify({
                "success": False,
                "message": f"Inference failed: {str(e)}"
            }), 500
    
    @app.route("/health", methods=["GET"])
    def health():
        """Health check endpoint."""
        return jsonify({"status": "ok", "service": "flambient-fusion"})


if __name__ == "__main__":
    # Run the app
    if HAS_FASTAPI:
        import uvicorn
        print("Starting FastAPI server...")
        print("API documentation available at: http://localhost:8000/docs")
        uvicorn.run(app, host="0.0.0.0", port=8000)
    elif HAS_FLASK:
        print("Starting Flask server...")
        app.run(host="0.0.0.0", port=8000, debug=True)

