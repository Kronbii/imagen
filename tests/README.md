# Test Suite for Flambient Fusion Model

This directory contains comprehensive unit tests for all components of the Flambient Fusion Model system.

## Running Tests

### Install Test Dependencies

```bash
pip install pytest pytest-cov
```

### Run All Tests

```bash
# From project root
pytest tests/

# With coverage report
pytest tests/ --cov=. --cov-report=html
```

### Run Specific Test Files

```bash
# Test model components
pytest tests/test_model.py -v

# Test loss functions
pytest tests/test_losses.py -v

# Test dataset loading
pytest tests/test_dataset.py -v

# Test inference
pytest tests/test_inference.py -v

# Test utilities
pytest tests/test_utils.py -v
```

### Run Specific Test Classes

```bash
# Test only model forward passes
pytest tests/test_model.py::TestFlambientFusionModel -v

# Test only perceptual loss
pytest tests/test_losses.py::TestPerceptualLoss -v
```

### Run with Output

```bash
# Show print statements
pytest tests/ -v -s

# Show local variables on failure
pytest tests/ -v -l
```

## Test Organization

### `conftest.py`
- Shared pytest fixtures
- Common test data generators
- Device configuration

### `test_model.py`
Tests for model architecture:
- `TestAmbientEncoder` - Ambient encoder forward pass
- `TestFlashEncoder` - Flash encoder forward pass
- `TestFusionBottleneck` - Fusion module
- `TestUNetDecoder` - Decoder forward pass
- `TestHDRNetToneMapper` - Tone mapping head
- `TestFlambientFusionModel` - Complete model integration

### `test_losses.py`
Tests for loss functions:
- `TestPerceptualLoss` - VGG perceptual loss
- `TestWindowWeightedLoss` - Window-weighted loss
- `TestShadowLoss` - Shadow loss
- `TestGradientLoss` - Gradient/edge loss
- `TestSSIMLoss` - SSIM loss
- `TestColorStatisticsLoss` - Color statistics loss
- `TestCombinedLoss` - Combined loss aggregation

### `test_dataset.py`
Tests for dataset loading:
- `TestDataset` - Dataset initialization and loading
- `TestImageLoading` - Image file I/O

### `test_inference.py`
Tests for inference processor:
- `TestImageLoading` - Image loading in inference
- `TestFlambientInferenceProcessor` - Complete inference pipeline

### `test_utils.py`
Tests for utility functions:
- `TestWindowMasks` - Window mask extraction
- `TestShadowMasks` - Shadow mask extraction
- `TestDebugVisuals` - Visualization utilities

### `test_trainer.py`
Tests for training utilities:
- `TestPSNR` - PSNR metric computation
- `TestFlambientTrainer` - Trainer initialization and checkpointing

## Test Coverage Goals

- **Model Components**: 100% of forward passes tested
- **Loss Functions**: All loss components tested
- **Dataset**: Core loading functionality tested
- **Inference**: End-to-end inference pipeline tested
- **Utilities**: All utility functions tested

## Writing New Tests

### Test Structure

```python
class TestMyComponent:
    """Tests for MyComponent."""
    
    def test_initialization(self):
        """Test component can be initialized."""
        component = MyComponent()
        assert component is not None
    
    def test_forward_pass(self, fixture1, fixture2):
        """Test forward pass."""
        output = component.forward(fixture1, fixture2)
        assert output.shape == expected_shape
```

### Using Fixtures

Fixtures are defined in `conftest.py`:

```python
def test_my_function(device, batch_size, image_size):
    # Use fixtures
    x = torch.randn(batch_size, 3, *image_size, device=device)
    # ...
```

### Testing Edge Cases

Always test:
- Empty inputs
- Zero inputs
- Maximum size inputs
- Missing optional inputs
- Error conditions

## Continuous Integration

Tests should be run:
- Before committing code
- In CI/CD pipeline
- After major refactoring
- Before releases

## Known Issues

- Some tests may be slow on CPU (model forward passes)
- Tests requiring CUDA will be skipped if GPU unavailable
- File I/O tests use temporary directories (auto-cleaned)

## Debugging Failed Tests

1. Run with verbose output: `pytest tests/ -v -s`
2. Run single test: `pytest tests/test_model.py::TestModel::test_specific -v`
3. Use `pdb`: `pytest tests/ --pdb`
4. Check coverage: `pytest tests/ --cov=. --cov-report=term-missing`

