#!/usr/bin/env python3
"""
Test runner script for step-by-step testing.
Allows running tests one module at a time.
"""

import sys
import subprocess
from pathlib import Path

# Test modules in order
TEST_MODULES = [
    ("Model Components", "tests/test_model.py"),
    ("Loss Functions", "tests/test_losses.py"),
    ("Utility Functions", "tests/test_utils.py"),
    ("Dataset Loading", "tests/test_dataset.py"),
    ("Inference Processor", "tests/test_inference.py"),
    ("Training Utilities", "tests/test_trainer.py"),
]

def run_test_module(name, path):
    """Run a single test module."""
    print("\n" + "=" * 60)
    print(f"Testing: {name}")
    print(f"File: {path}")
    print("=" * 60 + "\n")
    
    result = subprocess.run(
        [sys.executable, "-m", "pytest", path, "-v", "--tb=short"],
        cwd=Path(__file__).parent.parent
    )
    
    return result.returncode == 0

def main():
    """Run all tests step by step."""
    print("Flambient Fusion Model - Test Suite")
    print("=" * 60)
    print("\nThis will run tests one module at a time.")
    print("Press Enter after each module to continue, or Ctrl+C to stop.\n")
    
    results = {}
    
    for name, path in TEST_MODULES:
        try:
            success = run_test_module(name, path)
            results[name] = success
            
            if not success:
                print(f"\n❌ {name} - FAILED")
                response = input("\nContinue to next test? (y/n): ")
                if response.lower() != 'y':
                    break
            else:
                print(f"\n✅ {name} - PASSED")
                input("\nPress Enter to continue to next test...")
        except KeyboardInterrupt:
            print("\n\nTest run interrupted by user.")
            break
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{name:30s} {status}")
    
    total = len(results)
    passed = sum(1 for s in results.values() if s)
    
    print(f"\nTotal: {total}, Passed: {passed}, Failed: {total - passed}")
    
    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test module(s) failed.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

