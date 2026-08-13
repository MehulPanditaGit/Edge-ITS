import unittest
import sys
import os
from pathlib import Path

# Setup paths
root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "src"))

def main():
    print("=" * 65)
    print("           EDGE-ITS AUTOMATED FULL TEST SUITE RUNNER")
    print("=" * 65)
    
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(root_dir / "tests"), pattern="test_*.py")
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("=" * 65)
    if result.wasSuccessful():
        print("RESULT: ALL UNIT, SMOKE, AND INTEGRATION TESTS PASSED!")
        print("=" * 65)
        sys.exit(0)
    else:
        print(f"RESULT: TESTS FAILED ({len(result.failures)} Failures, {len(result.errors)} Errors).")
        print("=" * 65)
        sys.exit(1)

if __name__ == "__main__":
    main()