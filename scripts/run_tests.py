#!/usr/bin/env python
"""
Test runner script for the forecasting pipeline project
Can be used with TestSprite or run standalone
"""

import sys
import subprocess
import os


def run_tests():
    """Run the test suite"""
    print("=" * 60)
    print("Running Test Suite for Forecasting Pipeline")
    print("=" * 60)
    print()
    
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Run pytest with coverage
    cmd = [
        sys.executable, "-m", "pytest",
        "tests/",
        "-v",
        "--cov=.",
        "--cov-report=term-missing",
        "--cov-report=html",
        "--tb=short"
    ]
    
    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1


if __name__ == "__main__":
    exit_code = run_tests()
    sys.exit(exit_code)

