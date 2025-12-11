
import numpy as np
import pytest
import sys
from pathlib import Path

# Adjust path to locate 'src' module for imports
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import calculate_wmape, calculate_bias

def test_wmape_perfect_match():
    """
    Validates that WMAPE returns 0.0 when predictions exactly match actuals.
    This serves as a sanity check for the metric's lower bound.
    """
    actuals = np.array([10, 20, 30])
    preds = np.array([10, 20, 30])
    assert calculate_wmape(actuals, preds) == 0.0

def test_wmape_logic():
    """
    Tests the mathematical correctness of the WMAPE calculation logic.
    
    Scenario:
    - Actuals: [100, 100] (Total Volume = 200)
    - Preds:   [110, 90]  (Errors: +10, -10 -> Absolute Errors: 10, 10 -> Total Abs Error = 20)
    - Expected WMAPE: 20 / 200 = 0.1
    """
    actuals = np.array([100, 100])
    preds = np.array([110, 90])
    # Use approximate comparison for floating point arithmetic
    assert abs(calculate_wmape(actuals, preds) - 0.1) < 0.0001

def test_bias_logic():
    """
    Tests the Bias (Tracking Signal) calculation logic.
    
    Scenario:
    - Actuals: [100, 100]
    - Preds:   [110, 90]
    - Errors:  +10 (Over), -10 (Under)
    - Net Error: 0
    - Expected Bias: 0.0 (Perfectly balanced forecast)
    """
    actuals = np.array([100, 100])
    preds = np.array([110, 90])
    assert calculate_bias(actuals, preds) == 0.0