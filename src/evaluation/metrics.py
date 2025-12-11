
import numpy as np
from typing import Union, Sequence

def calculate_wmape(actuals: Union[np.ndarray, Sequence], preds: Union[np.ndarray, Sequence]) -> float:
    """
    Calculates the Weighted Mean Absolute Percentage Error (WMAPE).

    WMAPE is a volume-weighted error metric often preferred in supply chain and 
    demand forecasting. Unlike standard MAPE, it handles zero-demand periods 
    gracefully and prevents low-volume items from skewing the overall error rate.

    Formula:
        WMAPE = Σ(|Actuals - Forecast|) / Σ(Actuals)

    Args:
        actuals (Union[np.ndarray, Sequence]): Ground truth values (actual demand).
        preds (Union[np.ndarray, Sequence]): Predicted values (forecast demand).

    Returns:
        float: The calculated WMAPE score. Returns 0.0 if the sum of actuals is 0 
               to avoid division by zero errors.
    """
    total = np.sum(actuals)
    if total == 0:
        return 0.0
    
    # Calculate the sum of absolute errors divided by total volume
    return np.sum(np.abs(np.array(actuals) - np.array(preds))) / total

def calculate_bias(actuals: Union[np.ndarray, Sequence], preds: Union[np.ndarray, Sequence]) -> float:
    """
    Calculates the Forecast Bias (Tracking Signal).

    This metric indicates the tendency of the forecast to be consistently higher 
    or lower than actual demand.
    - Positive Bias (> 0): Consistently Over-forecasting (Risk: Excess Inventory).
    - Negative Bias (< 0): Consistently Under-forecasting (Risk: Stockouts).

    Formula:
        Bias = Σ(Forecast - Actuals) / Σ(Actuals)

    Args:
        actuals (Union[np.ndarray, Sequence]): Ground truth values.
        preds (Union[np.ndarray, Sequence]): Predicted values.

    Returns:
        float: The bias score. 0.0 indicates a perfectly unbiased model.
    """
    total = np.sum(actuals)
    if total == 0:
        return 0.0
        
    # Calculate aggregate deviation relative to total volume
    return np.sum(np.array(preds) - np.array(actuals)) / total

def calculate_r2(actuals: Union[np.ndarray, Sequence], preds: Union[np.ndarray, Sequence]) -> float:
    """
    Calculates the Coefficient of Determination (R-squared).

    Measures the proportion of variance in the dependent variable (demand) 
    that is predictable from the independent variable (forecast).

    Formula:
        R² = 1 - (SS_res / SS_tot)
        Where:
        - SS_res = Sum of Squared Residuals
        - SS_tot = Total Sum of Squares

    Args:
        actuals (Union[np.ndarray, Sequence]): Ground truth values.
        preds (Union[np.ndarray, Sequence]): Predicted values.

    Returns:
        float: R² score. 
               1.0 indicates perfect prediction.
               0.0 indicates the model performs no better than predicting the mean.
               < 0.0 indicates the model performs worse than a simple horizontal line.
    """
    # Ensure inputs are numpy arrays for vectorized operations
    actuals_arr = np.array(actuals)
    preds_arr = np.array(preds)
    
    ss_res = np.sum((actuals_arr - preds_arr) ** 2)
    ss_tot = np.sum((actuals_arr - np.mean(actuals_arr)) ** 2)
    
    # Avoid division by zero if variance is zero
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0