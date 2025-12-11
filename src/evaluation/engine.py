"""
Backtesting Engine

This module implements a rigorous time-series cross-validation engine designed
for auditing forecasting models. It simulates historical production environments
to evaluate model stability, accuracy, and bias before deployment.

Key Features:
- Rolling-Origin Cross-Validation: Respects temporal order to prevent data leakage.
- Multi-Metric Evaluation: Calculates WMAPE, RMSE, Bias, and R2.
- Baseline Benchmarking: Automatically compares advanced models against naive baselines.
"""

import pandas as pd
import numpy as np
import logging
from typing import Generator, Tuple, Dict, Any, List, Optional

# Local project imports
from src.evaluation.metrics import calculate_wmape, calculate_bias, calculate_r2
from src.forecasting.ensemble import HybridEnsemble

# Configure logger
logger = logging.getLogger(__name__)

class BacktestEngine:
    """
    Orchestrates time-series cross-validation for supply chain forecasting models.
    
    Attributes:
        df (pd.DataFrame): The source dataset containing historical demand, 
                           sorted chronologically.
    """

    def __init__(self, df: pd.DataFrame):
        """
        Initializes the engine with the historical dataset.

        Args:
            df (pd.DataFrame): Input data. Must contain 'date', 'store', 
                               'product', and 'demand' columns.
        """
        # Ensure data is sorted by date to prevent look-ahead bias
        self.df = df.sort_values('date').copy()

    def run_cv(
        self, 
        store: str, 
        product: str, 
        splits: int = 3, 
        horizon: int = 12, 
        lookback: int = 52
    ) -> Generator[Tuple[float, Optional[pd.DataFrame], Optional[pd.DataFrame]], None, None]:
        """
        Executes a Rolling-Origin Cross-Validation (ROCV) protocol.

        This generator incrementally yields progress to allow UI updates (e.g., Streamlit progress bars),
        before finally yielding the aggregated performance metrics.

        Args:
            store (str): Target store identifier.
            product (str): Target product/SKU identifier.
            splits (int): Number of historical windows to test (folds).
            horizon (int): Forecast horizon in weeks (e.g., 12 weeks).
            lookback (int): Context window size for the model (e.g., 52 weeks).

        Yields:
            Tuple[float, pd.DataFrame, pd.DataFrame]:
                - Progress (float): 0.0 to 1.0 indicating completion status.
                - Metrics (pd.DataFrame): Aggregated error metrics (only yielded at the end).
                - Raw Data (pd.DataFrame): Detailed predictions vs actuals (only yielded at the end).
        """
        # 1. Filter Data for specific segment
        sub_df = self.df[
            (self.df['store'] == store) & 
            (self.df['product'] == product)
        ].copy()
        
        total_len = len(sub_df)
        
        # 2. Feasibility Check: Ensure enough data points exist for at least one fold
        min_required = lookback + horizon + (splits * horizon)
        if total_len < 60:  # Hard floor for stability
            logger.warning(f"Insufficient data for {store}|{product}. Rows: {total_len}, Required: 60+")
            return
        
        metrics_log: List[Dict[str, Any]] = []
        raw_predictions: Dict[str, List[float]] = {"Actuals": []}
        
        # 3. Cross-Validation Loop (Walking Backward)
        # We iterate backwards from the most recent data to create 'splits' number of folds
        for i in range(splits):
            # Calculate temporal cutoff
            cutoff_idx = total_len - (i + 1) * horizon
            
            # Define Train/Test split for this fold
            train_set = sub_df.iloc[:cutoff_idx]
            test_set = sub_df.iloc[cutoff_idx : cutoff_idx + horizon]
            actuals = test_set['demand'].values
            
            # Skip if test set is incomplete (e.g., end of data)
            if len(actuals) < horizon:
                continue

            # A. Model Training & Inference
            all_preds = {}
            try:
                # Initialize and train the Champion Model (Hybrid Ensemble)
                # We re-instantiate per fold to prevent state leakage
                model = HybridEnsemble(lookback=lookback)
                model.fit(train_set)
                all_preds = model.predict_components(train_set, horizon=horizon)
            except Exception as e:
                logger.error(f"Model training failed for fold {i+1}: {str(e)}")
                all_preds = {} # Fail gracefully
            
            # B. Baseline Generation (Naive Seasonal)
            # Uses value from 52 weeks ago, or mean if history is too short
            if len(train_set) > 52:
                base_preds = train_set.iloc[-52 : -52 + horizon]['demand'].values
            else:
                base_preds = np.full(horizon, train_set['demand'].mean())
            
            all_preds["Naive Baseline"] = base_preds
            
            # C. Performance Evaluation
            for model_name, preds in all_preds.items():
                # We exclude intermediate XGBoost component from final audit report 
                # (We only care about the Final Ensemble vs Baseline)
                if model_name == "XGBoost": 
                    continue
                
                # Calculate deterministic metrics
                metrics_log.append({
                    "Fold": f"Split-{i+1}", 
                    "Model": model_name,
                    "MAE": np.mean(np.abs(preds - actuals)), 
                    "RMSE": np.sqrt(np.mean((preds - actuals)**2)),
                    "WMAPE": calculate_wmape(actuals, preds), 
                    "Bias": calculate_bias(actuals, preds),
                    "R2": calculate_r2(actuals, preds)
                })
                
                # Accumulate raw data for visualization
                col_key = f"{model_name}_Preds"
                if col_key not in raw_predictions: 
                    raw_predictions[col_key] = []
                raw_predictions[col_key].extend(preds)
            
            raw_predictions["Actuals"].extend(actuals)
            
            # Yield progress for UI updates
            yield (i + 1) / splits, None, None
            
        # 4. Final Aggregation
        # Pad lists with NaN if lengths differ (rare edge case, but good for safety)
        max_len = len(raw_predictions["Actuals"])
        for key in raw_predictions:
            curr_len = len(raw_predictions[key])
            if curr_len < max_len:
                padding = [np.nan] * (max_len - curr_len)
                raw_predictions[key].extend(padding)
        
        # Yield final datasets
        yield 1.0, pd.DataFrame(metrics_log), pd.DataFrame(raw_predictions)