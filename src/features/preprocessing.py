
import pandas as pd
import numpy as np
from typing import Optional, List

class DataPipeline:
    """
    Enterprise Data Engineering Pipeline.
    
    This class orchestrates the Extract-Transform-Load (ETL) logic, ensuring
    raw ERP dumps are sanitized, standardized, and enriched with time-series 
    features before entering the modeling layer.
    
    Attributes:
        raw (pd.DataFrame): The immutable raw dataset.
        processed (pd.DataFrame): The transformed dataset ready for ML.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the pipeline with raw data.
        
        Args:
            df (pd.DataFrame): Raw input dataframe from ERP/CSV source.
        """
        self.raw = df.copy()
        self.processed: Optional[pd.DataFrame] = None
        
    def clean(self) -> 'DataPipeline':
        """
        Executes data sanitization protocols.
        
        Steps:
        1. Type enforcement (Dates, Strings).
        2. Schema normalization (Renaming columns).
        3. Outlier clipping (99th percentile cap).
        4. Logical constraints (No negative inventory).
        5. Missing value imputation (Zero fill for sparse demand).
        
        Returns:
            self: For method chaining.
        """
        df = self.raw.copy()
        
        # 1. Standardize Dates
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        # 2. Schema Normalization
        rename_map = {
            "store_id": "store", 
            "product_id": "product",
            "qty_sold": "demand",
            "unit_price": "price",
            "promo_flag": "is_promo"
        }
        df = df.rename(columns=rename_map)
        
        # 3. Standardize Categoricals
        for col in ['store', 'product']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.upper().str.strip()
        
        # 4. Outlier Handling (Cap at 5x the 99th percentile to catch artifacts)
        if 'demand' in df.columns and 'product' in df.columns:
            p99 = df.groupby('product')['demand'].transform(lambda x: x.quantile(0.99))
            p99 = p99.fillna(df['demand'].max()) # Fallback for single-record groups
            df['demand'] = np.where(df['demand'] > p99 * 5, p99, df['demand'])
        
        # 5. Logic Constraints (Physical Physics)
        if 'inventory_on_hand' in df.columns:
            df['inventory_on_hand'] = df['inventory_on_hand'].clip(lower=0)
        
        # 6. Imputation Strategy
        if 'demand' in df.columns:
            df['demand'] = df['demand'].fillna(0)
            
        if 'price' in df.columns and 'product' in df.columns:
            # Forward fill price (last known price), then backward fill
            df['price'] = df.groupby('product')['price'].ffill().bfill().fillna(0)
            
        if 'is_promo' in df.columns:
            df['is_promo'] = df['is_promo'].fillna(0)
            
        if 'lead_time_days' in df.columns:
            df['lead_time_days'] = df['lead_time_days'].fillna(3) # Conservative default

        # 7. Index Sorting (Critical for Time-Series Lags)
        if set(['store', 'product', 'date']).issubset(df.columns):
            df = df.sort_values(['store', 'product', 'date'])
        
        self.processed = df
        return self

    def engineer_features(self) -> 'DataPipeline':
        """
        Generates Machine Learning features from temporal signals.
        
        Features Created:
        - Calendar: Month, Quarter.
        - Lags: 1-week (Autoregression), 12-week (Quarterly), 52-week (Seasonal).
        - Rolling: 4-week mean (Trend), 12-week mean.
        - Interactions: Economic Pain Index (Price * Interest Rate).
        
        Returns:
            self: For method chaining.
        """
        if self.processed is None:
            self.clean()
            
        df = self.processed.copy()
        
        required_cols = ['store', 'product', 'demand', 'date']
        if not set(required_cols).issubset(df.columns):
            return self
        
        # 1. Calendar Features
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        
        # 2. Lag Features (Looking backward)
        g = df.groupby(['store', 'product'])['demand']
        df['lag_1'] = g.shift(1)   # Immediate prior context
        df['lag_4'] = g.shift(4)   # Monthly context
        df['lag_12'] = g.shift(12) # Quarterly context
        df['lag_52'] = g.shift(52) # Yearly Seasonality (Crucial for retail)
        
        # 3. Rolling Statistics (Smoothing)
        # Using transform to maintain original shape
        df['roll_mean_4'] = g.transform(lambda x: x.rolling(4, min_periods=1).mean()).fillna(0)
        df['roll_mean_12'] = g.transform(lambda x: x.rolling(12, min_periods=1).mean()).fillna(0)
        df['roll_std_4'] = g.transform(lambda x: x.rolling(4, min_periods=1).std()).fillna(0)
        
        # 4. Inventory Coverage Ratio
        if 'inventory_on_hand' in df.columns:
            # Avoid division by zero
            df['inv_cover_ratio'] = df['inventory_on_hand'] / (df['roll_mean_4'] + 1)
        else:
            df['inv_cover_ratio'] = 0 
        
        # 5. Macro-Economic Interaction Features
        if 'price' in df.columns and 'rba_rate' in df.columns:
            # Proxy for "Cost of Living" pressure on specific items
            df['econ_pain_index'] = df['price'] * df['rba_rate']
        else:
            df['econ_pain_index'] = 0
        
        # Cleanup: Handle NaNs generated by shifting
        # We fill long-range lags with 0 to preserve recent data, but drop rows missing immediate history
        df['lag_12'] = df['lag_12'].fillna(0)
        df['lag_52'] = df['lag_52'].fillna(0)
        
        # Strict drop for immediate lags to ensure model stability
        df = df.dropna(subset=['lag_1', 'lag_4']).reset_index(drop=True)
        
        self.processed = df
        return self

    def get_data(self) -> pd.DataFrame:
        """
        Retrieves the fully processed feature store.
        
        Returns:
            pd.DataFrame: The engineered dataset.
        """
        if self.processed is None:
            self.clean().engineer_features()
        return self.processed