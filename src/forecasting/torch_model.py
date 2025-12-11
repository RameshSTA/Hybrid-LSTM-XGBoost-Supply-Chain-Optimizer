
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

class TensorLSTM(nn.Module):
    """
    Custom Long Short-Term Memory (LSTM) Architecture.
    
    Designed for multivariate time-series forecasting. It ingests a sequence
    of vectors (Demand + Covariates) and outputs the next step's demand.
    """
    def __init__(self, input_dim: int = 3, hidden_dim: int = 64, num_layers: int = 2, output_dim: int = 1):
        super().__init__()
        # Batch First ensures input shape is (Batch, Seq_Len, Features)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, input_dim)
        # out shape: (batch_size, seq_len, hidden_dim)
        out, _ = self.lstm(x)
        
        # We only care about the output of the *last* time step for many-to-one prediction
        last_step_out = out[:, -1, :] 
        return self.fc(last_step_out)

class TensorTwinForecaster:
    """
    Wrapper class for training and inference of the TensorLSTM model.
    Handles data scaling, tensor conversion, and recursive decoding.
    """
    def __init__(self, lookback: int = 52):
        self.lookback = lookback
        # Force CPU for compatibility across standard container environments
        self.device = torch.device("cpu") 
        
        self.model = TensorLSTM(input_dim=3).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        self.loss_fn = nn.MSELoss()
        
        # Registry for normalization statistics (Mean/Std)
        self.stats: Dict[str, np.ndarray] = {}

    def _prep_tensors(self, df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert DataFrame to standardized PyTorch tensors."""
        req = ['demand', 'price', 'is_promo']
        if not set(req).issubset(df.columns): 
            raise ValueError(f"LSTM requires columns: {req}")
        
        raw = df[req].values.astype(np.float32)
        
        # Z-Score Normalization (Critical for Neural Net convergence)
        self.stats['mean'] = raw.mean(axis=0)
        self.stats['std'] = raw.std(axis=0) + 1e-6 # Epsilon for stability
        scaled = (raw - self.stats['mean']) / self.stats['std']
        
        X, y = [], []
        # Create sliding windows
        for i in range(len(scaled) - self.lookback):
            X.append(scaled[i : i + self.lookback])
            y.append(scaled[i + self.lookback, 0]) # Target is 'demand' (index 0)
            
        return (
            torch.tensor(np.array(X), dtype=torch.float32).to(self.device),
            torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1).to(self.device)
        )

    def fit(self, df: pd.DataFrame, epochs: int = 30) -> None:
        """Train the LSTM model."""
        self.model.train()
        X, y = self._prep_tensors(df)
        
        if len(X) < 1: 
            return # Skip if data insufficient
            
        for _ in range(epochs):
            self.optimizer.zero_grad()
            out = self.model(X)
            loss = self.loss_fn(out, y)
            loss.backward()
            self.optimizer.step()

    def predict_recursive(self, df: pd.DataFrame, horizon: int = 12) -> List[float]:
        """
        Generate future forecasts using a recursive decoder strategy.
        
        The model predicts t+1, then uses that prediction as part of the input
        for t+2, and so on.
        """
        self.model.eval()
        
        # Prepare initial state
        raw = df[['demand', 'price', 'is_promo']].values.astype(np.float32)
        scaled = (raw - self.stats['mean']) / self.stats['std']
        
        # Get the last 'lookback' window to start prediction
        curr = torch.tensor(scaled[-self.lookback:], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        preds = []
        with torch.no_grad():
            for _ in range(horizon):
                # 1. Predict next standardized demand
                p_scaled = self.model(curr)
                
                # 2. Denormalize to get real units
                p_val = p_scaled.item() * self.stats['std'][0] + self.stats['mean'][0]
                preds.append(max(0, p_val)) # ReLU constraint (Demand cannot be negative)
                
                # 3. Update State Vector for next step
                # Assumption: Future Covariates (Price/Promo) stay constant (Naive approach)
                last_covars = curr[0, -1, 1:] 
                next_vec = torch.cat([p_scaled[0], last_covars]).unsqueeze(0).unsqueeze(0)
                
                # Append new prediction to the sliding window
                curr = torch.cat([curr[:, 1:, :], next_vec], dim=1)
                
        return preds