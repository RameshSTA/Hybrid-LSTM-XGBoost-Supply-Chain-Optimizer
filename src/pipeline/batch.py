
import pandas as pd
import numpy as np
import argparse
import time
import sys
import logging
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Optional, List, Dict, Any

# Ensure the Python interpreter can locate the 'src' package
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.forecasting.ensemble import HybridEnsemble

# Configure module-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_batch_inference(horizon: int = 12, limit: Optional[int] = None) -> None:
    """
    Executes the Enterprise Batch Inference Job.
    
    This function orchestrates the end-to-end forecasting workflow for the 
    entire product catalog. It is designed to run on a schedule (e.g., nightly 
    via Airflow/Cron) to generate forward-looking demand plans.

    Workflow:
    1. LOAD: Ingests the 'Gold' standard dataset (Processed/Cleaned).
    2. SEGMENT: Partitions data into unique Store/SKU combinations.
    3. PREDICT: Instantiates and runs the Hybrid Ensemble model for each segment.
    4. WRITE: Serializes the results into a timestamped Forecast Manifest CSV.

    Args:
        horizon (int): The number of weeks to forecast into the future. Default is 12.
        limit (Optional[int]): If provided, limits execution to N SKUs for testing purposes.
    """
    # Define Infrastructure Paths
    root = Path(__file__).resolve().parents[2]
    data_path = root / "data" / "processed" / "demo_demand.csv"
    artifacts_dir = root / "artifacts" / "batch_output"
    
    logger.info("Initializing Nightly Batch Inference Job")
    logger.info(f"Configuration: Horizon={horizon} Weeks")
    
    # --- 1. DATA INGESTION ---
    if not data_path.exists():
        logger.critical(f"Data source not found at {data_path}")
        logger.info("Hint: Execute the ETL pipeline ('python src/pipeline/etl.py') first.")
        return

    logger.info("Loading Enterprise Dataset...")
    start_time = time.time()
    
    try:
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return

    # --- 2. SEGMENTATION STRATEGY ---
    # Identify unique time-series entities (Store + Product)
    segments = df[['store', 'product']].drop_duplicates().values
    total_segments = len(segments)
    
    # Apply limit for Dev/Test runs
    if limit:
        logger.warning(f"TEST MODE ACTIVE: Limiting execution to first {limit} of {total_segments} SKUs.")
        segments = segments[:limit]
    
    logger.info(f"Target Segments: {len(segments)} unique Store/SKU combinations.")
    
    # --- 3. INFERENCE LOOP ---
    results: List[Dict[str, Any]] = []
    failures: List[Tuple[str, str, str]] = []
    
    logger.info("Starting Hybrid Ensemble Inference Cluster...")
    
    # Iterate through segments with a progress bar for observability
    for store, product in tqdm(segments, unit="sku", ncols=100, desc="Processing"):
        try:
            # A. Filter Context Window
            # Isolate historical data for the specific entity
            sub = df[(df['store'] == store) & (df['product'] == product)].sort_values('date')
            
            # B. Data Sufficiency Check
            # Ensure enough history exists for the LSTM lookback window (52 weeks)
            if len(sub) < 52:
                failures.append((store, product, "Insufficient History (<52 wks)"))
                continue
                
            # C. Model Initialization & Training
            # Instantiate the Champion model with a 1-year lookback
            model = HybridEnsemble(lookback=52) 
            model.fit(sub)
            
            # D. Generate Future Forecast
            preds = model.predict(sub, horizon=horizon)
            
            # E. Structure Output Data
            # Map predictions to future dates for the manifest
            last_date = sub['date'].iloc[-1]
            future_dates = pd.date_range(last_date, periods=horizon+1, freq='W-SUN')[1:]
            
            for d, p in zip(future_dates, preds):
                results.append({
                    "batch_run_id": datetime.now().strftime("%Y%m%d"),
                    "store_id": store,
                    "sku_id": product,
                    "forecast_date": d.date(),
                    "qty_forecast": round(max(0, p), 2), # Apply ReLU (non-negative)
                    "model_version": "v3.0-Hybrid"
                })
                
        except Exception as e:
            # Catch segment-level failures to prevent job abort
            failures.append((store, product, str(e)))

    # --- 4. ARTIFACT SERIALIZATION ---
    duration = time.time() - start_time
    
    logger.info("--- BATCH JOB SUMMARY ---")
    logger.info(f"Duration:   {duration:.2f} seconds")
    logger.info(f"Successful: {len(segments) - len(failures)}")
    logger.info(f"Failed:     {len(failures)}")
    
    # Save Manifest if predictions exist
    if results:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        filename = f"forecast_manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        out_path = artifacts_dir / filename
        
        pd.DataFrame(results).to_csv(out_path, index=False)
        logger.info(f"Manifest saved successfully: {out_path}")
        logger.info(f"Total Predictions Generated: {len(results):,}")
    else:
        logger.error("Job completed but no predictions were generated.")

    # Error Reporting
    if failures:
        logger.warning("Error Report (First 5 failures):")
        for f in failures[:5]:
            logger.warning(f" - {f[0]}|{f[1]}: {f[2]}")

if __name__ == "__main__":
    # CLI Entry Point
    parser = argparse.ArgumentParser(description="Run TensorTwin Batch Inference")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of SKUs for testing")
    parser.add_argument("--horizon", type=int, default=12, help="Forecast horizon in weeks")
    args = parser.parse_args()
    
    run_batch_inference(limit=args.limit, horizon=args.horizon)