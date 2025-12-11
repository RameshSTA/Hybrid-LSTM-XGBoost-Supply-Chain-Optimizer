
import pandas as pd
import sys
import logging
from pathlib import Path

# Ensure the Python interpreter can locate the 'src' package
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.features.preprocessing import DataPipeline

# Configure module-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_etl_pipeline() -> None:
    """
    Executes the Enterprise ETL (Extract, Transform, Load) Orchestrator.

    This function manages the data lifecycle from raw ingestion to the creation
    of a 'Gold Standard' analytical dataset. It ensures that downstream models
    consume only clean, validated, and feature-engineered data.

    Workflow:
    1. EXTRACT: Ingests raw telemetry from the 'data/raw' directory.
    2. TRANSFORM: Applies the DataPipeline to sanitize inputs and engineer
       time-series features (Lags, Rolling Windows, Macro-Economics).
    3. LOAD: Serializes the processed dataset to 'data/processed' for modeling.
    """
    # Define Infrastructure Paths
    root = Path(__file__).resolve().parents[2]
    raw_path = root / "data" / "raw" / "raw_supply_chain_dump.csv"
    processed_path = root / "data" / "processed" / "demo_demand.csv"
    
    logger.info("ETL Job Initialized")
    logger.info(f"Source System: {raw_path.name}")
    
    # --- 1. EXTRACTION PHASE ---
    if not raw_path.exists():
        logger.critical(f"Source file not found at {raw_path}")
        logger.info("Hint: Run 'python src/data_gen.py' to simulate the ERP dump first.")
        return

    logger.info("Ingesting Raw Telemetry...")
    
    try:
        # Load raw data (optimize types for memory efficiency if needed)
        raw_df = pd.read_csv(raw_path) 
        logger.info(f"Ingestion Complete. Volume: {len(raw_df):,} records.")
    except Exception as e:
        logger.error(f"Ingestion Failed: {e}")
        return

    # --- 2. TRANSFORMATION PHASE ---
    logger.info("Starting Transformation Pipeline...")
    
    # Initialize the Feature Store Logic
    # The pipeline handles state management for cleaning and engineering
    pipeline = DataPipeline(raw_df)
    
    # Step A: Cleaning & Sanitization
    # Handles outliers, missing values, and schema enforcement
    logger.info("[Step 1/2] Sanitizing & Imputing...")
    pipeline.clean()
    
    # Step B: Feature Engineering 
    # Generates temporal features (lags) and macro-economic interactions
    logger.info("[Step 2/2] Engineering Time-Series Features...")
    pipeline.engineer_features()
    
    # Retrieve the final transformed dataframe
    clean_df = pipeline.get_data()
    
    # --- 3. LOADING PHASE ---
    logger.info(f"Saving Gold Dataset ({len(clean_df):,} rows)...")
    
    # Ensure output directory exists
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Serialization
    # Saving to CSV for transparency (Parquet recommended for larger volumes)
    clean_df.to_csv(processed_path, index=False)
    
    logger.info("ETL Job Complete")
    logger.info(f"Output Location: {processed_path}")
    logger.info(f"Schema Columns: {list(clean_df.columns)}")

if __name__ == "__main__":
    run_etl_pipeline()