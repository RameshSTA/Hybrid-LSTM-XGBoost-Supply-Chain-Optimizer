
"""
This module serves as the primary entry point for the TensorTwin MLOps pipeline.
It provides a unified command-line interface to orchestrate the various stages
of the machine learning lifecycle, including data simulation, ETL processing,
and batch inference.

Usage:
    python main.py <command> [options]

Available Commands:
    ingest  : Generates synthetic enterprise data (Titan Engine).
    etl     : Executes the cleaning and feature engineering pipeline.
    batch   : Runs the nightly batch inference job.
    all     : Executes the full end-to-end pipeline (Ingest -> ETL -> Batch).
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# --- RUNTIME CONFIGURATION ---
# Fix for OpenMP runtime conflicts on macOS (Apple Silicon M1/M2/M3).
# Prevents library crashes when using XGBoost/PyTorch.
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'

# Ensure the Python interpreter can locate the 'src' module
sys.path.append(str(Path(__file__).resolve().parent))

# --- MODULE IMPORTS ---
from src.data_gen import generate_australian_big_data
from src.pipeline.etl import run_etl_pipeline
from src.pipeline.batch import run_batch_inference

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main() -> None:
    """
    Main CLI Execution Logic.
    
    Parses command-line arguments and dispatches control to the appropriate
    pipeline module.
    """
    parser = argparse.ArgumentParser(
        description="TensorTwin AI | Enterprise MLOps Pipeline Orchestrator"
    )
    subparsers = parser.add_subparsers(dest="command", help="Pipeline Stage to Execute")
    
    # --- COMMAND DEFINITIONS ---
    
    # 1. Ingestion Command
    subparsers.add_parser(
        "ingest", 
        help="Generate Raw Data (~1M Rows) via Titan Simulation Engine"
    )
    
    # 2. ETL Command
    subparsers.add_parser(
        "etl", 
        help="Run Cleaning, Imputation, and Feature Engineering protocols"
    )
    
    # 3. Batch Inference Command
    batch_parser = subparsers.add_parser(
        "batch", 
        help="Execute Nightly Batch Inference Job"
    )
    batch_parser.add_argument(
        "--limit", 
        type=int, 
        default=None, 
        help="Limit execution to N SKUs (useful for testing)"
    )
    batch_parser.add_argument(
        "--horizon", 
        type=int, 
        default=12, 
        help="Forecast horizon in weeks (default: 12)"
    )
    
    # 4. End-to-End Command
    all_parser = subparsers.add_parser(
        "all", 
        help="Run the complete pipeline: Ingest -> ETL -> Batch"
    )
    all_parser.add_argument(
        "--limit", 
        type=int, 
        default=5, 
        help="Limit SKUs during the batch inference stage"
    )

    # Parse arguments
    args = parser.parse_args()
    
    # --- ORCHESTRATION LOGIC ---
    
    if args.command == "ingest":
        logger.info("Starting Data Ingestion (Titan Engine)...")
        generate_australian_big_data()
        
    elif args.command == "etl":
        logger.info("Starting ETL Pipeline...")
        run_etl_pipeline()
        
    elif args.command == "batch":
        logger.info("Starting Batch Inference...")
        run_batch_inference(horizon=args.horizon, limit=args.limit)
        
    elif args.command == "all":
        logger.info("Initiating Full End-to-End Pipeline Execution...")
        
        logger.info("[1/3] Executing Ingestion Phase")
        generate_australian_big_data()
        
        logger.info("[2/3] Executing ETL Phase")
        run_etl_pipeline()
        
        logger.info("[3/3] Executing Batch Inference Phase")
        run_batch_inference(horizon=12, limit=args.limit)
        
        logger.info("End-to-End Pipeline Completed Successfully.")
        
    else:
        # If no command provided, print help
        parser.print_help()

if __name__ == "__main__":
    main()