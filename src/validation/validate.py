
import pandas as pd
import logging
from typing import Tuple, List, Union, Set
from pathlib import Path

# Configure module-level logger
logger = logging.getLogger(__name__)

def load_and_validate_demand_csv(path: Union[str, Path]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Loads a demand CSV file and enforces strict schema and data integrity rules.

    This function serves as a 'Quality Gate' for data ingestion. It ensures that
    downstream models do not crash due to missing columns or invalid data types.

    Validation Rules:
    1. **Schema Compliance:** Checks for presence of critical columns (date, store, etc.).
    2. **Type Integrity:** Validates that the 'date' column can be parsed to datetime.
    3. **Logic Constraints:** Checks for negative demand values (physically impossible).

    Args:
        path (Union[str, Path]): File system path to the CSV file.

    Returns:
        Tuple[pd.DataFrame, List[str]]: 
            - DataFrame: The loaded data (empty if critical failure).
            - List[str]: A list of error messages describing validation failures.
                         Returns an empty list [] if validation passes.
    """
    # Define the contract for the expected data schema
    # These columns are mandatory for the downstream forecasting models to function
    REQUIRED_COLUMNS: Set[str] = {
        'date', 'store', 'department', 'demand', 'price', 'is_promo'
    }
    
    errors: List[str] = []
    
    try:
        # 1. IO Operation: Attempt to load the file
        df = pd.read_csv(path)
        
        # 2. Schema Validation
        # Ensure all required columns exist in the dataset
        if not REQUIRED_COLUMNS.issubset(df.columns):
            missing = REQUIRED_COLUMNS - set(df.columns)
            msg = f"Schema Error: Missing required columns: {missing}"
            logger.error(msg)
            # Immediate return as we cannot proceed without schema compliance
            return pd.DataFrame(), [msg]
        
        # 3. Type Coercion (Temporal)
        # Ensure the time-series index is valid
        try:
            df['date'] = pd.to_datetime(df['date'])
        except Exception:
            msg = "Type Error: Unable to parse 'date' column to datetime objects."
            logger.error(msg)
            errors.append(msg)
            return pd.DataFrame(), errors
        
        # 4. Logical Validation (Business Rules)
        # Check for negative demand, which indicates corrupted data (e.g., return errors)
        if (df['demand'] < 0).any():
            invalid_count = (df['demand'] < 0).sum()
            msg = f"Data Integrity Error: Found {invalid_count} records with negative demand."
            logger.warning(msg)
            errors.append(msg)
            
        # Log success if clean
        if not errors:
            logger.info(f"Validation passed successfully for: {path}")
            
        return df, errors

    except FileNotFoundError:
        msg = f"IO Error: File not found at {path}"
        logger.error(msg)
        return pd.DataFrame(), [msg]
        
    except Exception as e:
        # Catch-all for unexpected issues (e.g., memory errors, corrupted files)
        msg = f"Critical Validation Failure: {str(e)}"
        logger.exception(msg)
        return pd.DataFrame(), [msg]