
"""
Synthetic Data Generation

This module serves as the "Synthetic Reality Engine" for the TensorTwin AI platform.
It generates high-fidelity, large-scale supply chain datasets tailored to the
Australian market context.

Key Simulation Components:
1.  Network Topology: Simulates a realistic network of Stores, Distribution Centers (DCs),
    and products across Australian states (NSW, VIC, QLD, WA, SA, TAS).
2.  Macro-Economic Factors: Injects external signals like RBA Cash Rates and Fuel Prices
    to model economic drag and logistics cost volatility.
3.  Demand Physics: Models consumer demand using seasonality (sine waves), price elasticity,
    promotional lift, and stochastic noise.
4.  Logistics Constraints: Simulates geospatial lead times (e.g., longer lead times for Perth)
    and inventory positioning.
5.  Data Entropy: Deliberately injects data quality issues (nulls, outliers, negative inventory)
    to stress-test downstream ETL pipelines.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import sys

def generate_australian_big_data(n_weeks: int = 260) -> None:
    """
    Generates a synthetic enterprise dataset for supply chain modeling.

    This function simulates approximately 5 years (default) of transaction data, 
    creating a CSV file with ~1 million rows. It covers the full lifecycle 
    from macro-economic triggers to store-level sales and inventory positions.

    Args:
        n_weeks (int): The duration of the simulation in weeks. 
                       Default is 260 weeks (approx. 5 years).

    Returns:
        None: The function saves the generated dataset to 'data/raw/raw_supply_chain_dump.csv'.
    """
    print(f"[INFO] Initializing 'Titan' Simulation Engine (Target: ~1M Rows)...")
    
    # Set seed for reproducibility of simulation scenarios
    np.random.seed(42)
    
    # --- 1. MASTER DATA (The Topology) ---
    # Define the physical supply chain network structure
    # Simulates a realistic Australian retail footprint across major cities
    stores_master = pd.DataFrame({
        'store_id': [
            'SYD_CBD', 'SYD_Parramatta', 'SYD_Bondi', 'SYD_Penrith', # NSW Region
            'MEL_Chadstone', 'MEL_CBD', 'MEL_Epping',               # VIC Region
            'BNE_Chermside', 'BNE_CBD',                             # QLD Region
            'PER_Cannington',                                       # WA Region (Long lead time)
            'ADL_Rundle',                                           # SA Region
            'HOB_SandyBay'                                          # TAS Region
        ],
        'state': ['NSW']*4 + ['VIC']*3 + ['QLD']*2 + ['WA', 'SA', 'TAS'],
        'type': ['Flagship', 'Metro', 'Metro', 'Regional', 'Flagship', 'Metro', 
                 'Regional', 'Flagship', 'Metro', 'Flagship', 'Metro', 'Regional'],
        # Mapping stores to their upstream Distribution Centers (DCs)
        'dc_hub': ['SYD_DC']*4 + ['MEL_DC']*3 + ['BNE_DC']*2 + ['PER_DC', 'ADL_DC', 'MEL_DC']
    })
    
    # Define Product Hierarchy
    # Simulating a "High Mix" environment with varying price points and volatility
    n_products = 50
    products_master = pd.DataFrame({
        'product_id': [f'SKU_{i:04d}' for i in range(n_products)],
        'category': np.random.choice(['Electronics', 'Home', 'FMCG', 'Fashion'], n_products),
        'base_price': np.random.uniform(20, 500, n_products),
        'volatility': np.random.uniform(0.1, 0.5, n_products) # Coefficient of Variation (Risk)
    })
    
    # --- 2. TIME DIMENSION ---
    # Create the temporal backbone of the dataset
    dates = pd.date_range(end='2025-03-01', periods=n_weeks, freq='W-SUN')
    
    print("   > Building Data Skeleton (Cartesian Product)...")
    # Cartesian Product: Date x Store x Product
    # This creates a row for every product, in every store, for every week
    idx = pd.MultiIndex.from_product(
        [dates, stores_master['store_id'], products_master['product_id']], 
        names=['date', 'store_id', 'product_id']
    )
    df = pd.DataFrame(index=idx).reset_index()
    
    # Denormalize: Merge Master Data attributes onto the transaction table
    df = df.merge(stores_master, on='store_id')
    df = df.merge(products_master, on='product_id')
    
    n_rows = len(df)
    print(f"   > Skeleton Created: {n_rows:,} rows.")

    # --- 3. MACRO-ECONOMIC FEATURES ---
    print("   > Injecting Australian Macro-Economics (RBA, BOM)...")
    
    # A. Seasonality Modeling
    # We use a Cosine wave tailored to Australian Summer (Dec-Feb peaks)
    # Week 52 = December (Peak), Week 26 = July (Trough)
    df['week_num'] = df['date'].dt.isocalendar().week.astype(int)
    df['seasonality'] = np.cos(2 * np.pi * (df['week_num'] - 52) / 52) 
    
    # B. RBA Cash Rate Simulation (Economic Drag)
    # Simulates the historic low rates during COVID (2020-21) and the rapid hike cycle in 2023+
    conditions = [
        df['date'].dt.year <= 2021,
        df['date'].dt.year == 2022,
        df['date'].dt.year >= 2023
    ]
    choices = [0.10, 2.50, 4.35]
    df['rba_rate'] = np.select(conditions, choices)
    
    # C. Fuel Price Index (AUD/L)
    # Models logistics cost inflation over time using a random walk with drift
    fuel_trend = np.linspace(1.40, 2.20, n_rows) 
    df['fuel_price'] = fuel_trend + np.random.normal(0, 0.1, n_rows)

    # --- 4. TRANSACTION SIMULATION (Vectorized Physics) ---
    print("   > Simulating Supply Chain Telemetry...")
    
    # A. Price Dynamics (Inflation + Promo)
    # Simulate 4% annual inflation
    time_factor = (df['date'].dt.year - 2020) * 0.04 
    df['unit_price'] = df['base_price'] * (1 + time_factor) * np.random.uniform(0.95, 1.05, n_rows)
    
    # B. Promotional Logic (Discrete Event Generation)
    # Higher probability of promo events during key retail periods:
    # Nov (Click Frenzy), Dec (Boxing Day), Jun (EOFY)
    df['is_promo'] = 0
    is_nov = df['date'].dt.month == 11
    is_dec = df['date'].dt.month == 12
    is_jun = df['date'].dt.month == 6
    
    # Weighted probability injection
    prob_promo = 0.05 + (is_nov * 0.15) + (is_dec * 0.20) + (is_jun * 0.10)
    random_draw = np.random.random(n_rows)
    df.loc[random_draw < prob_promo, 'is_promo'] = 1
    
    # Apply Discount Impact (15% off during promos)
    df.loc[df['is_promo'] == 1, 'unit_price'] *= 0.85
    
    # C. Demand Generation (The Core Physics Equation)
    # Demand = Base * Seasonality * (1 - Price_Elast) * Promo_Lift * (1 - RBA_Drag)
    
    # Economic Sensitivity: Discretionary items (Electronics) hurt more by high rates than Staples (FMCG)
    econ_sensitivity = np.where(df['category'] == 'Electronics', 0.05, 0.01)
    econ_drag = 1.0 - (df['rba_rate'] * econ_sensitivity)
    
    # Promo Uplift Factor
    promo_lift = np.where(df['is_promo'] == 1, 1.8, 1.0) # 80% volume uplift on promo
    
    base_demand = 100 # Normalized base unit velocity
    noise = np.random.normal(1, df['volatility'], n_rows)
    
    # Calculate final demand
    df['qty_sold'] = (
        base_demand * (1 + df['seasonality'] * 0.3) * econ_drag * promo_lift * noise
    ).astype(int)
    
    # Rectified Linear Unit (ReLU) logic: Demand cannot be negative
    df['qty_sold'] = np.maximum(0, df['qty_sold'])

    # --- 5. LOGISTICS TELEMETRY ---
    # A. Lead Time Variability (Geospatial Constraints)
    # Simulates the "Tyranny of Distance": Perth takes significantly longer than Sydney
    base_lt = np.where(df['dc_hub'] == 'PER_DC', 14, 3) 
    lt_noise = np.random.randint(-2, 5, n_rows) # Stochastic delay factor
    df['lead_time_days'] = np.maximum(1, base_lt + lt_noise)
    
    # B. Inventory Position Simulation
    # Simplified proxy: Inventory is roughly demand * lead time * safety buffer
    df['inventory_on_hand'] = (
        df['qty_sold'] * (df['lead_time_days']/7) * np.random.uniform(1.0, 3.0)
    ).astype(int)
    
    # C. Stockout Flag (Ground Truth for Classification Models)
    df['stockout_flag'] = (df['inventory_on_hand'] < df['qty_sold']).astype(int)
    
    # --- 6. ENTROPY INJECTION (Chaos Engineering) ---
    print("   > Injecting 'Enterprise Mess' (Nulls, Outliers)...")
    
    # A. Missing Values (Simulating Sensor Failure)
    mask_null = np.random.random(n_rows) < 0.02 # 2% random dropouts
    df.loc[mask_null, 'qty_sold'] = np.nan
    
    # B. Outliers (Simulating System Glitches/Fat Finger errors)
    mask_outlier = np.random.random(n_rows) < 0.001 # 0.1% extreme values
    df.loc[mask_outlier, 'qty_sold'] = 99999
    
    # C. Negative Inventory (Simulating Data Integrity Issues)
    mask_neg = np.random.random(n_rows) < 0.005
    df.loc[mask_neg, 'inventory_on_hand'] = -50

    # --- 7. CLEANUP & SERIALIZATION ---
    # Select columns to match the schema of a typical raw ERP dump
    cols = [
        'date', 'store_id', 'product_id', 'category', 'state', 'type', 'dc_hub',
        'qty_sold', 'unit_price', 'is_promo', 
        'inventory_on_hand', 'lead_time_days', 
        'rba_rate', 'fuel_price'
    ]
    final_df = df[cols]
    
    # Define output paths
    out_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "raw_supply_chain_dump.csv"
    
    # Save to CSV
    final_df.to_csv(out_path, index=False)
    
    print(f"[SUCCESS] Data Generation Complete. Generated {len(final_df):,} rows.")
    print(f"   > Saved to: {out_path}")
    print(f"   > Size: ~{out_path.stat().st_size / (1024*1024):.2f} MB")

if __name__ == "__main__":
    generate_australian_big_data()