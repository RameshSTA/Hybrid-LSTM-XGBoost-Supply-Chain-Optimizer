
import numpy as np
import pandas as pd
from typing import List, Dict

def sweep_service_levels(
    p50: np.ndarray, 
    sigma: np.ndarray, 
    levels: List[float], 
    n_sims: int, 
    lead_time: int, 
    holding_cost: float, 
    stockout_cost: float
) -> pd.DataFrame:
    """
    Performs a Vectorized Monte Carlo Simulation to optimize Inventory Policies.
    
    This engine sweeps through various Target Service Levels (e.g., 90%, 95%, 99%)
    and calculates the Total Expected Cost for each, allowing planners to identify
    the 'Efficient Frontier' (Optimal trade-off point).

    The simulation models an (s, S) inventory policy under stochastic demand and
    deterministic lead times.

    Args:
        p50 (np.ndarray): Forecasted Mean Demand (vector over horizon).
        sigma (np.ndarray): Forecasted Standard Deviation (vector over horizon).
        levels (List[float]): Target Service Levels to test (e.g., [0.95, 0.99]).
        n_sims (int): Number of parallel futures to simulate (e.g., 5000).
        lead_time (int): Supply chain replenishment time in weeks.
        holding_cost (float): Cost to hold 1 unit for 1 period.
        stockout_cost (float): Penalty cost for missing 1 unit of demand.

    Returns:
        pd.DataFrame: Simulation results containing Cost and Policy Parameters (s, S).
    """
    results = []
    horizon = len(p50)
    
    # Initialize Random Number Generator with fixed seed for reproducibility
    # This ensures that 'A/B' tests of different policies use the same 'random' futures
    rng = np.random.default_rng(2025)
    
    # --- 1. GENERATE SYNTHETIC REALITIES ---
    # Create a tensor of shape (n_sims, horizon) representing parallel futures.
    # We model demand as Normally distributed around the forecast mean.
    # Note: We clip at 0 because demand cannot be negative physically.
    demand = np.maximum(0, p50 + rng.normal(0, 1, (n_sims, horizon)) * sigma)
    
    for sl in levels:
        # Calculate Safety Stock Factor (Z-score)
        # Using a simplified approximation or exact lookup for standard service levels
        z_map = {0.90: 1.28, 0.95: 1.64, 0.98: 2.05, 0.99: 2.33}
        z = z_map.get(sl, 1.64)
        
        # Calculate Policy Parameters (s, S)
        avg_dem = np.mean(p50)
        
        # Reorder Point (s) = Demand during Lead Time + Safety Stock
        # This is the inventory level that triggers a replenishment order.
        s = (avg_dem * lead_time) + (z * np.mean(sigma) * np.sqrt(lead_time))
        
        # Order-Up-To Level (S) = s + Cycle Stock (Approximated as 2 weeks coverage)
        # This defines the target maximum inventory level.
        S = s + (avg_dem * 2)
        
        # --- 2. RUN SIMULATION LOOP ---
        curr_inv = np.full(n_sims, S) # Start fully stocked
        # Pipeline tracks orders currently in transit (arriving in future weeks)
        pipeline = np.zeros((n_sims, horizon + lead_time + 5)) 
        
        total_hold, total_stock = 0.0, 0.0
        
        for t in range(horizon):
            # A. Receive arriving orders (Lead Time delay)
            # Add goods arriving this week to current inventory
            curr_inv += pipeline[:, t]
            
            # B. Calculate Inventory Position (On Hand + On Order)
            # We look ahead in the pipeline to see what is already coming to avoid double-ordering
            transit = np.sum(pipeline[:, t+1 : t+lead_time+1], axis=1)
            pos = curr_inv + transit
            
            # C. Place Order if Position <= Reorder Point (s)
            # Vectorized check: which simulations need an order?
            needs_order = pos <= s
            # Calculate quantity to bring us back up to S
            qty = np.maximum(0, S - pos) * needs_order
            
            # D. Schedule Order Arrival
            # Place these units into the pipeline to arrive at t + lead_time
            pipeline[np.arange(n_sims), t + lead_time] += qty
            
            # E. Fulfill Demand
            # We can only sell what we physically have (curr_inv)
            sold = np.minimum(curr_inv, demand[:, t])
            missed = demand[:, t] - sold
            
            # Update inventory (subtract sales)
            curr_inv -= sold
            
            # F. Accrue Financial Costs
            total_hold += np.sum(curr_inv * holding_cost)
            total_stock += np.sum(missed * stockout_cost)
            
        # --- 3. AGGREGATE RESULTS ---
        # Calculate average cost per simulation run
        avg_total_cost = (total_hold + total_stock) / n_sims
        
        results.append({
            "target_level": sl, 
            "s": s, 
            "S": S,
            "total_cost": avg_total_cost,
            "service_level": sl
        })
        
    return pd.DataFrame(results)