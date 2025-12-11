"""
Inventory Optimization 

This module powers the 'Digital Twin' interface of the application. It allows
supply chain planners to run stochastic simulations (Monte Carlo) to optimize
inventory parameters (Reorder Point 's' and Order-Up-To Level 'S').

Key Features:
- Scenario Configuration: Interactive tuning of lead times, costs, and service level targets.
- Monte Carlo Simulation: Parallelized simulation of thousands of future demand scenarios.
- Efficient Frontier Visualization: Trade-off analysis between Total Cost and Service Level.
- Stress Testing: Visualizes projected inventory levels over a 52-week horizon under volatility.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Tuple, List, Any

from src.utils.paths import project_root
from src.optimization.sim import sweep_service_levels
from src.viz.charts import apply_style, plot_palette
from src.ui.components import card, card_start, card_end, hero_section

def safe_int(value: Any) -> int:
    """
    Safely converts a numeric value to an integer, handling NaNs and Infinite values.
    
    Args:
        value: The input value (float, string, or numpy scalar).
        
    Returns:
        int: The integer representation, or 0 if conversion fails/invalid.
    """
    try:
        if pd.isna(value) or np.isinf(value):
            return 0
        return int(value)
    except (ValueError, TypeError):
        return 0

def simulate_trace(
    p50: np.ndarray, 
    sigma: np.ndarray, 
    s: float, 
    S: float, 
    lead_time: int
) -> Tuple[List[float], np.ndarray]:
    """
    Runs a single representative simulation trace for visualization purposes.
    
    This function generates one possible future realization of inventory levels
    based on the optimized parameters, allowing the user to visualize the
    dynamics of the recommended policy.

    Args:
        p50 (np.ndarray): Array of expected demand (mean).
        sigma (np.ndarray): Array of demand volatility (std dev).
        s (float): Reorder Point.
        S (float): Order-Up-To Level.
        lead_time (int): Supply chain lead time in weeks.

    Returns:
        Tuple:
            - inventory (List[float]): Weekly inventory position trace.
            - demand (np.ndarray): The randomized demand sequence used.
    """
    # Fix seed for reproducibility of the visualization trace
    np.random.seed(2025)
    weeks = 52
    
    # Handle potential data issues in inputs
    mean_val = np.nan_to_num(np.mean(p50), nan=100.0)
    std_val = np.nan_to_num(np.mean(sigma), nan=20.0)
    
    # Initialize simulation state
    inventory = [S]
    orders = [] # List of tuples: (arrival_week, quantity)
    
    # Generate stochastic demand vector
    demand = np.maximum(0, np.random.normal(mean_val, std_val, weeks))
    
    curr = S
    
    # Time-step simulation loop
    for t in range(weeks):
        # 1. Receive incoming orders
        curr += sum(o[1] for o in orders if o[0] == t)
        
        # 2. Calculate Inventory Position (On Hand + On Order)
        on_order = sum(o[1] for o in orders if o[0] > t)
        
        # 3. Review Policy: (s, S) Logic
        if (curr + on_order) <= s:
            qty = S - (curr + on_order)
            if qty > 0:
                orders.append((t + lead_time, qty))
        
        # 4. Fulfill Demand
        curr = max(0, curr - demand[t])
        inventory.append(curr)
        
    return inventory, demand

def render_inventory_optimization_page() -> None:
    """
    Renders the Digital Twin / Inventory Optimization page.

    This function manages the user interface for configuring and executing
    the optimization engine. It handles data loading, parameter validation,
    simulation execution, and the rendering of results (KPIs and charts).
    """
    # Apply global styling
    apply_style()
    colors = plot_palette()
    
    # --- HERO HEADER ---
    hero_section(
        title="Digital Twin: Strategy Simulator",
        subtitle="Stress-test supply chain parameters to balance Service Level vs Working Capital."
    )
    
    # --- Data Loading ---
    path = project_root() / "data/processed/demo_demand.csv"
    if not path.exists():
        st.error("Data missing. Please ensure the ETL pipeline has run successfully.")
        return
        
    df = pd.read_csv(path)
    
    # --- CONFIGURATION PANEL ---
    # User inputs for the simulation environment
    with card("Scenario Configuration"):
        c_store, c_prod = st.columns(2)
        
        with c_store:
            store_list = sorted(df['store'].astype(str).unique())
            selected_store = st.selectbox("Distribution Centre", store_list)
            
        with c_prod:
            # Dependent dropdown: Filter products by selected store
            prod_list = sorted(df[df['store'] == selected_store]['product'].unique())
            selected_prod = st.selectbox("Target SKU", prod_list)

        c1, c2, c3, c4 = st.columns(4)
        with c1: 
            lead_time = st.number_input("Lead Time (Weeks)", min_value=1, max_value=12, value=2)
        with c2: 
            n_sims = st.selectbox("Sim Fidelity (Iterations)", [1000, 5000], index=0)
        with c3: 
            holding = st.number_input("Holding Cost ($/Unit/Yr)", 0.1, 10.0, 1.5)
        with c4: 
            stockout = st.number_input("Stockout Penalty ($/Unit)", 1.0, 100.0, 15.0)
            
        target_sl = st.slider("Target Service Level (%)", 85, 99, 95) / 100.0
    
    # --- EXECUTION BLOCK ---
    if st.button("Run Digital Twin Simulation", type="primary", use_container_width=True):
        # Extract demand signal for the selected entity
        subset = df[(df['store'] == selected_store) & (df['product'] == selected_prod)]['demand']
        
        # Validation: Ensure enough history exists
        if len(subset) < 4:
            st.error(f"Insufficient historical data for {selected_store}. Please select another SKU.")
            return

        # Prepare statistical parameters (Mean and Std Dev) for the simulation
        recent_demand = subset.tail(12).values
        p50 = np.mean(recent_demand) * np.ones(12)
        sigma = np.std(recent_demand) * np.ones(12)
        
        # Execute Vectorized Simulation
        with st.spinner("Simulating Parallel Futures..."):
            results = sweep_service_levels(
                p50, sigma, [0.85, 0.90, 0.95, 0.98, 0.99],
                n_sims=n_sims, 
                lead_time=lead_time,
                holding_cost=holding, 
                stockout_cost=stockout
            )
            
            # Identify the optimal policy closest to the target service level
            idx = (results['service_level'] - target_sl).abs().argsort()[:1]
            optimal = results.iloc[idx].iloc[0]
            
            # Generate a visualization trace for the optimal policy
            trace, _ = simulate_trace(p50, sigma, optimal['s'], optimal['S'], lead_time)

        # --- RESULTS METRICS ---
        with card("Simulation Results"):
            rop = safe_int(optimal['s'])
            qty = safe_int(optimal['S'] - optimal['s'])
            
            # Compare against the most expensive policy (99%) to show savings
            baseline = results.iloc[-1] 
            savings = baseline['total_cost'] - optimal['total_cost']
            
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Projected Annual Cost", f"${optimal['total_cost']*52:,.0f}", "Total Spend")
            k2.metric("Capital Release", f"${savings*52:,.0f}/yr", "vs Max Safety Stock")
            k3.metric("Reorder Point (s)", f"{rop} units", "Trigger Level")
            k4.metric("Order Quantity (Q)", f"{qty} units", "Replenishment Size")

        # --- VISUALIZATION ---
        c_left, c_right = st.columns([2, 1])
        
        with c_left:
            # Chart 1: Inventory Trace (Stress Test)
            card_start("52-Week Stress Test")
            fig = go.Figure()
            
            # Plot inventory levels
            fig.add_trace(go.Scatter(
                y=trace, 
                name='Inventory Position',
                fill='tozeroy', 
                fillcolor='rgba(79, 70, 229, 0.15)',
                line=dict(color=colors['primary'], width=2)
            ))
            
            # Add Reorder Point threshold line
            fig.add_hline(
                y=rop, 
                line_dash="dash", 
                line_color=colors['danger'], 
                annotation_text="Reorder Point (s)"
            )
            
            fig.update_layout(
                height=400, 
                xaxis_title="Week", 
                yaxis_title="Units",
                hovermode="x unified", 
                plot_bgcolor="rgba(0,0,0,0)", 
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10, l=10, r=10)
            )
            st.plotly_chart(fig, use_container_width=True)
            card_end()
        
        with c_right:
            # Chart 2: Efficient Frontier Curve
            card_start("Efficient Frontier")
            fig2 = go.Figure()
            
            # Plot the Trade-off Curve
            fig2.add_trace(go.Scatter(
                x=results['service_level']*100, 
                y=results['total_cost'],
                mode='lines+markers', 
                line=dict(color=colors['secondary'], width=2),
                name="Cost Curve"
            ))
            
            # Highlight the Selected Policy
            fig2.add_trace(go.Scatter(
                x=[optimal['service_level']*100], 
                y=[optimal['total_cost']],
                mode='markers', 
                marker=dict(color=colors['danger'], size=12), 
                name="Selected Policy"
            ))
            
            fig2.update_layout(
                height=300, 
                xaxis_title="Service Level (%)", 
                yaxis_title="Total Cost ($)",
                plot_bgcolor="rgba(0,0,0,0)", 
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False
            )
            st.plotly_chart(fig2, use_container_width=True)
            
            # AI Recommendation Text
            st.markdown(
                f"**Recommendation:** Set Reorder Point to **{rop}** units to achieve "
                f"a **{target_sl*100:.0f}%** Service Level at minimal cost."
            )
            card_end()
    else:
        # Empty state instruction
        with card("Instructions"):
            st.markdown("Select a Store/SKU and click **Run Digital Twin Simulation** to begin analysis.")