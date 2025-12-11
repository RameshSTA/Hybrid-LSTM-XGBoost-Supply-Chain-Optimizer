"""
Risk Page Module

This module powers the 'Risk Sentinel' interface of the TensorTwin application.
It provides geospatial intelligence and financial risk quantification for the
supply chain network. Planners can simulate disruption scenarios (e.g., port strikes)
and receive automated mitigation protocols based on Value at Risk (VaR).

Key Features:
- Geospatial Digital Twin: Interactive map of physical supply chain nodes (Ports, DCs).
- Disruption Simulation: Monte Carlo-lite simulation of "Black Swan" events.
- Financial Quantification: Real-time calculation of daily burn rates and VaR.
- Automated Decision Support: Rule-based recommendation engine for risk mitigation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from typing import List, Dict, Any

from src.ui.components import card, card_start, card_end, hero_section
from src.viz.charts import apply_style, plot_palette


# --- INTELLIGENCE ENGINE ---
class RiskEngine:
    """
    Core logic for the Risk Sentinel.
    
    This class maintains the state of the physical network topology and
    executes probabilistic simulations to assess the impact of external shocks.
    """
    def __init__(self):
        # Physical network topology definition
        # Burn Rate: Daily financial value of goods flowing through the node ($)
        # Buffer: Days of safety stock available locally before stockout occurs
        self.nodes = [
            {
                "id": "SYD", "name": "Sydney Port Botany", "type": "Maritime", 
                "lat": -33.973, "lon": 151.225, "burn_rate": 250000, "buffer": 5
            },
            {
                "id": "MEL", "name": "Melbourne Webb Dock", "type": "Maritime", 
                "lat": -37.842, "lon": 144.916, "burn_rate": 180000, "buffer": 8
            },
            {
                "id": "PER", "name": "Perth Rail Terminal", "type": "Logistics", 
                "lat": -31.950, "lon": 115.860, "burn_rate": 120000, "buffer": 2
            },
            {
                "id": "CBR", "name": "Canberra Reg HQ", "type": "Compliance", 
                "lat": -35.280, "lon": 149.130, "burn_rate": 20000, "buffer": 99
            }
        ]

    def run_simulation(self, escalation_days: int) -> pd.DataFrame:
        """
        Executes a disruption simulation across the network.

        Calculates the financial impact of specific threat scenarios, adjusting for
        user-defined escalation parameters (e.g., strike duration).

        Args:
            escalation_days (int): User-inputted additional duration for stress testing.

        Returns:
            pd.DataFrame: A structured report of risks, including VaR and Criticality Status.
        """
        # Define threat landscape (Probabilistic scenarios)
        scenarios = [
            {"node": "SYD", "event": "Union Strike Action", "category": "Labor", "prob": 0.95},
            {"node": "PER", "event": "Flash Flooding", "category": "Environmental", "prob": 0.40},
            {"node": "MEL", "event": "Supplier Audit", "category": "Compliance", "prob": 0.10},
            {"node": "CBR", "event": "Trade Tariff Change", "category": "Financial", "prob": 0.75}
        ]

        rows = []
        for s in scenarios:
            # Retrieve node metadata
            node = next(n for n in self.nodes if n["id"] == s["node"])
            
            # Calculate impact duration (Base Event Duration + User Escalation)
            base_duration = 5 if s["node"] == "SYD" else 2
            duration = escalation_days + base_duration
            
            # Calculate Financial Impact
            total_impact = node["burn_rate"] * duration
            var = total_impact * s["prob"]  # Value at Risk = Impact * Probability
            
            # Determine Criticality Status based on local buffer inventory
            if duration > node["buffer"]:
                status = "CRITICAL" # Stockout guaranteed
            elif duration > node["buffer"] * 0.5:
                status = "WARNING"  # Buffer depletion imminent
            else:
                status = "STABLE"   # Sufficient buffer

            rows.append({
                "Location": node["name"],
                "Type": node["type"],
                "Event": s["event"],
                "Category": s["category"],
                "VaR": int(var),
                "Impact": int(total_impact),
                "Daily_Burn": node["burn_rate"],
                "Probability": s["prob"],
                "Duration": int(duration),
                "Status": status,
                "Lat": node["lat"],
                "Lon": node["lon"]
            })
            
        return pd.DataFrame(rows)


# --- PAGE RENDERER ---
def render_risk_page() -> None:
    """
    Renders the Risk Sentinel page.

    This function orchestrates the geospatial visualization and financial
    quantification of supply chain risks. It integrates the Folium map engine
    with Plotly financial charts.
    """
    # Apply global styling
    apply_style()
    colors = plot_palette()
    engine = RiskEngine()

    # --- HERO HEADER ---
    hero_section(
        title="Risk Sentinel: APAC Watchtower",
        subtitle="Real-time disruption monitoring and financial impact quantification."
    )

    # --- SCENARIO CONTROL DECK ---
    # Interactive panel for stress-testing the network
    with card("Scenario Control Deck"):
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown("⚡ **Live Signal:** Port Botany negotiations stalled. Simulating impact of extended delays.")
        with c2:
            escalation = st.slider("Escalate Disruption Duration (+Days)", 0, 14, 2)

    # --- SIMULATION EXECUTION ---
    df = engine.run_simulation(escalation)
    
    # Calculate aggregate metrics
    total_var = df['VaR'].sum()
    max_risk = df.sort_values("VaR", ascending=False).iloc[0]
    critical_nodes = int((df['Status'] == 'CRITICAL').sum())

    # --- EXECUTIVE HUD ---
    # High-level risk dashboard
    with card("Executive HUD"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Value at Risk", f"${total_var/1e6:.2f}M", "Probabilistic Exposure")
        c2.metric("Top Threat", max_risk['Location'], f"${max_risk['VaR']/1e6:.1f}M Impact")
        c3.metric("Critical Nodes", str(critical_nodes), "Inv < Duration")
        c4.metric("Network Health", "DEGRADED" if critical_nodes > 0 else "OPTIMAL", "Capacity at 82%")

    # Color mapping for risk status
    status_colors = {
        "CRITICAL": colors["danger"],
        "WARNING": colors["accent"],
        "STABLE": colors["success"]
    }

    # --- MAIN VISUALIZATION AREA ---
    c_map, c_details = st.columns([1.8, 1])

    with c_map:
        # Geospatial Digital Twin (Map)
        card_start("Live Threat Radius")
        m = folium.Map(location=[-30.0, 138.0], zoom_start=4, tiles="CartoDB positron", control_scale=True)

        for _, row in df.iterrows():
            color = status_colors[row["Status"]]
            
            # Choose icon based on node type
            icon_type = "anchor" if row['Type'] == "Maritime" else ("truck" if row['Type'] == "Logistics" else "building")
            
            # Create interactive tooltip
            tooltip = f"""
            <div style='font-family:sans-serif; width:200px; font-size:12px;'>
                <strong style='color:{color}'>{row['Status']} ALERT</strong><br>
                <b>{row['Event']}</b><br>
                <hr style='margin:5px 0; border:none; border-top:1px solid #ddd;'>
                Risk: <b>${row['VaR']:,.0f}</b><br>
                Delay: {row['Duration']} Days
            </div>
            """
            
            # Dynamic radius based on financial risk (VaR)
            radius = max(6, float(np.log(max(row['VaR'], 1))) * 2)
            
            # Draw Risk Circle
            folium.CircleMarker(
                [row['Lat'], row['Lon']],
                radius=radius,
                color=color,
                fill=True,
                fill_opacity=0.5,
                tooltip=tooltip
            ).add_to(m)
            
            # Draw Node Marker
            folium.Marker(
                [row['Lat'], row['Lon']],
                icon=folium.Icon(color="white", icon_color=color, icon=icon_type, prefix='fa'),
                tooltip=row['Location']
            ).add_to(m)

        st_folium(m, width="100%", height=450)
        card_end()

    with c_details:
        # Financial Burn Rate Chart
        card_start("Financial Burn Rate")
        days = list(range(1, 15))
        daily_loss = float(df['Daily_Burn'].sum())
        cumulative = [daily_loss * d for d in days]

        fig = go.Figure()
        
        # Plot cumulative loss curve
        fig.add_trace(go.Scatter(
            x=days, y=cumulative,
            fill='tozeroy', mode='lines',
            line=dict(color=colors['danger'], width=3),
            name="Cumulative Loss"
        ))

        # Mark current projection point
        curr_day = min(escalation + 2, 14)
        curr_loss = cumulative[curr_day - 1]
        fig.add_trace(go.Scatter(
            x=[curr_day], y=[curr_loss],
            mode='markers+text',
            marker=dict(color='white', size=12, line=dict(width=2, color='black')),
            text=[f"${curr_loss/1e6:.1f}M"],
            textposition="top left",
            showlegend=False
        ))

        fig.update_layout(
            height=250,
            margin=dict(t=20, b=20, l=20, r=20),
            xaxis_title="Days of Disruption",
            yaxis_title=None,
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#334155')
        )
        st.plotly_chart(fig, use_container_width=True)

        # Risk Matrix Scatter Plot
        st.markdown("**Risk Prioritization Matrix**")
        fig_mat = px.scatter(
            df,
            x="Probability",
            y="VaR",
            color="Status",
            size="Duration",
            color_discrete_map=status_colors
        )
        fig_mat.update_layout(
            height=180,
            margin=dict(t=0, b=0, l=0, r=0),
            xaxis_title="Likelihood",
            yaxis_title="Impact ($)",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_mat, use_container_width=True)
        card_end()

    # --- ACTION PLAYBOOK ---
    # Automated recommendations based on the highest risk scenario
    with card("Automated Mitigation Protocols"):
        c_icon, c_content, c_action = st.columns([0.5, 3, 1.5])

        with c_icon:
            st.markdown("<h1 style='text-align:center;'>🔥</h1>", unsafe_allow_html=True)

        with c_content:
            st.markdown(f"### PRIORITY 1: {max_risk['Event']}")
            st.caption(f" {max_risk['Location']} • ⏳ Duration: {int(max_risk['Duration'])} Days")

            # Calculate gap between disruption duration and safety buffer
            node_buffer = next(n["buffer"] for n in engine.nodes if n["name"] == max_risk["Location"])
            over_buffer_days = max(0, int(max_risk["Duration"] - node_buffer))

            st.markdown(
                f"**Impact Analysis:** Disruption exceeds the local safety stock buffer by "
                f"**{over_buffer_days} days**."
            )

        with c_action:
            st.markdown("**Recommended Response:**")
            st.markdown(
                "- **Reroute:** Divert `Vessel-XA9` to **MEL-Webb Dock**.\n"
                "- **Expedite:** Air freight **High-Value SKUs**.\n"
                "- **Hold:** Freeze NSW outbound transfers."
            )
            st.button(" Execute Protocol", type="primary", use_container_width=True)