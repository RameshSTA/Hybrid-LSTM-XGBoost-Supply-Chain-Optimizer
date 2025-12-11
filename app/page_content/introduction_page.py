"""
This module serves as the 'Executive Hub' or landing page for the TensorTwin AI application.
It provides a high-level strategic overview of the supply chain status, presenting
key performance indicators (KPIs), real-time network telemetry, and prioritized
operational alerts.

Key Features:
- Executive Summary: Contextualizes the business problem (Capital Trap) and solution.
- KPI Pulse: Real-time metrics for Service Level, Inventory Value, and Risk.
- Geospatial Digital Twin: Interactive map visualizing node status (Ports/DCs).
- Capital Efficiency Tracker: Cumulative cash release visualization.
- Priority Matrix: AI-ranked operational tasks for immediate attention.
"""

import streamlit as st
import streamlit_shadcn_ui as ui
import pandas as pd
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from datetime import datetime
from src.utils.paths import project_root
from src.viz.charts import apply_style, plot_palette
from src.ui.components import card, hero_section, card_start, card_end

def render_introduction_page() -> None:
    """
    Renders the Executive Hub (Introduction) page.

    This function orchestrates the layout of the dashboard's landing page,
    aggregating data from various subsystems (Risk, Inventory, Finance) into
    a cohesive high-level view for senior stakeholders.
    """
    # Apply global design system
    apply_style()
    colors = plot_palette()
    
    # --- 1. HERO HEADER ---
    # Renders the main page title and status indicators
    hero_section(
        title="TensorTwin AI: Executive Hub",
        subtitle="Enterprise Supply Chain Control Tower (APAC Region)"
    )
    
    # System status timestamp
    current_time = datetime.now().strftime('%H:%M UTC')
    st.caption(f"System Status: ONLINE • Last Sync: {current_time}")
    
    # Tech stack badges
    ui.badges(
        badge_list=[("PyTorch", "default"), ("XGBoost", "secondary"), ("Digital Twin", "destructive")],
        class_name="flex gap-2"
    )

    # --- 2. BUSINESS CASE OVERVIEW ---
    # Contextualizes the application's value proposition
    with card("Project Briefing: Strategic Context"):
        c_prob, c_sol = st.columns(2)
        
        with c_prob:
            st.markdown("### The Challenge (Australian Market)")
            st.markdown("""
            - **Capital Trap:** With RBA Cash Rates at **4.35%**, holding excess inventory burns working capital.
            - **Logistics Volatility:** The 'Tyranny of Distance' makes Australia vulnerable to port strikes and global delays.
            - **Data Sparsity:** Australian retail is 'High-Mix / Low-Volume', making traditional statistical forecasting inaccurate.
            """)
            
        with c_sol:
            st.markdown("### The TensorTwin Solution")
            st.markdown("""
            - **Inventory Optimization:** A **Vectorized Monte Carlo Simulator** finds the minimum safety stock to hit 98% Service Level.
            - **Risk Sentinel:** A **Geospatial War Room** quantifies Financial Exposure (VaR) of supply chain disruptions.
            - **Hybrid AI:** A **Champion/Challenger Ensemble** (LSTM + XGBoost) adapts to both long-term trends and short-term shocks.
            """)

    # --- 3. OPERATIONAL KPI PULSE ---
    # High-level metrics for quick health assessment
    with card("Operational Pulse"):
        c1, c2, c3, c4 = st.columns(4)
        
        with c1: 
            ui.metric_card(
                title="Service Level", 
                content="98.4%", 
                description="+0.4% Target", 
                key="kpi1"
            )
        with c2: 
            ui.metric_card(
                title="Inventory Value", 
                content="$4.2M", 
                description="-2.1% MoM", 
                key="kpi2"
            )
        with c3: 
            ui.metric_card(
                title="Forecast Accuracy", 
                content="86.1%", 
                description="AI Driven", 
                key="kpi3"
            )
        with c4: 
            ui.metric_card(
                title="Risk Status", 
                content="Critical", 
                description="Sydney Strike", 
                key="kpi4"
            )

    # --- 4. SITUATION ROOM (Map & Finance) ---
    # Split layout: Geospatial Map (Left) vs Financial Chart (Right)
    col_map, col_fin = st.columns([1.8, 1.2])
    
    with col_map:
        card_start("Network Telemetry")
        st.caption("Real-time node status across the East Coast Supply Corridor.")
        
        # Define node topology and status
        locations = {
            "SYD_Port_Botany": {"coords": [-33.973, 151.225], "status": "Critical", "inv": "120k", "type": "port"},
            "MEL_Port_Webb": {"coords": [-37.842, 144.916], "status": "Healthy", "inv": "85k", "type": "port"},
            "BNE_Fisherman_Isl": {"coords": [-27.383, 153.168], "status": "Healthy", "inv": "60k", "type": "port"},
            "CBR_Hub": {"coords": [-35.308, 149.124], "status": "Healthy", "inv": "15k", "type": "warehouse"}
        }
        
        # Initialize map centered on NSW/VIC border
        m = folium.Map(location=[-33.5, 149.0], zoom_start=5, tiles="CartoDB positron", control_scale=True)
        
        # Render nodes
        for name, data in locations.items():
            color = "red" if data["status"] == "Critical" else "green"
            icon = "anchor" if data["type"] == "port" else "truck"
            
            folium.Marker(
                data["coords"],
                tooltip=f"<b>{name}</b><br>Status: {data['status']}<br>Stock: {data['inv']}",
                icon=folium.Icon(color=color, icon=icon, prefix='fa')
            ).add_to(m)
            
        st_folium(m, width="100%", height=450)
        card_end()

    with col_fin:
        card_start("Capital Efficiency")
        st.caption("Cumulative cash released via Inventory Optimization.")
        
        # Dummy data for visualization
        dates = pd.date_range(end=pd.Timestamp.today(), periods=12, freq='M')
        cash = [0.1, 0.22, 0.31, 0.39, 0.45, 0.50, 0.54, 0.58, 0.61, 0.63, 0.65, 0.68]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates, y=cash, 
            fill='tozeroy', 
            mode='lines+markers',
            name="Cash Released", 
            line=dict(color=colors['success'], width=3),
            marker=dict(size=6), 
            hovertemplate='$%{y}M Released<extra></extra>'
        ))
        
        fig.update_layout(
            height=250, 
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(showgrid=False), 
            yaxis=dict(showgrid=True, gridcolor='#334155'),
            plot_bgcolor="rgba(0,0,0,0)", 
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # AI Prescription
        st.markdown("**AI Recommendation:** Divert inbound Q3 freight from **Sydney Botany** to **Melbourne Webb Dock** and rail to Canberra DC.")
        card_end()

    # --- 5. PRIORITY MATRIX ---
    # Actionable task list based on AI risk scoring
    with card("Operational Priorities (AI Ranked)"):
        c_p1, c_p2, c_p3 = st.columns(3)
        
        def priority_card(level: str, title: str, owner: str, due: str) -> str:
            """Generates HTML for a styled priority task card."""
            c_map = {"Critical": colors["danger"], "Warning": colors["accent"], "Info": colors["info"]}
            return f"""
            <div style="border-left: 5px solid {c_map[level]}; padding: 15px; border-radius: 8px; background-color: rgba(30,41,59,0.6);">
                <div style="color: {c_map[level]}; font-weight: 700; font-size: 11px; text-transform: uppercase; margin-bottom: 5px;">{level} PRIORITY</div>
                <div style="font-weight: 600; font-size: 15px; margin-bottom: 10px; color: #f1f5f9;">{title}</div>
                <div style="font-size: 12px; color: #94a3b8;">👤 <b>{owner}</b> &nbsp;|&nbsp; ⏳ <b>{due}</b></div>
            </div>
            """
            
        with c_p1: 
            st.markdown(priority_card("Critical", "Approve Safety Stock Transfer", "Planning Team", "4 Hours"), unsafe_allow_html=True)
        with c_p2: 
            st.markdown(priority_card("Warning", "Review Q3 Forecast Bias", "Demand Planner", "2 Days"), unsafe_allow_html=True)
        with c_p3: 
            st.markdown(priority_card("Info", "Update Holding Cost (RBA)", "Finance", "5 Days"), unsafe_allow_html=True)