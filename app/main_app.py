"""
Main Application

This module serves as the central orchestrator for the TensorTwin AI application.
It handles the application lifecycle, including:
1. Environment Configuration: Setting system flags for stability.
2. Global Styling: Injecting the Enterprise Design System (CSS).
3. Navigation: Managing the sidebar menu and routing logic.
4. Page Rendering: Dynamically loading the selected functional module.

Architecture:
The app uses a 'Multi-Page Application' (MPA) pattern implemented via a single
entry point (`main_app.py`) that conditionally imports and renders page modules.
"""

import os
import sys
from pathlib import Path

# --- ENVIRONMENT CONFIGURATION ---
#  CRASH FIX FOR MACOS (Apple Silicon M1/M2/M3)
# OpenMP runtime conflict resolution. Without this, libraries like XGBoost
# and PyTorch may cause the Python kernel to abort on MacOS.
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'

import streamlit as st
import streamlit_shadcn_ui as ui
from streamlit_option_menu import option_menu

# --- PATH CONFIGURATION ---
# Ensure the Python interpreter can locate the 'src' package.
# Adds the project root directory to sys.path to allow absolute imports.
sys.path.append(str(Path(__file__).resolve().parents[1]))

# --- MODULE IMPORTS ---
# Import page rendering functions (Functional Zones)
from app.page_content import (
    introduction_page, 
    data_exploration_page, 
    forecast_explorer_page, 
    inventory_optimization_page, 
    risk_page, 
    model_performance_page
)

# Import Global UI Assets
from src.ui.components import inject_css
from src.viz.charts import apply_style

# --- PAGE CONFIGURATION ---
# Initialize the Streamlit application context
st.set_page_config(
    page_title="TensorTwin AI | APAC Supply Chain", 
    page_icon="🌏", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- GLOBAL STYLING ---
# Inject Enterprise Design System (Glassmorphism CSS & Chart Themes)
inject_css()
apply_style()

# --- SIDEBAR NAVIGATION ---
with st.sidebar:
    st.title("🌏 TensorTwin AI")
    st.caption("APAC Region | v3.0 Enterprise")
    st.markdown("---")
    
    # Navigation Menu
    # Uses 'streamlit-option-menu' for a polished, native-app feel
    selected = option_menu(
        menu_title=None,
        options=[
            "Executive Hub", 
            "Data Lake", 
            "Neural Forecast", 
            "Inventory Twin", 
            "Risk Sentinel", 
            "Model Registry"
        ],
        icons=[
            "building",     # Dashboard/Hub
            "database",     # Data Explorer
            "graph-up",     # Forecasting
            "boxes",        # Inventory Sim
            "shield-lock",  # Risk/Security
            "cpu"           # Models/Audit
        ],
        default_index=0,
        styles={
            "nav-link-selected": {"background-color": "#0f172a", "color": "white"},
        }
    )
    
    st.markdown("---")
    
    # Infrastructure Status Badge
    ui.card(
        title="Infrastructure", 
        content="Cluster: AWS Sydney (ap-southeast-2)", 
        key="infra_card"
    )

# --- ROUTING LOGIC ---
# Conditional rendering based on sidebar selection
if selected == "Executive Hub":
    introduction_page.render_introduction_page()
elif selected == "Data Lake":
    data_exploration_page.render_data_exploration_page()
elif selected == "Neural Forecast":
    forecast_explorer_page.render_forecast_explorer_page()
elif selected == "Inventory Twin":
    inventory_optimization_page.render_inventory_optimization_page()
elif selected == "Risk Sentinel":
    risk_page.render_risk_page()
elif selected == "Model Registry":
    model_performance_page.render_model_performance_page()

# --- GLOBAL FOOTER ---
# Injects a fixed copyright footer for professional branding
st.markdown("""
    <style>
        .footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background-color: #f8fafc;
            border-top: 1px solid #e2e8f0;
            color: #64748b;
            text-align: center;
            padding: 10px;
            font-size: 12px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            z-index: 999;
        }
        .footer a {
            color: #2563eb;
            text-decoration: none;
        }
        /* Add padding to body so footer doesn't obscure content */
        .block-container {
            padding-bottom: 5rem !important;
        }
    </style>
    <div class="footer">
        <p>
            &copy; 2025 <b>TensorTwin AI</b> | Enterprise Supply Chain Optimization | 
            v3.2.0 (Build 8492)
        </p>
    </div>
    """, unsafe_allow_html=True)