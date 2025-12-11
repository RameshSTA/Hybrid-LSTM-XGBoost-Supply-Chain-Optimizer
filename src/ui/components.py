
import streamlit as st
from contextlib import contextmanager

def inject_css():
    """
    Injects the 'TensorTwin Dark Enterprise' Design System.
    Features: Dark Mode, Glassmorphism, Neon Accents, Thin Elegant Lines.
    """
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        
        /* --- 1. GLOBAL RESET (DARK MODE) --- */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: #0f172a;
            color: #f8fafc;
        }
        
        .stApp { background-color: #0f172a; }
        .block-container { padding-top: 2rem !important; padding-bottom: 5rem !important; }
        
        /* --- FIX: MAKE HR THIN LINES (your custom <hr>) --- */
        hr {
            margin: 1.5rem 0;
            border: 0;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            opacity: 1;
        }

        /* --- FIX: REMOVE STREAMLIT'S BIG RECTANGULAR DIVIDER --- */
        div[data-testid="stDivider"] {
            border-top: 1px solid rgba(255, 255, 255, 0.12) !important;
            margin: 20px 0 !important;
            padding: 0 !important;
            opacity: 1 !important;
        }

        div[data-testid="stDivider"] > div {
            background: none !important;
            height: 1px !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        
        /* --- 2. GLASSMORPHISM CARDS --- */
        .dashboard-card {
            background-color: rgba(30, 41, 59, 0.7) !important;
            border: 1px solid rgba(255, 255, 255, 0.08); 
            border-radius: 20px;
            padding: 24px;
            margin-bottom: 24px;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            color: #f8fafc !important;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        }
        
        .dashboard-card h3 {
            margin-top: 0;
            font-size: 15px;
            font-weight: 700;
            color: #94a3b8 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            padding-bottom: 12px;
            margin-bottom: 16px;
        }
        
        .dashboard-card p, .dashboard-card span, .dashboard-card div {
            color: #e2e8f0 !important;
        }

        /* --- 3. METRIC CARDS --- */
        .metric-box {
            background-color: rgba(30, 41, 59, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.2);
        }
        .metric-value { font-size: 26px; font-weight: 800; color: #ffffff; margin-bottom: 4px; }
        .metric-label { font-size: 12px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
        
        /* --- 4. HERO HEADER --- */
        .hero-card {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
            border-radius: 24px;
            padding: 40px;
            box-shadow: 0 10px 30px -5px rgba(79, 70, 229, 0.5);
            margin-bottom: 32px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .hero-card h1 { color: white !important; font-weight: 800; margin: 0; }
        .hero-card p { color: rgba(255,255,255,0.9) !important; }

        /* --- 5. STREAMLIT OVERRIDES --- */
        [data-testid="stSidebar"] { background-color: #020617 !important; border-right: 1px solid #1e293b; }
        [data-testid="stSidebar"] * { color: #94a3b8 !important; }
        
        div[data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.5) !important;
            border: 1px solid rgba(255,255,255,0.05) !important;
            color: white !important;
        }
        div[data-testid="stMetricLabel"] { color: #94a3b8 !important; }
        div[data-testid="stMetricValue"] { color: white !important; }
        
        /* Fix Chart Backgrounds */
        .js-plotly-plot .plotly .main-svg { background: rgba(0,0,0,0) !important; }
        
        /* Buttons */
        div.stButton > button {
            background-color: #1e293b; color: white;
            border: 1px solid #334155; border-radius: 10px;
        }
        div.stButton > button:hover { border-color: #6366f1; color: #6366f1; }
        
        /* Inputs */
        div[data-baseweb="select"] > div { background-color: #1e293b !important; color: white !important; border-color: #334155 !important; }
        div[role="listbox"] ul { background-color: #1e293b !important; }
    </style>
    """, unsafe_allow_html=True)

# --- COMPONENTS ---

def hero_section(title, subtitle):
    st.markdown(f"""<div class="hero-card"><h1>{title}</h1><p>{subtitle}</p></div>""", unsafe_allow_html=True)

def metric_card_html(label, value, icon="📊", color_bg="rgba(99, 102, 241, 0.2)", color_text="#818cf8"):
    return f"""
    <div class="metric-box">
        <div style="width:44px; height:44px; background-color:{color_bg}; color:{color_text}; border-radius:12px; display:flex; align-items:center; justify-content:center; margin:0 auto 12px auto; font-size:20px;">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """

# --- CHART CONTAINERS (Fixed Imports) ---

def chart_container_start(title):
    st.markdown(f"""
    <div class="dashboard-card">
        <div class="chart-header">
            <span class="chart-title">{title}</span>
            <span style="color:#475569; font-size:20px;">•••</span>
        </div>
    """, unsafe_allow_html=True)

def chart_container_end():
    st.markdown('</div>', unsafe_allow_html=True)

chart_container = chart_container_start

# --- STANDARD CARD ---

def card_start(title=None):
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    if title: st.markdown(f"<h3>{title}</h3>", unsafe_allow_html=True)

def card_end():
    st.markdown('</div>', unsafe_allow_html=True)

@contextmanager
def card(title=None):
    card_start(title)
    try:
        yield
    finally:
        card_end()

def badge(text, color="blue"):
    colors = {
        "blue": ("rgba(59, 130, 246, 0.2)", "#60a5fa"),
        "green": ("rgba(34, 197, 94, 0.2)", "#4ade80"),
        "red": ("rgba(239, 68, 68, 0.2)", "#f87171"),
        "yellow": ("rgba(234, 179, 8, 0.2)", "#facc15")
    }
    bg, txt = colors.get(color, ("rgba(71, 85, 105, 0.2)", "#94a3b8"))
    st.markdown(f"""
        <span style="background-color:{bg}; color:{txt};
        padding:4px 10px; border-radius:12px;
        font-size:11px; font-weight:700; border:1px solid {bg};">
        {text}
        </span>
    """, unsafe_allow_html=True)