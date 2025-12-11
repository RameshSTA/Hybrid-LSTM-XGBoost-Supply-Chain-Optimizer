# src/viz/charts.py
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.io as pio

def apply_style():
    """
    Applies professional Dark Mode styling to Matplotlib, Seaborn, and Plotly.
    """
    # 1. Seaborn / Matplotlib defaults
    sns.set_theme(style="darkgrid")
    plt.style.use("dark_background")

    # 2. Matplotlib rcParams for consistency
    plt.rcParams.update({
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "axes.edgecolor": "#475569",       # Muted slate
        "axes.labelcolor": "#e2e8f0",      # Light grey labels
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",           # Subtle grid
        "grid.alpha": 0.3,
        "text.color": "#f1f5f9",
        "font.family": "sans-serif",
        "font.sans-serif": ["Plus Jakarta Sans", "Inter", "Arial"],
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.facecolor": "none",
        "legend.edgecolor": "none",
        "legend.fontsize": 10
    })

    # 3. Plotly dark theme with custom tweaks
    dark_template = pio.templates["plotly_dark"]

    dark_template.layout.update(
        font=dict(family="Plus Jakarta Sans, Inter, Arial", size=12, color="#f1f5f9"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#334155", zeroline=False, linecolor="#475569"),
        yaxis=dict(showgrid=True, gridcolor="#334155", zeroline=False, linecolor="#475569"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)", font=dict(color="#cbd5e1")),
        margin=dict(l=60, r=40, t=60, b=40)
    )

    pio.templates["dark_professional"] = dark_template
    pio.templates.default = "dark_professional"

def plot_palette():
    """
    Professional Dark Mode Color Palette with model-specific entries.
    """
    return {
        # Semantic palette
        "primary": "#4f46e5",   # Deep Indigo
        "secondary": "#64748b", # Muted Slate
        "accent": "#f59e0b",    # Amber highlight
        "success": "#22c55e",   # Emerald
        "danger": "#ef4444",    # Red
        "info": "#0ea5e9",      # Sky Blue
        "neutral": "#94a3b8",   # Grey

        # Model-specific colors
        "lstm": "#3b82f6",      # Bright Blue for LSTM
        "xgb": "#f97316",       # Orange for XGBoost
        "ensemble": "#10b981"   # Green for Hybrid Ensemble
    }
