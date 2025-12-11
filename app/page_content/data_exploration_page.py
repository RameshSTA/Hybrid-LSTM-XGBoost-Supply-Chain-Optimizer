"""
Data Exploration 

This module defines the layout and logic for the 'Data Lake Explorer' page
within the Streamlit application. It provides an interactive interface for
users to audit the dataset, visualizing statistical properties, seasonal patterns,
and time-series dynamics.

Features:
- Global Filtering: Filter data by store, product, and date range.
- Key Metrics Display: High-level KPIs (Row Count, Avg Sales, Volatility, Sparsity).
- Time-Series Visualization: Interactive chart overlaying Demand vs. Price.
- Seasonal Analysis: Heatmap visualization of demand across months and years.
- Statistical Health Check: Histogram distribution of sales volume.
- Raw Data Inspection: Tabular view of the latest data points.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.utils.paths import project_root
from src.viz.charts import apply_style, plot_palette
from src.ui.components import card, hero_section, card_start, card_end

def render_data_exploration_page() -> None:
    """
    Renders the Data Lake Explorer page.

    This function orchestrates the loading of data, application of filters,
    and rendering of all visual components on the Streamlit page.
    It relies on pre-processed data located at 'data/processed/demo_demand.csv'.
    """
    # Apply global styling and retrieve the color palette
    apply_style()
    colors = plot_palette()
    
    # --- 1. HERO SECTION ---
    # Renders the page header with title and subtitle
    hero_section(
        title="Data Lake Explorer",
        subtitle="Audit statistical health, correlation structures, and signal quality."
    )
    
    # --- Data Loading ---
    # Construct path to the processed dataset
    path = project_root() / "data/processed/demo_demand.csv"
    
    # Graceful error handling if data is missing
    if not path.exists():
        st.error("Data missing. Please run the ETL pipeline first.")
        return
        
    # Load data and ensure proper datetime typing
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])

    # --- 2. FILTER BAR ---
    # Interactive filters for slicing the dataset
    with card("Filters"):
        c1, c2, c3 = st.columns([1, 1, 2])
        
        with c1: 
            # Filter by Store Location
            selected_store = st.selectbox("Location", df['store'].unique())
            
        with c2:
            # Dynamic Product Filter: Only shows products available in the selected store
            valid_prods = df[df['store'] == selected_store]['product'].unique()
            selected_product = st.selectbox("Product", valid_prods)
            
        with c3:
            # Date Range Picker
            min_date, max_date = df['date'].min(), df['date'].max()
            date_range = st.date_input("Timeline", [min_date, max_date])
    
    # --- Filter Logic Implementation ---
    # Apply filters based on user selection
    if len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        mask = (
            (df['date'] >= start) & 
            (df['date'] <= end) & 
            (df['store'] == selected_store) & 
            (df['product'] == selected_product)
        )
        subset = df[mask].sort_values('date')
    else:
        # Fallback if date range is incomplete (e.g., user is currently selecting)
        subset = df[(df['store'] == selected_store) & (df['product'] == selected_product)].sort_values('date')

    # --- 3. METRIC CARDS ---
    # Display high-level statistical KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1: 
        st.metric("Row Count", f"{len(subset):,}", "Active Points")
    with c2: 
        st.metric("Avg Weekly Sales", f"{subset['demand'].mean():.0f}", "Units")
    with c3: 
        st.metric("Volatility", f"${subset['price'].std():.2f}", "Std Dev")
    with c4: 
        # Sparsity Metric: Percentage of zero-demand periods
        st.metric("Sparsity", f"{(subset['demand'] == 0).mean():.1%}", "Zero Ratio")

    # --- 4. MAIN VISUAL: Market Dynamics ---
    # Dual-axis chart showing the relationship between Demand (Volume) and Price
    card_start("Market Dynamics (Price vs Volume)")
    
    fig_ts = go.Figure()
    
    # Trace 1: Demand (Area Chart)
    fig_ts.add_trace(go.Scatter(
        x=subset['date'], 
        y=subset['demand'],
        name='Demand', 
        fill='tozeroy',
        line=dict(color=colors['primary'], width=2),
        fillcolor="rgba(79, 70, 229, 0.15)"
    ))
    
    # Trace 2: Price (Line Chart) - Plotted on secondary Y-axis
    fig_ts.add_trace(go.Scatter(
        x=subset['date'], 
        y=subset['price'],
        name='Price', 
        line=dict(color=colors['accent'], width=3),
        yaxis='y2'
    ))
    
    # Layout Configuration
    fig_ts.update_layout(
        height=350,
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='#334155', zeroline=False, title="Units"),
        yaxis2=dict(overlaying='y', side='right', showgrid=False, title="Price ($)"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", y=1.1, font=dict(color="#cbd5e1"))
    )
    
    st.plotly_chart(fig_ts, use_container_width=True)
    card_end()

    # --- 5. SPLIT VIEW: Seasonality & Distribution ---
    c_left, c_right = st.columns([1, 1])
    
    with c_left:
        # Heatmap: Visualizing Seasonality (Month vs Year)
        with card("Seasonal Patterns"):
            subset['Year'] = subset['date'].dt.year
            subset['Month'] = subset['date'].dt.month_name()
            
            # Pivot data for heatmap format
            heatmap_data = subset.pivot_table(index='Month', columns='Year', values='demand', aggfunc='sum')
            
            # Reorder months chronologically
            month_order = [
                'January','February','March','April','May','June',
                'July','August','September','October','November','December'
            ]
            heatmap_data = heatmap_data.reindex(month_order)
            
            fig_heat = px.imshow(
                heatmap_data,
                color_continuous_scale="Blues",
                aspect="auto"
            )
            fig_heat.update_layout(
                height=300,
                margin=dict(l=0, r=0, t=0, b=0),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            fig_heat.update_coloraxes(showscale=False)
            st.plotly_chart(fig_heat, use_container_width=True)

    with c_right:
        # Histogram: Analyzing Statistical Distribution of Demand
        with card("Statistical Health"):
            fig_hist = px.histogram(
                subset, 
                x="demand", 
                nbins=30,
                color_discrete_sequence=[colors['primary']]
            )
            fig_hist.update_layout(
                height=300,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Sales Volume",
                yaxis_title=None,
                margin=dict(l=0, r=0, t=0, b=0),
                showlegend=False
            )
            fig_hist.update_xaxes(showgrid=False, color="#cbd5e1")
            fig_hist.update_yaxes(showgrid=True, gridcolor="#334155", color="#cbd5e1")
            st.plotly_chart(fig_hist, use_container_width=True)

    # --- 6. DATA TABLE ---
    # Display raw data for inspection
    card_start("Feature Store Sample")
    st.dataframe(
        subset.tail(10),
        use_container_width=True,
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Week"),
            "demand": st.column_config.ProgressColumn(
                "Volume", 
                format="%d", 
                min_value=0, 
                max_value=subset['demand'].max()
            ),
            "price": st.column_config.NumberColumn("Price", format="$%.2f"),
            "rba_rate": st.column_config.NumberColumn("RBA %"),
            "is_promo": st.column_config.CheckboxColumn("Promo")
        }
    )
    card_end()