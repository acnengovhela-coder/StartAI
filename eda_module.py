"""
StratAI v4.0 - Exploratory Data Analysis (EDA) Module
Geostatistical analysis, variogram modeling, and data visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import curve_fit
from typing import Dict, List, Tuple, Optional
import json

# =============================================================================
# VARIOGRAM MODELS
# =============================================================================

def spherical_model(h: np.ndarray, nugget: float, sill: float, range_: float) -> np.ndarray:
    """Spherical variogram model"""
    gamma = np.where(
        h <= range_,
        nugget + (sill - nugget) * (1.5 * (h / range_) - 0.5 * (h / range_) ** 3),
        sill
    )
    gamma[h == 0] = 0
    return gamma

def exponential_model(h: np.ndarray, nugget: float, sill: float, range_: float) -> np.ndarray:
    """Exponential variogram model"""
    gamma = nugget + (sill - nugget) * (1 - np.exp(-3 * h / range_))
    gamma[h == 0] = 0
    return gamma

def gaussian_model(h: np.ndarray, nugget: float, sill: float, range_: float) -> np.ndarray:
    """Gaussian variogram model"""
    gamma = nugget + (sill - nugget) * (1 - np.exp(-3 * (h / range_) ** 2))
    gamma[h == 0] = 0
    return gamma

def linear_model(h: np.ndarray, nugget: float, slope: float) -> np.ndarray:
    """Linear variogram model"""
    gamma = nugget + slope * h
    gamma[h == 0] = 0
    return gamma

VARIOGRAM_MODELS = {
    'Spherical': spherical_model,
    'Exponential': exponential_model,
    'Gaussian': gaussian_model,
}

# =============================================================================
# EXPERIMENTAL VARIOGRAM CALCULATION
# =============================================================================

def calculate_experimental_variogram(
    x: np.ndarray, 
    y: np.ndarray, 
    z: np.ndarray, 
    values: np.ndarray,
    n_lags: int = 15,
    max_lag: Optional[float] = None,
    direction: Optional[Tuple[float, float]] = None,
    tolerance: float = 22.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate experimental variogram from point data
    
    Args:
        x, y, z: Coordinate arrays
        values: Variable values
        n_lags: Number of lag bins
        max_lag: Maximum lag distance (auto-calculated if None)
        direction: (azimuth, dip) for directional variogram
        tolerance: Angular tolerance in degrees
    
    Returns:
        lag_centers, gamma_values, pair_counts
    """
    # Calculate pairwise distances
    coords = np.column_stack([x, y, z])
    distances = squareform(pdist(coords))
    
    # Calculate pairwise squared differences
    n = len(values)
    squared_diff = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            squared_diff[i, j] = (values[i] - values[j]) ** 2
            squared_diff[j, i] = squared_diff[i, j]
    
    # Determine max lag
    if max_lag is None:
        max_lag = np.max(distances) / 2
    
    # Create lag bins
    lag_edges = np.linspace(0, max_lag, n_lags + 1)
    lag_centers = (lag_edges[:-1] + lag_edges[1:]) / 2
    
    # Calculate variogram for each lag
    gamma_values = np.zeros(n_lags)
    pair_counts = np.zeros(n_lags, dtype=int)
    
    for k in range(n_lags):
        mask = (distances > lag_edges[k]) & (distances <= lag_edges[k + 1])
        
        # Apply directional filter if specified
        if direction is not None:
            # TODO: Implement directional filtering
            pass
        
        pairs = np.sum(mask) // 2
        if pairs > 0:
            gamma_values[k] = np.sum(squared_diff[mask]) / (2 * pairs * 2)
            pair_counts[k] = pairs
    
    return lag_centers, gamma_values, pair_counts

def fit_variogram_model(
    lag_centers: np.ndarray,
    gamma_values: np.ndarray,
    model_type: str = 'Spherical'
) -> Dict:
    """
    Fit a variogram model to experimental data
    
    Returns:
        Dictionary with model parameters and fit statistics
    """
    # Remove zero values
    mask = gamma_values > 0
    h = lag_centers[mask]
    gamma = gamma_values[mask]
    
    if len(h) < 3:
        return None
    
    # Initial parameter estimates
    nugget_init = gamma[0] * 0.1
    sill_init = np.max(gamma)
    range_init = h[np.argmax(gamma > sill_init * 0.95)] if np.any(gamma > sill_init * 0.95) else h[-1] / 2
    
    model_func = VARIOGRAM_MODELS.get(model_type)
    if model_func is None:
        return None
    
    try:
        popt, pcov = curve_fit(
            model_func,
            h,
            gamma,
            p0=[nugget_init, sill_init, range_init],
            bounds=([0, 0, 0], [np.inf, np.inf, np.inf]),
            maxfev=5000
        )
        
        # Calculate R-squared
        gamma_pred = model_func(h, *popt)
        ss_res = np.sum((gamma - gamma_pred) ** 2)
        ss_tot = np.sum((gamma - np.mean(gamma)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'model_type': model_type,
            'nugget': popt[0],
            'sill': popt[1],
            'range': popt[2],
            'r_squared': r_squared,
            'parameters': popt.tolist()
        }
    except Exception as e:
        return None

# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================

def calculate_statistics(df: pd.DataFrame, column: str) -> Dict:
    """Calculate comprehensive statistics for a column"""
    data = df[column].dropna()
    
    if len(data) == 0:
        return {}
    
    stats = {
        'count': len(data),
        'mean': float(data.mean()),
        'std': float(data.std()),
        'min': float(data.min()),
        'max': float(data.max()),
        'median': float(data.median()),
        'q1': float(data.quantile(0.25)),
        'q3': float(data.quantile(0.75)),
        'iqr': float(data.quantile(0.75) - data.quantile(0.25)),
        'skewness': float(data.skew()),
        'kurtosis': float(data.kurtosis()),
        'cv': float(data.std() / data.mean()) if data.mean() != 0 else 0,
    }
    
    return stats

def detect_outliers(df: pd.DataFrame, column: str, method: str = 'iqr') -> pd.Series:
    """Detect outliers using IQR or Z-score method"""
    data = df[column].dropna()
    
    if method == 'iqr':
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = (data < lower) | (data > upper)
    else:  # z-score
        z_scores = np.abs((data - data.mean()) / data.std())
        outliers = z_scores > 3
    
    return outliers

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_histogram(df: pd.DataFrame, column: str, bins: int = 30, log_scale: bool = False) -> go.Figure:
    """Create interactive histogram with statistics overlay"""
    data = df[column].dropna()
    
    if log_scale and (data > 0).all():
        data = np.log10(data)
        x_title = f'Log10({column})'
    else:
        x_title = column
    
    fig = go.Figure()
    
    # Histogram
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=bins,
        name='Frequency',
        marker_color='rgba(200, 255, 0, 0.7)',
        marker_line_color='rgba(200, 255, 0, 1)',
        marker_line_width=1
    ))
    
    # Add mean line
    mean_val = data.mean()
    fig.add_vline(x=mean_val, line_dash="dash", line_color="#00c853", 
                  annotation_text=f"Mean: {mean_val:.2f}")
    
    # Add median line
    median_val = data.median()
    fig.add_vline(x=median_val, line_dash="dot", line_color="#ff6b6b",
                  annotation_text=f"Median: {median_val:.2f}")
    
    fig.update_layout(
        title=f'Distribution of {column}',
        xaxis_title=x_title,
        yaxis_title='Frequency',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30,30,30,0.8)',
        font=dict(color='white')
    )
    
    return fig

def create_boxplot(df: pd.DataFrame, column: str, group_by: Optional[str] = None) -> go.Figure:
    """Create interactive boxplot"""
    fig = go.Figure()
    
    if group_by and group_by in df.columns:
        groups = df[group_by].unique()
        for group in groups:
            group_data = df[df[group_by] == group][column].dropna()
            fig.add_trace(go.Box(
                y=group_data,
                name=str(group),
                boxpoints='outliers'
            ))
    else:
        fig.add_trace(go.Box(
            y=df[column].dropna(),
            name=column,
            boxpoints='outliers',
            marker_color='rgba(200, 255, 0, 0.7)'
        ))
    
    fig.update_layout(
        title=f'Box Plot of {column}',
        yaxis_title=column,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30,30,30,0.8)',
        font=dict(color='white')
    )
    
    return fig

def create_scatter_matrix(df: pd.DataFrame, columns: List[str]) -> go.Figure:
    """Create scatter matrix for multiple variables"""
    fig = px.scatter_matrix(
        df,
        dimensions=columns,
        color_discrete_sequence=['rgba(200, 255, 0, 0.7)']
    )
    
    fig.update_layout(
        title='Scatter Matrix',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30,30,30,0.8)',
        font=dict(color='white')
    )
    
    return fig

def create_variogram_plot(
    lag_centers: np.ndarray,
    gamma_values: np.ndarray,
    pair_counts: np.ndarray,
    fitted_model: Optional[Dict] = None
) -> go.Figure:
    """Create variogram plot with experimental points and fitted model"""
    fig = go.Figure()
    
    # Experimental variogram points
    fig.add_trace(go.Scatter(
        x=lag_centers,
        y=gamma_values,
        mode='markers',
        name='Experimental',
        marker=dict(
            size=10,
            color='rgba(200, 255, 0, 0.9)',
            line=dict(width=1, color='white')
        ),
        text=[f'Pairs: {int(p)}' for p in pair_counts],
        hovertemplate='Lag: %{x:.1f}<br>Gamma: %{y:.4f}<br>%{text}'
    ))
    
    # Fitted model
    if fitted_model:
        h_smooth = np.linspace(0, lag_centers[-1], 100)
        model_func = VARIOGRAM_MODELS.get(fitted_model['model_type'])
        if model_func:
            gamma_model = model_func(
                h_smooth,
                fitted_model['nugget'],
                fitted_model['sill'],
                fitted_model['range']
            )
            
            fig.add_trace(go.Scatter(
                x=h_smooth,
                y=gamma_model,
                mode='lines',
                name=f"{fitted_model['model_type']} Model",
                line=dict(color='#00c853', width=2)
            ))
            
            # Add sill line
            fig.add_hline(y=fitted_model['sill'], line_dash="dash", 
                         line_color="rgba(255,255,255,0.5)",
                         annotation_text=f"Sill: {fitted_model['sill']:.4f}")
            
            # Add range line
            fig.add_vline(x=fitted_model['range'], line_dash="dash",
                         line_color="rgba(255,255,255,0.5)",
                         annotation_text=f"Range: {fitted_model['range']:.1f}")
    
    fig.update_layout(
        title='Variogram Analysis',
        xaxis_title='Lag Distance (m)',
        yaxis_title='Semivariance (γ)',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30,30,30,0.8)',
        font=dict(color='white'),
        legend=dict(x=0.7, y=0.1)
    )
    
    return fig

def create_spatial_plot(df: pd.DataFrame, x_col: str, y_col: str, value_col: str) -> go.Figure:
    """Create 2D spatial plot with color-coded values"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df[x_col],
        y=df[y_col],
        mode='markers',
        marker=dict(
            size=10,
            color=df[value_col],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title=value_col)
        ),
        text=df[value_col],
        hovertemplate=f'{x_col}: %{{x}}<br>{y_col}: %{{y}}<br>{value_col}: %{{text:.2f}}'
    ))
    
    fig.update_layout(
        title=f'Spatial Distribution of {value_col}',
        xaxis_title=x_col,
        yaxis_title=y_col,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30,30,30,0.8)',
        font=dict(color='white'),
        yaxis=dict(scaleanchor="x", scaleratio=1)
    )
    
    return fig

def create_correlation_heatmap(df: pd.DataFrame, columns: List[str]) -> go.Figure:
    """Create correlation heatmap"""
    corr_matrix = df[columns].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdYlGn',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Correlation Matrix',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(30,30,30,0.8)',
        font=dict(color='white')
    )
    
    return fig

# =============================================================================
# EDA UI COMPONENT
# =============================================================================

def render_eda_module(df: pd.DataFrame) -> None:
    """Render the complete EDA module UI"""
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.9) 0%, rgba(20,20,20,0.95) 100%);
                backdrop-filter: blur(10px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 16px; padding: 24px; margin-bottom: 20px;">
        <h2 style="color: #c8ff00; margin: 0;">📊 Exploratory Data Analysis</h2>
        <p style="color: rgba(255,255,255,0.7); margin-top: 8px;">
            Geostatistical analysis, variogram modeling, and data visualization
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.warning("No numeric columns found in the data for analysis.")
        return
    
    # EDA Tabs
    eda_tabs = st.tabs([
        "📈 Statistics", 
        "📊 Distributions", 
        "🗺️ Spatial Analysis",
        "📐 Variogram Modeling",
        "🔗 Correlations"
    ])
    
    # Tab 1: Statistics
    with eda_tabs[0]:
        render_statistics_tab(df, numeric_cols)
    
    # Tab 2: Distributions
    with eda_tabs[1]:
        render_distributions_tab(df, numeric_cols)
    
    # Tab 3: Spatial Analysis
    with eda_tabs[2]:
        render_spatial_tab(df, numeric_cols)
    
    # Tab 4: Variogram Modeling
    with eda_tabs[3]:
        render_variogram_tab(df, numeric_cols)
    
    # Tab 5: Correlations
    with eda_tabs[4]:
        render_correlations_tab(df, numeric_cols)

def render_statistics_tab(df: pd.DataFrame, numeric_cols: List[str]) -> None:
    """Render statistics tab"""
    st.markdown("### 📈 Descriptive Statistics")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_col = st.selectbox("Select Variable", numeric_cols, key="stats_var")
        show_outliers = st.checkbox("Highlight Outliers", value=True)
    
    with col2:
        stats = calculate_statistics(df, selected_col)
        
        if stats:
            # Create stats cards
            st.markdown(f"""
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;">
                <div style="background: rgba(200,255,0,0.1); border: 1px solid rgba(200,255,0,0.3);
                            border-radius: 8px; padding: 12px; text-align: center;">
                    <div style="color: rgba(255,255,255,0.6); font-size: 12px;">Count</div>
                    <div style="color: #c8ff00; font-size: 20px; font-weight: bold;">{stats['count']:,}</div>
                </div>
                <div style="background: rgba(200,255,0,0.1); border: 1px solid rgba(200,255,0,0.3);
                            border-radius: 8px; padding: 12px; text-align: center;">
                    <div style="color: rgba(255,255,255,0.6); font-size: 12px;">Mean</div>
                    <div style="color: #c8ff00; font-size: 20px; font-weight: bold;">{stats['mean']:.2f}</div>
                </div>
                <div style="background: rgba(200,255,0,0.1); border: 1px solid rgba(200,255,0,0.3);
                            border-radius: 8px; padding: 12px; text-align: center;">
                    <div style="color: rgba(255,255,255,0.6); font-size: 12px;">Std Dev</div>
                    <div style="color: #c8ff00; font-size: 20px; font-weight: bold;">{stats['std']:.2f}</div>
                </div>
                <div style="background: rgba(200,255,0,0.1); border: 1px solid rgba(200,255,0,0.3);
                            border-radius: 8px; padding: 12px; text-align: center;">
                    <div style="color: rgba(255,255,255,0.6); font-size: 12px;">CV</div>
                    <div style="color: #c8ff00; font-size: 20px; font-weight: bold;">{stats['cv']:.2%}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Full statistics table
            st.markdown("#### Full Statistics")
            stats_df = pd.DataFrame([stats]).T
            stats_df.columns = ['Value']
            st.dataframe(stats_df, use_container_width=True)
    
    if show_outliers:
        outliers = detect_outliers(df, selected_col)
        n_outliers = outliers.sum()
        if n_outliers > 0:
            st.warning(f"⚠️ {n_outliers} outliers detected ({n_outliers/len(df)*100:.1f}% of data)")

def render_distributions_tab(df: pd.DataFrame, numeric_cols: List[str]) -> None:
    """Render distributions tab"""
    st.markdown("### 📊 Distribution Analysis")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        selected_col = st.selectbox("Select Variable", numeric_cols, key="dist_var")
        n_bins = st.slider("Number of Bins", 10, 100, 30)
        log_scale = st.checkbox("Log Scale", value=False)
        group_by = st.selectbox("Group By", ['None'] + df.select_dtypes(include=['object']).columns.tolist())
    
    with col2:
        # Histogram
        fig_hist = create_histogram(df, selected_col, n_bins, log_scale)
        st.plotly_chart(fig_hist, use_container_width=True)
        
        # Boxplot
        group_col = None if group_by == 'None' else group_by
        fig_box = create_boxplot(df, selected_col, group_col)
        st.plotly_chart(fig_box, use_container_width=True)

def render_spatial_tab(df: pd.DataFrame, numeric_cols: List[str]) -> None:
    """Render spatial analysis tab"""
    st.markdown("### 🗺️ Spatial Analysis")
    
    # Check for coordinate columns
    coord_cols = [c for c in df.columns if c.upper() in ['X', 'Y', 'Z', 'EASTING', 'NORTHING', 'ELEVATION']]
    
    if len(coord_cols) < 2:
        st.warning("Coordinate columns (X, Y) not found. Please ensure your data has spatial coordinates.")
        return
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        x_col = st.selectbox("X Coordinate", coord_cols, index=0)
        y_col = st.selectbox("Y Coordinate", coord_cols, index=min(1, len(coord_cols)-1))
        value_col = st.selectbox("Value to Display", numeric_cols)
    
    with col2:
        fig = create_spatial_plot(df, x_col, y_col, value_col)
        st.plotly_chart(fig, use_container_width=True)

def render_variogram_tab(df: pd.DataFrame, numeric_cols: List[str]) -> None:
    """Render variogram modeling tab"""
    st.markdown("### 📐 Variogram Modeling")
    
    # Check for coordinate columns
    x_col = next((c for c in df.columns if c.upper() in ['X', 'EASTING']), None)
    y_col = next((c for c in df.columns if c.upper() in ['Y', 'NORTHING']), None)
    z_col = next((c for c in df.columns if c.upper() in ['Z', 'ELEVATION', 'RL']), None)
    
    if not all([x_col, y_col]):
        st.warning("Coordinate columns (X, Y) required for variogram analysis.")
        return
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("#### Parameters")
        value_col = st.selectbox("Variable", numeric_cols, key="vario_var")
        n_lags = st.slider("Number of Lags", 5, 30, 15)
        max_lag = st.number_input("Max Lag Distance (m)", value=1000.0, step=100.0)
        model_type = st.selectbox("Model Type", list(VARIOGRAM_MODELS.keys()))
        
        if st.button("🔄 Calculate Variogram", type="primary"):
            with st.spinner("Calculating variogram..."):
                # Get data
                x = df[x_col].values
                y = df[y_col].values
                z = df[z_col].values if z_col else np.zeros(len(x))
                values = df[value_col].dropna().values
                
                # Calculate experimental variogram
                lag_centers, gamma_values, pair_counts = calculate_experimental_variogram(
                    x[:len(values)], y[:len(values)], z[:len(values)], values,
                    n_lags=n_lags, max_lag=max_lag
                )
                
                # Fit model
                fitted_model = fit_variogram_model(lag_centers, gamma_values, model_type)
                
                # Store in session state
                st.session_state['variogram_data'] = {
                    'lag_centers': lag_centers,
                    'gamma_values': gamma_values,
                    'pair_counts': pair_counts,
                    'fitted_model': fitted_model
                }
        
        if st.button("🔒 Lock Variogram for Estimation"):
            if 'variogram_data' in st.session_state and st.session_state['variogram_data'].get('fitted_model'):
                st.session_state['locked_variogram'] = st.session_state['variogram_data']['fitted_model']
                st.success("✅ Variogram locked for use in estimation!")
            else:
                st.error("Please calculate and fit a variogram first.")
    
    with col2:
        if 'variogram_data' in st.session_state:
            vario_data = st.session_state['variogram_data']
            
            # Plot variogram
            fig = create_variogram_plot(
                vario_data['lag_centers'],
                vario_data['gamma_values'],
                vario_data['pair_counts'],
                vario_data.get('fitted_model')
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Show model parameters
            if vario_data.get('fitted_model'):
                model = vario_data['fitted_model']
                st.markdown(f"""
                <div style="background: rgba(0,200,83,0.1); border: 1px solid rgba(0,200,83,0.3);
                            border-radius: 8px; padding: 16px; margin-top: 10px;">
                    <h4 style="color: #00c853; margin: 0 0 10px 0;">Fitted Model: {model['model_type']}</h4>
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;">
                        <div>
                            <span style="color: rgba(255,255,255,0.6);">Nugget:</span><br>
                            <span style="color: white; font-weight: bold;">{model['nugget']:.4f}</span>
                        </div>
                        <div>
                            <span style="color: rgba(255,255,255,0.6);">Sill:</span><br>
                            <span style="color: white; font-weight: bold;">{model['sill']:.4f}</span>
                        </div>
                        <div>
                            <span style="color: rgba(255,255,255,0.6);">Range:</span><br>
                            <span style="color: white; font-weight: bold;">{model['range']:.1f} m</span>
                        </div>
                        <div>
                            <span style="color: rgba(255,255,255,0.6);">R²:</span><br>
                            <span style="color: white; font-weight: bold;">{model['r_squared']:.4f}</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Click 'Calculate Variogram' to generate the experimental variogram and fit a model.")

def render_correlations_tab(df: pd.DataFrame, numeric_cols: List[str]) -> None:
    """Render correlations tab"""
    st.markdown("### 🔗 Correlation Analysis")
    
    if len(numeric_cols) < 2:
        st.warning("At least 2 numeric columns required for correlation analysis.")
        return
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        selected_cols = st.multiselect(
            "Select Variables",
            numeric_cols,
            default=numeric_cols[:min(5, len(numeric_cols))]
        )
    
    with col2:
        if len(selected_cols) >= 2:
            # Correlation heatmap
            fig_corr = create_correlation_heatmap(df, selected_cols)
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Scatter matrix
            if len(selected_cols) <= 5:
                fig_scatter = create_scatter_matrix(df, selected_cols)
                st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.info("Scatter matrix limited to 5 variables. Please select fewer variables.")
        else:
            st.info("Select at least 2 variables to view correlations.")
