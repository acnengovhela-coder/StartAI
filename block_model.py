"""
StratAI v4.0 - 3D Block Model Visualization Module
Interactive block model rendering with parameter selection
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Dict, List, Tuple, Optional
from scipy.interpolate import griddata, RBFInterpolator
from scipy.spatial import Delaunay

# =============================================================================
# BLOCK MODEL GENERATION
# =============================================================================

def create_block_model(
    df: pd.DataFrame,
    x_col: str = 'X',
    y_col: str = 'Y',
    z_col: str = 'Z',
    value_col: str = 'Thickness',
    block_size: Tuple[float, float, float] = (50, 50, 10),
    method: str = 'idw'
) -> Dict:
    """
    Create a 3D block model from drillhole data
    
    Args:
        df: DataFrame with drillhole data
        x_col, y_col, z_col: Coordinate column names
        value_col: Value column to interpolate
        block_size: (dx, dy, dz) block dimensions
        method: Interpolation method ('idw', 'kriging', 'nearest')
    
    Returns:
        Dictionary with block model data
    """
    # Get coordinate bounds
    x_min, x_max = df[x_col].min(), df[x_col].max()
    y_min, y_max = df[y_col].min(), df[y_col].max()
    z_min, z_max = df[z_col].min(), df[z_col].max()
    
    # Add padding
    padding = 0.1
    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = max(z_max - z_min, block_size[2] * 5)
    
    x_min -= x_range * padding
    x_max += x_range * padding
    y_min -= y_range * padding
    y_max += y_range * padding
    
    # Create block centroids
    dx, dy, dz = block_size
    x_blocks = np.arange(x_min + dx/2, x_max, dx)
    y_blocks = np.arange(y_min + dy/2, y_max, dy)
    z_blocks = np.arange(z_min + dz/2, z_max + dz, dz)
    
    # Create meshgrid
    X, Y, Z = np.meshgrid(x_blocks, y_blocks, z_blocks, indexing='ij')
    
    # Flatten for interpolation
    block_coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    
    # Get sample points
    sample_coords = df[[x_col, y_col, z_col]].values
    sample_values = df[value_col].values
    
    # Interpolate values
    if method == 'idw':
        block_values = idw_interpolation(sample_coords, sample_values, block_coords)
    elif method == 'nearest':
        block_values = griddata(sample_coords, sample_values, block_coords, method='nearest')
    else:
        # Default to linear
        block_values = griddata(sample_coords, sample_values, block_coords, method='linear')
        # Fill NaN with nearest
        nan_mask = np.isnan(block_values)
        if nan_mask.any():
            block_values[nan_mask] = griddata(
                sample_coords, sample_values, 
                block_coords[nan_mask], method='nearest'
            )
    
    # Reshape back to 3D
    values_3d = block_values.reshape(X.shape)
    
    # Calculate block volumes and tonnages
    block_volume = dx * dy * dz
    
    return {
        'X': X,
        'Y': Y,
        'Z': Z,
        'values': values_3d,
        'block_size': block_size,
        'block_volume': block_volume,
        'x_blocks': x_blocks,
        'y_blocks': y_blocks,
        'z_blocks': z_blocks,
        'bounds': {
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max,
            'z_min': z_min, 'z_max': z_max
        }
    }

def idw_interpolation(
    sample_coords: np.ndarray,
    sample_values: np.ndarray,
    target_coords: np.ndarray,
    power: float = 2,
    n_neighbors: int = 12
) -> np.ndarray:
    """Inverse Distance Weighting interpolation"""
    from scipy.spatial import cKDTree
    
    tree = cKDTree(sample_coords)
    distances, indices = tree.query(target_coords, k=min(n_neighbors, len(sample_coords)))
    
    # Handle single neighbor case
    if n_neighbors == 1:
        return sample_values[indices]
    
    # Calculate weights
    weights = 1 / (distances ** power + 1e-10)
    weights /= weights.sum(axis=1, keepdims=True)
    
    # Interpolate
    interpolated = np.sum(weights * sample_values[indices], axis=1)
    
    return interpolated

def classify_blocks(
    block_model: Dict,
    drillhole_coords: np.ndarray,
    measured_dist: float = 250,
    indicated_dist: float = 500
) -> np.ndarray:
    """
    Classify blocks based on distance to nearest drillhole
    
    Returns:
        Array with classification (1=Measured, 2=Indicated, 3=Inferred)
    """
    from scipy.spatial import cKDTree
    
    X, Y, Z = block_model['X'], block_model['Y'], block_model['Z']
    block_coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    
    tree = cKDTree(drillhole_coords)
    distances, _ = tree.query(block_coords, k=1)
    
    classification = np.zeros(len(distances), dtype=int)
    classification[distances <= measured_dist] = 1  # Measured
    classification[(distances > measured_dist) & (distances <= indicated_dist)] = 2  # Indicated
    classification[distances > indicated_dist] = 3  # Inferred
    
    return classification.reshape(X.shape)

# =============================================================================
# 3D VISUALIZATION
# =============================================================================

def create_block_model_figure(
    block_model: Dict,
    display_param: str = 'values',
    classification: Optional[np.ndarray] = None,
    show_classification: bool = False,
    cutoff_min: Optional[float] = None,
    cutoff_max: Optional[float] = None,
    opacity: float = 0.8,
    colorscale: str = 'Viridis'
) -> go.Figure:
    """
    Create interactive 3D block model visualization
    """
    fig = go.Figure()
    
    X = block_model['X']
    Y = block_model['Y']
    Z = block_model['Z']
    values = block_model['values']
    dx, dy, dz = block_model['block_size']
    
    # Flatten arrays
    x_flat = X.ravel()
    y_flat = Y.ravel()
    z_flat = Z.ravel()
    v_flat = values.ravel()
    
    # Apply cutoffs
    mask = np.ones(len(v_flat), dtype=bool)
    if cutoff_min is not None:
        mask &= v_flat >= cutoff_min
    if cutoff_max is not None:
        mask &= v_flat <= cutoff_max
    
    # Remove NaN values
    mask &= ~np.isnan(v_flat)
    
    if show_classification and classification is not None:
        c_flat = classification.ravel()
        color_values = c_flat[mask]
        colorscale = [
            [0, 'rgba(0, 200, 83, 0.8)'],      # Measured - Green
            [0.5, 'rgba(255, 193, 7, 0.8)'],   # Indicated - Yellow
            [1, 'rgba(255, 87, 34, 0.8)']      # Inferred - Orange
        ]
        colorbar_title = 'Classification'
    else:
        color_values = v_flat[mask]
        colorbar_title = display_param
    
    # Create block markers
    fig.add_trace(go.Scatter3d(
        x=x_flat[mask],
        y=y_flat[mask],
        z=z_flat[mask],
        mode='markers',
        marker=dict(
            size=5,
            color=color_values,
            colorscale=colorscale,
            opacity=opacity,
            colorbar=dict(
                title=colorbar_title,
                thickness=20,
                len=0.7
            )
        ),
        text=[f'{display_param}: {v:.2f}' for v in v_flat[mask]],
        hovertemplate='X: %{x:.0f}<br>Y: %{y:.0f}<br>Z: %{z:.0f}<br>%{text}<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)', backgroundcolor='rgba(30,30,30,0.8)', gridcolor='rgba(255,255,255,0.1)'),
            yaxis=dict(title='Northing (m)', backgroundcolor='rgba(30,30,30,0.8)', gridcolor='rgba(255,255,255,0.1)'),
            zaxis=dict(title='Elevation (m)', backgroundcolor='rgba(30,30,30,0.8)', gridcolor='rgba(255,255,255,0.1)'),
            bgcolor='rgba(20,20,20,0.9)',
            aspectmode='data'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=40, b=0),
        title=dict(
            text=f'3D Block Model - {display_param}',
            font=dict(color='#c8ff00', size=16)
        )
    )
    
    return fig

def create_block_model_with_drillholes(
    block_model: Dict,
    drillhole_df: pd.DataFrame,
    display_param: str = 'values',
    show_drillholes: bool = True,
    show_blocks: bool = True,
    classification: Optional[np.ndarray] = None,
    show_classification: bool = False,
    cutoff_min: Optional[float] = None,
    opacity: float = 0.6
) -> go.Figure:
    """Create block model with drillhole traces overlay"""
    fig = go.Figure()
    
    # Add blocks
    if show_blocks:
        X = block_model['X']
        Y = block_model['Y']
        Z = block_model['Z']
        values = block_model['values']
        
        x_flat = X.ravel()
        y_flat = Y.ravel()
        z_flat = Z.ravel()
        v_flat = values.ravel()
        
        mask = ~np.isnan(v_flat)
        if cutoff_min is not None:
            mask &= v_flat >= cutoff_min
        
        if show_classification and classification is not None:
            c_flat = classification.ravel()
            color_values = c_flat[mask]
            colorscale = [
                [0, 'rgba(0, 200, 83, 0.8)'],
                [0.5, 'rgba(255, 193, 7, 0.8)'],
                [1, 'rgba(255, 87, 34, 0.8)']
            ]
        else:
            color_values = v_flat[mask]
            colorscale = 'Viridis'
        
        fig.add_trace(go.Scatter3d(
            x=x_flat[mask],
            y=y_flat[mask],
            z=z_flat[mask],
            mode='markers',
            name='Blocks',
            marker=dict(
                size=4,
                color=color_values,
                colorscale=colorscale,
                opacity=opacity,
                colorbar=dict(title=display_param, thickness=15, len=0.5, x=1.02)
            ),
            hovertemplate='Block<br>X: %{x:.0f}<br>Y: %{y:.0f}<br>Z: %{z:.0f}<extra></extra>'
        ))
    
    # Add drillholes
    if show_drillholes and drillhole_df is not None:
        x_col = next((c for c in drillhole_df.columns if c.upper() in ['X', 'EASTING']), None)
        y_col = next((c for c in drillhole_df.columns if c.upper() in ['Y', 'NORTHING']), None)
        z_col = next((c for c in drillhole_df.columns if c.upper() in ['Z', 'ELEVATION', 'RL']), None)
        hole_col = next((c for c in drillhole_df.columns if 'HOLE' in c.upper() or 'ID' in c.upper()), None)
        
        if all([x_col, y_col, z_col]):
            if hole_col:
                for hole_id in drillhole_df[hole_col].unique():
                    hole_data = drillhole_df[drillhole_df[hole_col] == hole_id]
                    fig.add_trace(go.Scatter3d(
                        x=hole_data[x_col],
                        y=hole_data[y_col],
                        z=hole_data[z_col],
                        mode='lines+markers',
                        name=str(hole_id),
                        line=dict(color='#c8ff00', width=3),
                        marker=dict(size=4, color='#c8ff00'),
                        showlegend=False,
                        hovertemplate=f'{hole_id}<br>X: %{{x:.0f}}<br>Y: %{{y:.0f}}<br>Z: %{{z:.0f}}<extra></extra>'
                    ))
            else:
                fig.add_trace(go.Scatter3d(
                    x=drillhole_df[x_col],
                    y=drillhole_df[y_col],
                    z=drillhole_df[z_col],
                    mode='markers',
                    name='Drillholes',
                    marker=dict(size=6, color='#c8ff00', symbol='diamond'),
                    hovertemplate='Drillhole<br>X: %{x:.0f}<br>Y: %{y:.0f}<br>Z: %{z:.0f}<extra></extra>'
                ))
    
    # Update layout
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)', backgroundcolor='rgba(30,30,30,0.8)', gridcolor='rgba(255,255,255,0.1)'),
            yaxis=dict(title='Northing (m)', backgroundcolor='rgba(30,30,30,0.8)', gridcolor='rgba(255,255,255,0.1)'),
            zaxis=dict(title='Elevation (m)', backgroundcolor='rgba(30,30,30,0.8)', gridcolor='rgba(255,255,255,0.1)'),
            bgcolor='rgba(20,20,20,0.9)',
            aspectmode='data'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(x=0, y=1, bgcolor='rgba(30,30,30,0.8)')
    )
    
    return fig

def calculate_block_model_resources(
    block_model: Dict,
    classification: np.ndarray,
    density: float = 1.5,
    cutoff: float = 0
) -> Dict:
    """
    Calculate resource tonnages from block model
    
    Returns:
        Dictionary with tonnages by classification
    """
    values = block_model['values']
    block_volume = block_model['block_volume']
    
    # Apply cutoff
    valid_mask = values >= cutoff
    
    results = {
        'measured': {'blocks': 0, 'volume': 0, 'tonnage': 0, 'avg_value': 0},
        'indicated': {'blocks': 0, 'volume': 0, 'tonnage': 0, 'avg_value': 0},
        'inferred': {'blocks': 0, 'volume': 0, 'tonnage': 0, 'avg_value': 0},
        'total': {'blocks': 0, 'volume': 0, 'tonnage': 0, 'avg_value': 0}
    }
    
    for class_id, class_name in [(1, 'measured'), (2, 'indicated'), (3, 'inferred')]:
        mask = (classification == class_id) & valid_mask
        n_blocks = np.sum(mask)
        
        if n_blocks > 0:
            volume = n_blocks * block_volume
            tonnage = volume * density
            avg_value = np.mean(values[mask])
            
            results[class_name] = {
                'blocks': int(n_blocks),
                'volume': float(volume),
                'tonnage': float(tonnage),
                'avg_value': float(avg_value)
            }
    
    # Calculate totals
    total_mask = valid_mask & (classification > 0)
    n_total = np.sum(total_mask)
    if n_total > 0:
        results['total'] = {
            'blocks': int(n_total),
            'volume': float(n_total * block_volume),
            'tonnage': float(n_total * block_volume * density),
            'avg_value': float(np.mean(values[total_mask]))
        }
    
    return results

# =============================================================================
# BLOCK MODEL UI COMPONENT
# =============================================================================

def render_block_model_controls() -> Dict:
    """Render block model control panel and return settings"""
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.9) 0%, rgba(20,20,20,0.95) 100%);
                backdrop-filter: blur(10px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-bottom: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 12px 0;">⚙️ Block Model Controls</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        block_x = st.number_input("Block Size X (m)", value=50.0, min_value=10.0, step=10.0)
        block_y = st.number_input("Block Size Y (m)", value=50.0, min_value=10.0, step=10.0)
        block_z = st.number_input("Block Size Z (m)", value=5.0, min_value=1.0, step=1.0)
    
    with col2:
        interp_method = st.selectbox("Interpolation Method", ['idw', 'nearest', 'linear'])
        density = st.number_input("Density (t/m³)", value=1.5, min_value=0.1, step=0.1)
        cutoff = st.number_input("Cutoff Grade", value=0.0, min_value=0.0, step=0.1)
    
    return {
        'block_size': (block_x, block_y, block_z),
        'method': interp_method,
        'density': density,
        'cutoff': cutoff
    }

def render_block_model_display(
    block_model: Dict,
    drillhole_df: pd.DataFrame,
    classification: np.ndarray,
    resources: Dict
) -> None:
    """Render block model display with controls"""
    
    # Display controls
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        show_blocks = st.checkbox("Show Blocks", value=True)
    with col2:
        show_drillholes = st.checkbox("Show Drillholes", value=True)
    with col3:
        show_classification = st.checkbox("Show Classification", value=False)
    with col4:
        opacity = st.slider("Opacity", 0.1, 1.0, 0.6)
    
    # Parameter selection
    numeric_cols = ['values']  # Add more if block model has multiple parameters
    display_param = st.selectbox("Display Parameter", numeric_cols)
    
    # Create figure
    fig = create_block_model_with_drillholes(
        block_model=block_model,
        drillhole_df=drillhole_df,
        display_param=display_param,
        show_drillholes=show_drillholes,
        show_blocks=show_blocks,
        classification=classification,
        show_classification=show_classification,
        opacity=opacity
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Resource summary
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.9) 0%, rgba(20,20,20,0.95) 100%);
                backdrop-filter: blur(10px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-top: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 12px 0;">📊 Resource Summary</h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Resource cards
    cols = st.columns(4)
    
    categories = [
        ('measured', 'Measured', '#00c853'),
        ('indicated', 'Indicated', '#ffc107'),
        ('inferred', 'Inferred', '#ff5722'),
        ('total', 'Total', '#c8ff00')
    ]
    
    for col, (key, label, color) in zip(cols, categories):
        with col:
            data = resources.get(key, {})
            tonnage = data.get('tonnage', 0)
            volume = data.get('volume', 0)
            
            st.markdown(f"""
            <div style="background: rgba(30,30,30,0.8); border: 2px solid {color};
                        border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: {color}; font-size: 14px; font-weight: bold;">{label}</div>
                <div style="color: white; font-size: 20px; font-weight: bold; margin: 8px 0;">
                    {tonnage/1e6:.2f} Mt
                </div>
                <div style="color: rgba(255,255,255,0.6); font-size: 12px;">
                    {volume/1e6:.2f} Mm³
                </div>
            </div>
            """, unsafe_allow_html=True)
