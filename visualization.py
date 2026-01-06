"""
StratAI Visualization Module
Full 3D visualization with controls, dynamic updates, and polygon/string support
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import Rbf, griddata
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

@dataclass
class VisualizationConfig:
    """Configuration for 3D visualization"""
    show_drillholes: bool = True
    show_surfaces: bool = True
    show_structure: bool = True
    show_labels: bool = False
    color_by: str = "Thickness"
    colorscale: str = "Viridis"
    point_size: int = 8
    surface_opacity: float = 0.7
    exaggeration_z: float = 1.0
    camera_eye: Dict = None
    
    def __post_init__(self):
        if self.camera_eye is None:
            self.camera_eye = {'x': 1.5, 'y': 1.5, 'z': 1.2}


class Visualization3D:
    """3D visualization engine for geological data"""
    
    # South32-inspired color palette
    COLORS = {
        'primary': '#c8ff00',      # Lime green
        'secondary': '#00c8ff',    # Cyan
        'background': '#1a1a1a',   # Dark
        'surface': '#2a2a2a',      # Slightly lighter
        'text': '#ffffff',         # White
        'grid': '#333333',         # Grid lines
        'measured': '#00c853',     # Green
        'indicated': '#ffab00',    # Amber
        'inferred': '#ff5252'      # Red
    }
    
    COLORSCALES = {
        'Thickness': 'Viridis',
        'Elevation': 'RdYlBu',
        'Grade': 'YlOrRd',
        'Classification': [[0, '#ff5252'], [0.5, '#ffab00'], [1, '#00c853']]
    }
    
    def __init__(self, config: Optional[VisualizationConfig] = None):
        self.config = config or VisualizationConfig()
        self.fig = None
    
    def create_3d_model(
        self,
        df: pd.DataFrame,
        seam_name: Optional[str] = None,
        structure_data: Optional[Dict] = None,
        highlight_filter: Optional[str] = None
    ) -> go.Figure:
        """Create interactive 3D geological model"""
        
        # Filter by seam if specified
        if seam_name and 'Lithology' in df.columns:
            seam_df = df[df['Lithology'] == seam_name].copy()
        else:
            seam_df = df.copy()
        
        if len(seam_df) == 0:
            return self._create_empty_figure("No data to display")
        
        # Create figure
        fig = go.Figure()
        
        # Add drillhole traces
        if self.config.show_drillholes:
            fig = self._add_drillhole_traces(fig, seam_df, highlight_filter)
        
        # Add interpolated surfaces
        if self.config.show_surfaces and len(seam_df) >= 4:
            fig = self._add_surfaces(fig, seam_df)
        
        # Add structure (polygons, strings)
        if self.config.show_structure and structure_data:
            fig = self._add_structure(fig, structure_data)
        
        # Update layout
        fig = self._update_layout(fig, seam_df)
        
        self.fig = fig
        return fig
    
    def _add_drillhole_traces(
        self,
        fig: go.Figure,
        df: pd.DataFrame,
        highlight_filter: Optional[str] = None
    ) -> go.Figure:
        """Add drillhole intersection points"""
        
        # Determine color values
        if self.config.color_by in df.columns:
            color_values = df[self.config.color_by]
            colorscale = self.COLORSCALES.get(self.config.color_by, 'Viridis')
        else:
            color_values = df.get('Thickness', np.ones(len(df)))
            colorscale = 'Viridis'
        
        # Calculate Z coordinates (midpoint of interval)
        if 'Roof_Elevation' in df.columns and 'Floor_Elevation' in df.columns:
            z_coords = (df['Roof_Elevation'] + df['Floor_Elevation']) / 2
        elif 'Z' in df.columns and 'From' in df.columns and 'To' in df.columns:
            z_coords = df['Z'] - (df['From'] + df['To']) / 2
        else:
            z_coords = df.get('Z', np.zeros(len(df)))
        
        # Apply Z exaggeration
        z_coords = z_coords * self.config.exaggeration_z
        
        # Highlight filter
        if highlight_filter:
            mask = df['Lithology'].str.contains(highlight_filter, case=False, na=False)
            sizes = np.where(mask, self.config.point_size * 2, self.config.point_size)
        else:
            sizes = self.config.point_size
        
        # Create hover text
        hover_text = []
        for _, row in df.iterrows():
            text = f"<b>{row.get('HoleID', 'Unknown')}</b><br>"
            text += f"X: {row.get('X', 0):.1f}<br>"
            text += f"Y: {row.get('Y', 0):.1f}<br>"
            if 'Thickness' in row:
                text += f"Thickness: {row['Thickness']:.2f}m<br>"
            if 'Lithology' in row:
                text += f"Lithology: {row['Lithology']}"
            hover_text.append(text)
        
        # Add scatter3d trace
        fig.add_trace(go.Scatter3d(
            x=df['X'],
            y=df['Y'],
            z=z_coords,
            mode='markers',
            marker=dict(
                size=sizes,
                color=color_values,
                colorscale=colorscale,
                colorbar=dict(
                    title=self.config.color_by,
                    titleside='right',
                    tickfont=dict(color='white'),
                    titlefont=dict(color='white')
                ),
                line=dict(width=1, color='white')
            ),
            text=hover_text,
            hoverinfo='text',
            name='Drillhole Intersections'
        ))
        
        # Add labels if enabled
        if self.config.show_labels:
            fig.add_trace(go.Scatter3d(
                x=df['X'],
                y=df['Y'],
                z=z_coords + 5,
                mode='text',
                text=df['HoleID'],
                textfont=dict(size=8, color='white'),
                hoverinfo='none',
                name='Labels'
            ))
        
        return fig
    
    def _add_surfaces(self, fig: go.Figure, df: pd.DataFrame) -> go.Figure:
        """Add interpolated roof and floor surfaces"""
        
        try:
            # Create grid for interpolation
            x_min, x_max = df['X'].min(), df['X'].max()
            y_min, y_max = df['Y'].min(), df['Y'].max()
            
            # Add padding
            x_pad = (x_max - x_min) * 0.1
            y_pad = (y_max - y_min) * 0.1
            
            xi = np.linspace(x_min - x_pad, x_max + x_pad, 30)
            yi = np.linspace(y_min - y_pad, y_max + y_pad, 30)
            xi, yi = np.meshgrid(xi, yi)
            
            # Interpolate roof surface
            if 'Roof_Elevation' in df.columns:
                try:
                    rbf_roof = Rbf(df['X'], df['Y'], df['Roof_Elevation'], function='thin_plate')
                    zi_roof = rbf_roof(xi, yi) * self.config.exaggeration_z
                    
                    fig.add_trace(go.Surface(
                        x=xi,
                        y=yi,
                        z=zi_roof,
                        colorscale=[[0, 'rgba(200,255,0,0.3)'], [1, 'rgba(200,255,0,0.6)']],
                        opacity=self.config.surface_opacity,
                        showscale=False,
                        name='Roof Surface',
                        hovertemplate='Roof<br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<extra></extra>'
                    ))
                except Exception as e:
                    pass
            
            # Interpolate floor surface
            if 'Floor_Elevation' in df.columns:
                try:
                    rbf_floor = Rbf(df['X'], df['Y'], df['Floor_Elevation'], function='thin_plate')
                    zi_floor = rbf_floor(xi, yi) * self.config.exaggeration_z
                    
                    fig.add_trace(go.Surface(
                        x=xi,
                        y=yi,
                        z=zi_floor,
                        colorscale=[[0, 'rgba(0,200,255,0.3)'], [1, 'rgba(0,200,255,0.6)']],
                        opacity=self.config.surface_opacity * 0.8,
                        showscale=False,
                        name='Floor Surface',
                        hovertemplate='Floor<br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<extra></extra>'
                    ))
                except Exception as e:
                    pass
        
        except Exception as e:
            st.warning(f"Could not create surfaces: {str(e)}")
        
        return fig
    
    def _add_structure(self, fig: go.Figure, structure_data: Dict) -> go.Figure:
        """Add structure data (polylines, polygons)"""
        
        polylines = structure_data.get('polylines', [])
        
        for i, polyline in enumerate(polylines):
            if len(polyline) < 2:
                continue
            
            x_coords = [p.get('x', 0) for p in polyline]
            y_coords = [p.get('y', 0) for p in polyline]
            z_coords = [p.get('z', 0) * self.config.exaggeration_z for p in polyline]
            
            # Close polygon if first and last points are close
            if len(polyline) > 2:
                dist = np.sqrt(
                    (x_coords[0] - x_coords[-1])**2 + 
                    (y_coords[0] - y_coords[-1])**2
                )
                if dist < 10:  # Close polygon
                    x_coords.append(x_coords[0])
                    y_coords.append(y_coords[0])
                    z_coords.append(z_coords[0])
            
            fig.add_trace(go.Scatter3d(
                x=x_coords,
                y=y_coords,
                z=z_coords,
                mode='lines',
                line=dict(
                    color=self.COLORS['secondary'],
                    width=3
                ),
                name=f'Structure {i+1}',
                hoverinfo='name'
            ))
        
        # Add standalone points
        points = structure_data.get('points', [])
        if points:
            fig.add_trace(go.Scatter3d(
                x=[p.get('x', 0) for p in points],
                y=[p.get('y', 0) for p in points],
                z=[p.get('z', 0) * self.config.exaggeration_z for p in points],
                mode='markers',
                marker=dict(
                    size=4,
                    color=self.COLORS['secondary'],
                    symbol='diamond'
                ),
                name='Structure Points'
            ))
        
        return fig
    
    def _update_layout(self, fig: go.Figure, df: pd.DataFrame) -> go.Figure:
        """Update figure layout with dark theme"""
        
        # Calculate axis ranges
        x_range = [df['X'].min(), df['X'].max()]
        y_range = [df['Y'].min(), df['Y'].max()]
        
        if 'Roof_Elevation' in df.columns:
            z_min = df['Floor_Elevation'].min() if 'Floor_Elevation' in df.columns else df['Roof_Elevation'].min() - 20
            z_max = df['Roof_Elevation'].max()
        else:
            z_min = df['Z'].min() - 50 if 'Z' in df.columns else 0
            z_max = df['Z'].max() if 'Z' in df.columns else 100
        
        z_range = [z_min * self.config.exaggeration_z, z_max * self.config.exaggeration_z]
        
        fig.update_layout(
            scene=dict(
                xaxis=dict(
                    title='Easting (m)',
                    backgroundcolor=self.COLORS['background'],
                    gridcolor=self.COLORS['grid'],
                    showbackground=True,
                    range=x_range,
                    titlefont=dict(color='white'),
                    tickfont=dict(color='white')
                ),
                yaxis=dict(
                    title='Northing (m)',
                    backgroundcolor=self.COLORS['background'],
                    gridcolor=self.COLORS['grid'],
                    showbackground=True,
                    range=y_range,
                    titlefont=dict(color='white'),
                    tickfont=dict(color='white')
                ),
                zaxis=dict(
                    title='Elevation (m)',
                    backgroundcolor=self.COLORS['background'],
                    gridcolor=self.COLORS['grid'],
                    showbackground=True,
                    range=z_range,
                    titlefont=dict(color='white'),
                    tickfont=dict(color='white')
                ),
                camera=dict(eye=self.config.camera_eye),
                aspectmode='manual',
                aspectratio=dict(x=1, y=1, z=0.5)
            ),
            paper_bgcolor=self.COLORS['background'],
            plot_bgcolor=self.COLORS['background'],
            font=dict(color='white'),
            margin=dict(l=0, r=0, t=40, b=0),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor='rgba(0,0,0,0.5)',
                font=dict(color='white')
            ),
            title=dict(
                text='3D Geological Model',
                font=dict(color=self.COLORS['primary'], size=16)
            )
        )
        
        return fig
    
    def _create_empty_figure(self, message: str) -> go.Figure:
        """Create empty figure with message"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color='white')
        )
        fig.update_layout(
            paper_bgcolor=self.COLORS['background'],
            plot_bgcolor=self.COLORS['background']
        )
        return fig
    
    def create_cross_section(
        self,
        df: pd.DataFrame,
        section_y: float,
        tolerance: float = 50
    ) -> go.Figure:
        """Create 2D cross-section view"""
        
        # Filter points near section line
        section_df = df[abs(df['Y'] - section_y) <= tolerance].copy()
        
        if len(section_df) == 0:
            return self._create_empty_figure("No data near section line")
        
        fig = go.Figure()
        
        # Add roof line
        if 'Roof_Elevation' in section_df.columns:
            section_df_sorted = section_df.sort_values('X')
            fig.add_trace(go.Scatter(
                x=section_df_sorted['X'],
                y=section_df_sorted['Roof_Elevation'],
                mode='lines+markers',
                name='Roof',
                line=dict(color=self.COLORS['primary'], width=2),
                marker=dict(size=8)
            ))
        
        # Add floor line
        if 'Floor_Elevation' in section_df.columns:
            fig.add_trace(go.Scatter(
                x=section_df_sorted['X'],
                y=section_df_sorted['Floor_Elevation'],
                mode='lines+markers',
                name='Floor',
                line=dict(color=self.COLORS['secondary'], width=2),
                marker=dict(size=8)
            ))
        
        # Fill between
        if 'Roof_Elevation' in section_df.columns and 'Floor_Elevation' in section_df.columns:
            fig.add_trace(go.Scatter(
                x=list(section_df_sorted['X']) + list(section_df_sorted['X'][::-1]),
                y=list(section_df_sorted['Roof_Elevation']) + list(section_df_sorted['Floor_Elevation'][::-1]),
                fill='toself',
                fillcolor='rgba(200,255,0,0.2)',
                line=dict(color='rgba(0,0,0,0)'),
                name='Seam'
            ))
        
        fig.update_layout(
            title=f'Cross Section at Y = {section_y:.0f}m',
            xaxis_title='Easting (m)',
            yaxis_title='Elevation (m)',
            paper_bgcolor=self.COLORS['background'],
            plot_bgcolor=self.COLORS['surface'],
            font=dict(color='white'),
            yaxis=dict(scaleanchor='x', scaleratio=1)
        )
        
        return fig
    
    def create_thickness_map(self, df: pd.DataFrame) -> go.Figure:
        """Create plan view thickness contour map"""
        
        if 'Thickness' not in df.columns or len(df) < 4:
            return self._create_empty_figure("Insufficient data for thickness map")
        
        # Create grid
        x_min, x_max = df['X'].min(), df['X'].max()
        y_min, y_max = df['Y'].min(), df['Y'].max()
        
        xi = np.linspace(x_min, x_max, 50)
        yi = np.linspace(y_min, y_max, 50)
        xi, yi = np.meshgrid(xi, yi)
        
        # Interpolate thickness
        try:
            zi = griddata(
                (df['X'], df['Y']),
                df['Thickness'],
                (xi, yi),
                method='cubic'
            )
        except:
            zi = griddata(
                (df['X'], df['Y']),
                df['Thickness'],
                (xi, yi),
                method='linear'
            )
        
        fig = go.Figure()
        
        # Add contour
        fig.add_trace(go.Contour(
            x=xi[0],
            y=yi[:, 0],
            z=zi,
            colorscale='Viridis',
            contours=dict(
                showlabels=True,
                labelfont=dict(size=10, color='white')
            ),
            colorbar=dict(
                title='Thickness (m)',
                titleside='right',
                tickfont=dict(color='white'),
                titlefont=dict(color='white')
            )
        ))
        
        # Add drillhole points
        fig.add_trace(go.Scatter(
            x=df['X'],
            y=df['Y'],
            mode='markers',
            marker=dict(
                size=10,
                color='white',
                line=dict(width=2, color='black')
            ),
            text=df['HoleID'],
            hovertemplate='%{text}<br>Thickness: %{customdata:.2f}m<extra></extra>',
            customdata=df['Thickness'],
            name='Drillholes'
        ))
        
        fig.update_layout(
            title='Thickness Contour Map',
            xaxis_title='Easting (m)',
            yaxis_title='Northing (m)',
            paper_bgcolor=self.COLORS['background'],
            plot_bgcolor=self.COLORS['surface'],
            font=dict(color='white'),
            yaxis=dict(scaleanchor='x', scaleratio=1)
        )
        
        return fig


def render_visualization_controls(config: VisualizationConfig) -> VisualizationConfig:
    """Render visualization control panel"""
    
    st.markdown("### 🎮 Visualization Controls")
    
    col1, col2 = st.columns(2)
    
    with col1:
        config.show_drillholes = st.checkbox("Show Drillholes", value=config.show_drillholes)
        config.show_surfaces = st.checkbox("Show Surfaces", value=config.show_surfaces)
        config.show_structure = st.checkbox("Show Structure", value=config.show_structure)
        config.show_labels = st.checkbox("Show Labels", value=config.show_labels)
    
    with col2:
        config.color_by = st.selectbox(
            "Color By",
            options=["Thickness", "Elevation", "Grade", "Classification"],
            index=0
        )
        config.colorscale = st.selectbox(
            "Color Scale",
            options=["Viridis", "Plasma", "RdYlBu", "YlOrRd", "Blues"],
            index=0
        )
    
    st.markdown("**Display Settings**")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        config.point_size = st.slider("Point Size", 4, 20, config.point_size)
    with col2:
        config.surface_opacity = st.slider("Surface Opacity", 0.1, 1.0, config.surface_opacity)
    with col3:
        config.exaggeration_z = st.slider("Z Exaggeration", 0.5, 5.0, config.exaggeration_z)
    
    return config


def render_3d_viewer(
    df: pd.DataFrame,
    config: VisualizationConfig,
    structure_data: Optional[Dict] = None,
    seam_name: Optional[str] = None,
    highlight_filter: Optional[str] = None
):
    """Render the main 3D viewer with controls"""
    
    viz = Visualization3D(config)
    
    # Create the 3D model
    fig = viz.create_3d_model(
        df=df,
        seam_name=seam_name,
        structure_data=structure_data,
        highlight_filter=highlight_filter
    )
    
    # Display with full width
    st.plotly_chart(fig, use_container_width=True, config={
        'displayModeBar': True,
        'displaylogo': False,
        'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
        'modeBarButtonsToRemove': ['lasso2d', 'select2d']
    })
