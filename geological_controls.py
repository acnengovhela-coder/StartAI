"""
StratAI v4.0 - Leapfrog-Style Geological Model Controls
Advanced 3D model manipulation and surface editing
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Dict, List, Tuple, Optional
from scipy.interpolate import RBFInterpolator, griddata
from scipy.spatial import Delaunay, ConvexHull
import json

# =============================================================================
# SURFACE MODELING
# =============================================================================

class GeologicalSurface:
    """Class to represent and manipulate geological surfaces"""
    
    def __init__(self, name: str, surface_type: str = 'contact'):
        self.name = name
        self.surface_type = surface_type  # 'contact', 'fault', 'intrusion', 'vein'
        self.points = []  # Control points
        self.mesh = None
        self.visible = True
        self.color = '#c8ff00'
        self.opacity = 0.7
        self.locked = False
        
    def add_point(self, x: float, y: float, z: float):
        """Add a control point to the surface"""
        if not self.locked:
            self.points.append([x, y, z])
            
    def remove_point(self, index: int):
        """Remove a control point"""
        if not self.locked and 0 <= index < len(self.points):
            self.points.pop(index)
            
    def update_point(self, index: int, x: float, y: float, z: float):
        """Update a control point position"""
        if not self.locked and 0 <= index < len(self.points):
            self.points[index] = [x, y, z]
            
    def generate_mesh(self, resolution: int = 50):
        """Generate surface mesh from control points"""
        if len(self.points) < 3:
            return None
            
        points = np.array(self.points)
        
        # Create interpolation grid
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        
        x_grid = np.linspace(x_min, x_max, resolution)
        y_grid = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Interpolate Z values
        try:
            rbf = RBFInterpolator(points[:, :2], points[:, 2], kernel='thin_plate_spline')
            Z = rbf(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        except:
            Z = griddata(points[:, :2], points[:, 2], (X, Y), method='linear')
            
        self.mesh = {'X': X, 'Y': Y, 'Z': Z}
        return self.mesh
        
    def to_dict(self) -> Dict:
        """Serialize surface to dictionary"""
        return {
            'name': self.name,
            'surface_type': self.surface_type,
            'points': self.points,
            'visible': self.visible,
            'color': self.color,
            'opacity': self.opacity,
            'locked': self.locked
        }
        
    @classmethod
    def from_dict(cls, data: Dict) -> 'GeologicalSurface':
        """Create surface from dictionary"""
        surface = cls(data['name'], data.get('surface_type', 'contact'))
        surface.points = data.get('points', [])
        surface.visible = data.get('visible', True)
        surface.color = data.get('color', '#c8ff00')
        surface.opacity = data.get('opacity', 0.7)
        surface.locked = data.get('locked', False)
        return surface

# =============================================================================
# POLYGON AND STRING CONTROLS
# =============================================================================

class BoundaryPolygon:
    """Class to represent boundary polygons for model constraints"""
    
    def __init__(self, name: str, polygon_type: str = 'boundary'):
        self.name = name
        self.polygon_type = polygon_type  # 'boundary', 'exclusion', 'domain'
        self.vertices = []
        self.elevation = 0
        self.visible = True
        self.color = '#ff6b6b'
        self.closed = True
        
    def add_vertex(self, x: float, y: float):
        """Add a vertex to the polygon"""
        self.vertices.append([x, y])
        
    def remove_vertex(self, index: int):
        """Remove a vertex"""
        if 0 <= index < len(self.vertices):
            self.vertices.pop(index)
            
    def update_vertex(self, index: int, x: float, y: float):
        """Update vertex position"""
        if 0 <= index < len(self.vertices):
            self.vertices[index] = [x, y]
            
    def get_3d_vertices(self) -> np.ndarray:
        """Get vertices with elevation"""
        if not self.vertices:
            return np.array([])
        verts = np.array(self.vertices)
        z = np.full(len(verts), self.elevation)
        return np.column_stack([verts, z])
        
    def contains_point(self, x: float, y: float) -> bool:
        """Check if point is inside polygon"""
        if len(self.vertices) < 3:
            return False
            
        from matplotlib.path import Path
        path = Path(self.vertices)
        return path.contains_point([x, y])
        
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'polygon_type': self.polygon_type,
            'vertices': self.vertices,
            'elevation': self.elevation,
            'visible': self.visible,
            'color': self.color,
            'closed': self.closed
        }
        
    @classmethod
    def from_dict(cls, data: Dict) -> 'BoundaryPolygon':
        polygon = cls(data['name'], data.get('polygon_type', 'boundary'))
        polygon.vertices = data.get('vertices', [])
        polygon.elevation = data.get('elevation', 0)
        polygon.visible = data.get('visible', True)
        polygon.color = data.get('color', '#ff6b6b')
        polygon.closed = data.get('closed', True)
        return polygon

class PolylineString:
    """Class to represent polyline strings (faults, sections, etc.)"""
    
    def __init__(self, name: str, string_type: str = 'section'):
        self.name = name
        self.string_type = string_type  # 'section', 'fault', 'trend'
        self.points = []
        self.visible = True
        self.color = '#00bcd4'
        self.width = 3
        
    def add_point(self, x: float, y: float, z: float):
        """Add a point to the string"""
        self.points.append([x, y, z])
        
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'string_type': self.string_type,
            'points': self.points,
            'visible': self.visible,
            'color': self.color,
            'width': self.width
        }
        
    @classmethod
    def from_dict(cls, data: Dict) -> 'PolylineString':
        string = cls(data['name'], data.get('string_type', 'section'))
        string.points = data.get('points', [])
        string.visible = data.get('visible', True)
        string.color = data.get('color', '#00bcd4')
        string.width = data.get('width', 3)
        return string

# =============================================================================
# MODEL MANAGER
# =============================================================================

class GeologicalModelManager:
    """Manager class for geological model elements"""
    
    def __init__(self):
        self.surfaces: Dict[str, GeologicalSurface] = {}
        self.polygons: Dict[str, BoundaryPolygon] = {}
        self.strings: Dict[str, PolylineString] = {}
        self.active_element = None
        self.edit_mode = False
        
    def add_surface(self, name: str, surface_type: str = 'contact') -> GeologicalSurface:
        """Add a new surface"""
        surface = GeologicalSurface(name, surface_type)
        self.surfaces[name] = surface
        return surface
        
    def add_polygon(self, name: str, polygon_type: str = 'boundary') -> BoundaryPolygon:
        """Add a new polygon"""
        polygon = BoundaryPolygon(name, polygon_type)
        self.polygons[name] = polygon
        return polygon
        
    def add_string(self, name: str, string_type: str = 'section') -> PolylineString:
        """Add a new string"""
        string = PolylineString(name, string_type)
        self.strings[name] = string
        return string
        
    def remove_element(self, name: str):
        """Remove an element by name"""
        if name in self.surfaces:
            del self.surfaces[name]
        elif name in self.polygons:
            del self.polygons[name]
        elif name in self.strings:
            del self.strings[name]
            
    def to_dict(self) -> Dict:
        """Serialize all elements"""
        return {
            'surfaces': {k: v.to_dict() for k, v in self.surfaces.items()},
            'polygons': {k: v.to_dict() for k, v in self.polygons.items()},
            'strings': {k: v.to_dict() for k, v in self.strings.items()}
        }
        
    @classmethod
    def from_dict(cls, data: Dict) -> 'GeologicalModelManager':
        """Load from dictionary"""
        manager = cls()
        
        for name, surf_data in data.get('surfaces', {}).items():
            manager.surfaces[name] = GeologicalSurface.from_dict(surf_data)
            
        for name, poly_data in data.get('polygons', {}).items():
            manager.polygons[name] = BoundaryPolygon.from_dict(poly_data)
            
        for name, str_data in data.get('strings', {}).items():
            manager.strings[name] = PolylineString.from_dict(str_data)
            
        return manager

# =============================================================================
# VISUALIZATION
# =============================================================================

def create_model_figure(
    manager: GeologicalModelManager,
    drillhole_df: Optional[pd.DataFrame] = None,
    show_drillholes: bool = True,
    show_surfaces: bool = True,
    show_polygons: bool = True,
    show_strings: bool = True,
    z_exaggeration: float = 1.0
) -> go.Figure:
    """Create interactive 3D figure with all model elements"""
    fig = go.Figure()
    
    # Add drillholes
    if show_drillholes and drillhole_df is not None:
        x_col = next((c for c in drillhole_df.columns if c.upper() in ['X', 'EASTING']), None)
        y_col = next((c for c in drillhole_df.columns if c.upper() in ['Y', 'NORTHING']), None)
        z_col = next((c for c in drillhole_df.columns if c.upper() in ['Z', 'ELEVATION', 'RL']), None)
        
        if all([x_col, y_col, z_col]):
            fig.add_trace(go.Scatter3d(
                x=drillhole_df[x_col],
                y=drillhole_df[y_col],
                z=drillhole_df[z_col] * z_exaggeration,
                mode='markers',
                name='Drillholes',
                marker=dict(size=5, color='#c8ff00', symbol='diamond'),
                hovertemplate='X: %{x:.0f}<br>Y: %{y:.0f}<br>Z: %{z:.0f}<extra></extra>'
            ))
    
    # Add surfaces
    if show_surfaces:
        for name, surface in manager.surfaces.items():
            if surface.visible and surface.mesh is not None:
                mesh = surface.mesh
                fig.add_trace(go.Surface(
                    x=mesh['X'],
                    y=mesh['Y'],
                    z=mesh['Z'] * z_exaggeration,
                    name=name,
                    colorscale=[[0, surface.color], [1, surface.color]],
                    opacity=surface.opacity,
                    showscale=False,
                    hovertemplate=f'{name}<br>X: %{{x:.0f}}<br>Y: %{{y:.0f}}<br>Z: %{{z:.0f}}<extra></extra>'
                ))
                
                # Add control points
                if surface.points:
                    pts = np.array(surface.points)
                    fig.add_trace(go.Scatter3d(
                        x=pts[:, 0],
                        y=pts[:, 1],
                        z=pts[:, 2] * z_exaggeration,
                        mode='markers',
                        name=f'{name} Points',
                        marker=dict(size=8, color='white', symbol='circle', 
                                   line=dict(color=surface.color, width=2)),
                        showlegend=False
                    ))
    
    # Add polygons
    if show_polygons:
        for name, polygon in manager.polygons.items():
            if polygon.visible and polygon.vertices:
                verts = polygon.get_3d_vertices()
                if polygon.closed:
                    verts = np.vstack([verts, verts[0]])
                    
                fig.add_trace(go.Scatter3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2] * z_exaggeration,
                    mode='lines+markers',
                    name=name,
                    line=dict(color=polygon.color, width=4),
                    marker=dict(size=6, color=polygon.color),
                    hovertemplate=f'{name}<br>X: %{{x:.0f}}<br>Y: %{{y:.0f}}<extra></extra>'
                ))
    
    # Add strings
    if show_strings:
        for name, string in manager.strings.items():
            if string.visible and string.points:
                pts = np.array(string.points)
                fig.add_trace(go.Scatter3d(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2] * z_exaggeration,
                    mode='lines+markers',
                    name=name,
                    line=dict(color=string.color, width=string.width),
                    marker=dict(size=4, color=string.color),
                    hovertemplate=f'{name}<br>X: %{{x:.0f}}<br>Y: %{{y:.0f}}<br>Z: %{{z:.0f}}<extra></extra>'
                ))
    
    # Update layout
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)', backgroundcolor='rgba(30,30,30,0.8)', 
                      gridcolor='rgba(255,255,255,0.1)', showbackground=True),
            yaxis=dict(title='Northing (m)', backgroundcolor='rgba(30,30,30,0.8)', 
                      gridcolor='rgba(255,255,255,0.1)', showbackground=True),
            zaxis=dict(title='Elevation (m)', backgroundcolor='rgba(30,30,30,0.8)', 
                      gridcolor='rgba(255,255,255,0.1)', showbackground=True),
            bgcolor='rgba(20,20,20,0.9)',
            aspectmode='data',
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.5, y=1.5, z=1.2)
            )
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(
            x=0.02, y=0.98,
            bgcolor='rgba(30,30,30,0.8)',
            bordercolor='rgba(200,255,0,0.3)',
            borderwidth=1
        ),
        title=dict(
            text='3D Geological Model',
            font=dict(color='#c8ff00', size=16)
        )
    )
    
    return fig

# =============================================================================
# UI COMPONENTS
# =============================================================================

def render_model_controls_panel(manager: GeologicalModelManager) -> None:
    """Render Leapfrog-style control panel"""
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.95) 0%, rgba(20,20,20,0.98) 100%);
                backdrop-filter: blur(15px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 16px; padding: 20px; margin-bottom: 16px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.3);">
        <h3 style="color: #c8ff00; margin: 0 0 16px 0;">🎛️ Model Controls</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Control tabs
    ctrl_tabs = st.tabs(["📐 Surfaces", "🔷 Polygons", "📏 Strings", "⚙️ Settings"])
    
    # Surfaces tab
    with ctrl_tabs[0]:
        render_surfaces_controls(manager)
    
    # Polygons tab
    with ctrl_tabs[1]:
        render_polygons_controls(manager)
    
    # Strings tab
    with ctrl_tabs[2]:
        render_strings_controls(manager)
    
    # Settings tab
    with ctrl_tabs[3]:
        render_model_settings()

def render_surfaces_controls(manager: GeologicalModelManager) -> None:
    """Render surface controls"""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        new_surface_name = st.text_input("Surface Name", key="new_surface_name")
    with col2:
        surface_type = st.selectbox("Type", ['contact', 'fault', 'intrusion', 'vein'], key="surface_type")
    
    if st.button("➕ Add Surface", key="add_surface"):
        if new_surface_name and new_surface_name not in manager.surfaces:
            manager.add_surface(new_surface_name, surface_type)
            st.success(f"Surface '{new_surface_name}' created")
            st.rerun()
    
    st.markdown("---")
    st.markdown("**Existing Surfaces:**")
    
    for name, surface in manager.surfaces.items():
        with st.expander(f"📐 {name} ({surface.surface_type})", expanded=False):
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                surface.visible = st.checkbox("Visible", value=surface.visible, key=f"vis_{name}")
            with col2:
                surface.locked = st.checkbox("Locked", value=surface.locked, key=f"lock_{name}")
            with col3:
                surface.color = st.color_picker("Color", value=surface.color, key=f"color_{name}")
            
            surface.opacity = st.slider("Opacity", 0.1, 1.0, surface.opacity, key=f"opacity_{name}")
            
            st.markdown(f"**Control Points:** {len(surface.points)}")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 Regenerate Mesh", key=f"regen_{name}"):
                    surface.generate_mesh()
                    st.success("Mesh regenerated")
            with col2:
                if st.button("🗑️ Delete", key=f"del_{name}"):
                    manager.remove_element(name)
                    st.rerun()

def render_polygons_controls(manager: GeologicalModelManager) -> None:
    """Render polygon controls"""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        new_poly_name = st.text_input("Polygon Name", key="new_poly_name")
    with col2:
        poly_type = st.selectbox("Type", ['boundary', 'exclusion', 'domain'], key="poly_type")
    
    if st.button("➕ Add Polygon", key="add_polygon"):
        if new_poly_name and new_poly_name not in manager.polygons:
            manager.add_polygon(new_poly_name, poly_type)
            st.success(f"Polygon '{new_poly_name}' created")
            st.rerun()
    
    st.markdown("---")
    st.markdown("**Existing Polygons:**")
    
    for name, polygon in manager.polygons.items():
        with st.expander(f"🔷 {name} ({polygon.polygon_type})", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                polygon.visible = st.checkbox("Visible", value=polygon.visible, key=f"pvis_{name}")
            with col2:
                polygon.color = st.color_picker("Color", value=polygon.color, key=f"pcolor_{name}")
            
            polygon.elevation = st.number_input("Elevation (m)", value=polygon.elevation, key=f"pelev_{name}")
            
            st.markdown(f"**Vertices:** {len(polygon.vertices)}")
            
            if st.button("🗑️ Delete", key=f"pdel_{name}"):
                manager.remove_element(name)
                st.rerun()

def render_strings_controls(manager: GeologicalModelManager) -> None:
    """Render string controls"""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        new_string_name = st.text_input("String Name", key="new_string_name")
    with col2:
        string_type = st.selectbox("Type", ['section', 'fault', 'trend'], key="string_type")
    
    if st.button("➕ Add String", key="add_string"):
        if new_string_name and new_string_name not in manager.strings:
            manager.add_string(new_string_name, string_type)
            st.success(f"String '{new_string_name}' created")
            st.rerun()
    
    st.markdown("---")
    st.markdown("**Existing Strings:**")
    
    for name, string in manager.strings.items():
        with st.expander(f"📏 {name} ({string.string_type})", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                string.visible = st.checkbox("Visible", value=string.visible, key=f"svis_{name}")
            with col2:
                string.color = st.color_picker("Color", value=string.color, key=f"scolor_{name}")
            
            string.width = st.slider("Width", 1, 10, string.width, key=f"swidth_{name}")
            
            st.markdown(f"**Points:** {len(string.points)}")
            
            if st.button("🗑️ Delete", key=f"sdel_{name}"):
                manager.remove_element(name)
                st.rerun()

def render_model_settings() -> Dict:
    """Render model settings and return configuration"""
    
    st.markdown("**Display Settings**")
    
    show_drillholes = st.checkbox("Show Drillholes", value=True, key="show_dh")
    show_surfaces = st.checkbox("Show Surfaces", value=True, key="show_surf")
    show_polygons = st.checkbox("Show Polygons", value=True, key="show_poly")
    show_strings = st.checkbox("Show Strings", value=True, key="show_str")
    
    z_exaggeration = st.slider("Z Exaggeration", 0.5, 5.0, 1.0, key="z_exag")
    
    st.markdown("---")
    st.markdown("**Interpolation Settings**")
    
    interp_method = st.selectbox("Method", ['RBF (Thin Plate)', 'RBF (Multiquadric)', 'Linear'], key="interp_method")
    resolution = st.slider("Surface Resolution", 20, 100, 50, key="surf_res")
    
    return {
        'show_drillholes': show_drillholes,
        'show_surfaces': show_surfaces,
        'show_polygons': show_polygons,
        'show_strings': show_strings,
        'z_exaggeration': z_exaggeration,
        'interp_method': interp_method,
        'resolution': resolution
    }

def render_view_controls() -> Dict:
    """Render 3D view control buttons"""
    
    st.markdown("""
    <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 8px; padding: 12px; margin-bottom: 12px;">
        <span style="color: #c8ff00; font-weight: bold;">🎮 View Controls</span>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        view_mode = st.radio("View", ["3D", "Plan", "Section"], horizontal=True, key="view_mode")
    with col2:
        if st.button("🔄 Reset View"):
            st.session_state['reset_view'] = True
    with col3:
        if st.button("📸 Screenshot"):
            st.session_state['take_screenshot'] = True
    with col4:
        if st.button("🔍 Fit to Data"):
            st.session_state['fit_view'] = True
    
    return {'view_mode': view_mode}

def render_legend(manager: GeologicalModelManager) -> None:
    """Render model legend"""
    
    st.markdown("""
    <div style="background: rgba(30,30,30,0.9); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 8px; padding: 12px;">
        <div style="color: #c8ff00; font-weight: bold; margin-bottom: 8px;">📋 Legend</div>
    """, unsafe_allow_html=True)
    
    # Drillholes
    st.markdown("""
        <div style="display: flex; align-items: center; margin: 4px 0;">
            <div style="width: 16px; height: 16px; background: #c8ff00; border-radius: 50%; margin-right: 8px;"></div>
            <span style="color: white;">Drillholes</span>
        </div>
    """, unsafe_allow_html=True)
    
    # Surfaces
    for name, surface in manager.surfaces.items():
        if surface.visible:
            st.markdown(f"""
                <div style="display: flex; align-items: center; margin: 4px 0;">
                    <div style="width: 16px; height: 16px; background: {surface.color}; opacity: {surface.opacity}; margin-right: 8px;"></div>
                    <span style="color: white;">{name}</span>
                </div>
            """, unsafe_allow_html=True)
    
    # Polygons
    for name, polygon in manager.polygons.items():
        if polygon.visible:
            st.markdown(f"""
                <div style="display: flex; align-items: center; margin: 4px 0;">
                    <div style="width: 16px; height: 3px; background: {polygon.color}; margin-right: 8px;"></div>
                    <span style="color: white;">{name}</span>
                </div>
            """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
