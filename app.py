"""
StratAI - Stratiform Deposit Resource Estimation Solution
=========================================================
A market-ready application for geologists to model stratiform deposits (Coal/Iron Ore),
visualize them in 3D, and generate JORC/SAMREC compliant PDF reports.

Author: StratAI Development Team
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import distance
import plotly.graph_objects as go
from fpdf import FPDF
import io
from datetime import datetime
import base64

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="StratAI - Resource Estimation",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS FOR MARKET-READY APPEARANCE
# =============================================================================
st.markdown("""
<style>
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }
    
    /* Header styling */
    .stApp header {
        background-color: transparent;
    }
    
    /* Metric cards styling */
    div[data-testid="metric-container"] {
        background-color: #1e3a5f;
        border: 1px solid #2d5a87;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    div[data-testid="metric-container"] label {
        color: #8bb8e8 !important;
        font-weight: 600;
    }
    
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.8rem !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0e1117;
        border-right: 1px solid #2d5a87;
    }
    
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #8bb8e8;
    }
    
    /* Button styling */
    .stButton > button {
        background-color: #2d5a87;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background-color: #3d7ab7;
        box-shadow: 0 4px 12px rgba(45, 90, 135, 0.4);
    }
    
    /* Download button styling */
    .stDownloadButton > button {
        background-color: #28a745;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    
    .stDownloadButton > button:hover {
        background-color: #34ce57;
    }
    
    /* File uploader styling */
    div[data-testid="stFileUploader"] {
        border: 2px dashed #2d5a87;
        border-radius: 10px;
        padding: 10px;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #1e3a5f;
        border-radius: 8px;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #1e3a5f;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #8bb8e8;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #2d5a87;
        color: white;
    }
    
    /* Info boxes */
    .info-box {
        background-color: #1e3a5f;
        border-left: 4px solid #2d5a87;
        padding: 15px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
    }
    
    /* Classification badges */
    .classification-measured {
        background-color: #28a745;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
    }
    
    .classification-indicated {
        background-color: #ffc107;
        color: black;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
    }
    
    .classification-inferred {
        background-color: #dc3545;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
    }
    
    /* Data table styling */
    .dataframe {
        border: 1px solid #2d5a87 !important;
    }
    
    /* Success/Warning/Error messages */
    .stSuccess, .stWarning, .stError {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_sample_data():
    """
    Generate sample drillhole data for demonstration purposes.
    This represents a typical stratiform coal deposit with multiple seams.
    """
    np.random.seed(42)
    
    # Generate drillhole locations in a grid pattern with some randomness
    n_holes = 25
    x_base = np.linspace(1000, 3000, 5)
    y_base = np.linspace(1000, 3000, 5)
    
    data = []
    hole_id = 1
    
    for x in x_base:
        for y in y_base:
            # Add some randomness to positions
            x_pos = x + np.random.uniform(-50, 50)
            y_pos = y + np.random.uniform(-50, 50)
            
            # Collar elevation varies with topography (simulated)
            z_collar = 500 + 0.05 * (x_pos - 2000) + 0.03 * (y_pos - 2000) + np.random.uniform(-10, 10)
            
            # Seam 1 - Upper Coal Seam
            from_1 = 20 + np.random.uniform(-2, 2)
            to_1 = from_1 + 3 + np.random.uniform(-0.5, 0.5)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_1, to_1, "COAL_SEAM_1"])
            
            # Interburden
            from_ib = to_1
            to_ib = from_ib + 15 + np.random.uniform(-2, 2)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_ib, to_ib, "SANDSTONE"])
            
            # Seam 2 - Main Coal Seam
            from_2 = to_ib
            to_2 = from_2 + 5 + np.random.uniform(-0.8, 0.8)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_2, to_2, "COAL_SEAM_2"])
            
            # Seam 3 - Lower Coal Seam
            from_3 = to_2 + 8 + np.random.uniform(-1, 1)
            to_3 = from_3 + 2.5 + np.random.uniform(-0.3, 0.3)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_3, to_3, "COAL_SEAM_3"])
            
            # Iron Ore Layer (for demonstration)
            from_fe = to_3 + 5 + np.random.uniform(-1, 1)
            to_fe = from_fe + 4 + np.random.uniform(-0.5, 0.5)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_fe, to_fe, "IRON_ORE"])
            
            hole_id += 1
    
    df = pd.DataFrame(data, columns=['HoleID', 'X', 'Y', 'Z', 'From', 'To', 'Lithology'])
    return df


def calculate_drillhole_spacing(df):
    """
    Calculate the average distance between drillholes.
    This is a key metric for resource classification under JORC/SAMREC codes.
    
    Geological Logic:
    - Closer spacing = higher confidence in geological continuity
    - JORC Code requires demonstration of geological and grade continuity
    """
    # Get unique collar positions
    collars = df.groupby('HoleID')[['X', 'Y']].first().values
    
    if len(collars) < 2:
        return 0
    
    # Calculate pairwise distances
    distances = distance.pdist(collars)
    
    # Return average of nearest neighbor distances for each hole
    dist_matrix = distance.squareform(distances)
    np.fill_diagonal(dist_matrix, np.inf)
    nearest_distances = np.min(dist_matrix, axis=1)
    
    return np.mean(nearest_distances)


def classify_resource(avg_distance):
    """
    Classify resources based on drillhole spacing.
    
    JORC/SAMREC Classification Guidelines (Rule of Thumb for Stratiform Deposits):
    - MEASURED: High confidence, typically <250m spacing
    - INDICATED: Reasonable confidence, typically 250-500m spacing
    - INFERRED: Low confidence, typically >500m spacing
    
    Note: Actual classification requires Competent Person judgment considering
    geological complexity, grade variability, and structural controls.
    """
    if avg_distance < 250:
        return "MEASURED", "#28a745"
    elif avg_distance <= 500:
        return "INDICATED", "#ffc107"
    else:
        return "INFERRED", "#dc3545"


def interpolate_surface(x, y, z, grid_resolution=50):
    """
    Interpolate a surface from scattered drillhole data using cubic interpolation.
    
    Geological Logic:
    - Stratiform deposits have relatively continuous layers
    - Cubic interpolation provides smooth surfaces suitable for coal/iron ore seams
    - Grid resolution affects detail vs. computation time
    """
    # Create grid
    xi = np.linspace(x.min(), x.max(), grid_resolution)
    yi = np.linspace(y.min(), y.max(), grid_resolution)
    xi, yi = np.meshgrid(xi, yi)
    
    # Interpolate using cubic method, fall back to linear for edge cases
    try:
        zi = griddata((x, y), z, (xi, yi), method='cubic')
        # Fill NaN values with linear interpolation
        zi_linear = griddata((x, y), z, (xi, yi), method='linear')
        zi = np.where(np.isnan(zi), zi_linear, zi)
    except:
        zi = griddata((x, y), z, (xi, yi), method='linear')
    
    return xi, yi, zi


def create_3d_visualization(df, seam_df, seam_name):
    """
    Create an interactive 3D visualization of the deposit using Plotly.
    
    Layers:
    1. Drillhole collars (scatter points)
    2. Drillhole traces (vertical lines)
    3. Seam roof surface
    4. Seam floor surface
    """
    fig = go.Figure()
    
    # Get unique collar positions
    collars = df.groupby('HoleID').first().reset_index()
    
    # Calculate seam elevations
    seam_df = seam_df.copy()
    seam_df['Roof_Elevation'] = seam_df['Z'] - seam_df['From']
    seam_df['Floor_Elevation'] = seam_df['Z'] - seam_df['To']
    seam_df['Thickness'] = seam_df['To'] - seam_df['From']
    
    # Layer 1: Drillhole Collars
    fig.add_trace(go.Scatter3d(
        x=collars['X'],
        y=collars['Y'],
        z=collars['Z'],
        mode='markers',
        marker=dict(
            size=8,
            color='#ff6b6b',
            symbol='diamond',
            line=dict(color='white', width=1)
        ),
        name='Drillhole Collars',
        hovertemplate='<b>%{text}</b><br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Elevation: %{z:.1f}m<extra></extra>',
        text=collars['HoleID']
    ))
    
    # Layer 2: Drillhole Traces (vertical lines)
    max_depth = df['To'].max()
    for _, row in collars.iterrows():
        fig.add_trace(go.Scatter3d(
            x=[row['X'], row['X']],
            y=[row['Y'], row['Y']],
            z=[row['Z'], row['Z'] - max_depth - 10],
            mode='lines',
            line=dict(color='rgba(255, 107, 107, 0.5)', width=2),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Layer 3 & 4: Seam Surfaces
    if len(seam_df) >= 4:  # Need at least 4 points for interpolation
        x = seam_df['X'].values
        y = seam_df['Y'].values
        roof_z = seam_df['Roof_Elevation'].values
        floor_z = seam_df['Floor_Elevation'].values
        
        # Interpolate surfaces
        xi, yi, roof_zi = interpolate_surface(x, y, roof_z)
        _, _, floor_zi = interpolate_surface(x, y, floor_z)
        
        # Roof Surface
        fig.add_trace(go.Surface(
            x=xi, y=yi, z=roof_zi,
            colorscale=[[0, '#2d3436'], [1, '#636e72']],
            opacity=0.8,
            name=f'{seam_name} Roof',
            showscale=False,
            hovertemplate='<b>Seam Roof</b><br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Elevation: %{z:.1f}m<extra></extra>'
        ))
        
        # Floor Surface
        fig.add_trace(go.Surface(
            x=xi, y=yi, z=floor_zi,
            colorscale=[[0, '#8b4513'], [1, '#d2691e']],
            opacity=0.8,
            name=f'{seam_name} Floor',
            showscale=False,
            hovertemplate='<b>Seam Floor</b><br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Elevation: %{z:.1f}m<extra></extra>'
        ))
        
        # Add seam intersection points
        fig.add_trace(go.Scatter3d(
            x=seam_df['X'],
            y=seam_df['Y'],
            z=seam_df['Roof_Elevation'],
            mode='markers',
            marker=dict(size=5, color='#00cec9', symbol='circle'),
            name='Seam Intersections',
            hovertemplate='<b>%{text}</b><br>Roof: %{z:.1f}m<extra></extra>',
            text=seam_df['HoleID']
        ))
    
    # Update layout for professional appearance
    fig.update_layout(
        scene=dict(
            xaxis=dict(
                title='Easting (m)',
                backgroundcolor='#1e3a5f',
                gridcolor='#2d5a87',
                showbackground=True
            ),
            yaxis=dict(
                title='Northing (m)',
                backgroundcolor='#1e3a5f',
                gridcolor='#2d5a87',
                showbackground=True
            ),
            zaxis=dict(
                title='Elevation (m)',
                backgroundcolor='#1e3a5f',
                gridcolor='#2d5a87',
                showbackground=True
            ),
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=0.5),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            )
        ),
        paper_bgcolor='#0e1117',
        plot_bgcolor='#0e1117',
        font=dict(color='white'),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor='rgba(30, 58, 95, 0.8)'
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=700
    )
    
    return fig


def create_cross_section(df, seam_df, seam_name, section_y):
    """
    Create a 2D cross-section view along a specified Y coordinate.
    """
    fig = go.Figure()
    
    # Filter data near the section line
    tolerance = 100  # meters
    section_data = seam_df[(seam_df['Y'] >= section_y - tolerance) & 
                           (seam_df['Y'] <= section_y + tolerance)].copy()
    
    if len(section_data) > 0:
        section_data = section_data.sort_values('X')
        section_data['Roof_Elevation'] = section_data['Z'] - section_data['From']
        section_data['Floor_Elevation'] = section_data['Z'] - section_data['To']
        
        # Surface topography
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Z'],
            mode='lines+markers',
            name='Surface',
            line=dict(color='#27ae60', width=3),
            marker=dict(size=8)
        ))
        
        # Seam roof
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Roof_Elevation'],
            mode='lines+markers',
            name=f'{seam_name} Roof',
            line=dict(color='#2d3436', width=2),
            marker=dict(size=6)
        ))
        
        # Seam floor
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Floor_Elevation'],
            mode='lines+markers',
            name=f'{seam_name} Floor',
            line=dict(color='#d2691e', width=2),
            marker=dict(size=6)
        ))
        
        # Fill between roof and floor
        fig.add_trace(go.Scatter(
            x=list(section_data['X']) + list(section_data['X'][::-1]),
            y=list(section_data['Roof_Elevation']) + list(section_data['Floor_Elevation'][::-1]),
            fill='toself',
            fillcolor='rgba(45, 52, 54, 0.3)',
            line=dict(color='rgba(0,0,0,0)'),
            name=f'{seam_name} Seam',
            showlegend=False
        ))
    
    fig.update_layout(
        title=f'Cross Section at Y = {section_y:.0f}m',
        xaxis_title='Easting (m)',
        yaxis_title='Elevation (m)',
        paper_bgcolor='#0e1117',
        plot_bgcolor='#1e3a5f',
        font=dict(color='white'),
        legend=dict(bgcolor='rgba(30, 58, 95, 0.8)'),
        height=400
    )
    
    return fig


def create_thickness_map(seam_df, seam_name):
    """
    Create a plan view showing seam thickness distribution.
    """
    seam_df = seam_df.copy()
    seam_df['Thickness'] = seam_df['To'] - seam_df['From']
    
    # Interpolate thickness
    x = seam_df['X'].values
    y = seam_df['Y'].values
    thickness = seam_df['Thickness'].values
    
    xi, yi, zi = interpolate_surface(x, y, thickness, grid_resolution=30)
    
    fig = go.Figure()
    
    # Thickness contour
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
            title=dict(text='Thickness (m)', side='right')
        ),
        name='Seam Thickness'
    ))
    
    # Drillhole locations
    fig.add_trace(go.Scatter(
        x=seam_df['X'],
        y=seam_df['Y'],
        mode='markers+text',
        marker=dict(size=10, color='red', symbol='x'),
        text=seam_df['HoleID'],
        textposition='top center',
        textfont=dict(size=8, color='white'),
        name='Drillholes',
        hovertemplate='<b>%{text}</b><br>Thickness: %{customdata:.2f}m<extra></extra>',
        customdata=seam_df['Thickness']
    ))
    
    fig.update_layout(
        title=f'{seam_name} Thickness Distribution',
        xaxis_title='Easting (m)',
        yaxis_title='Northing (m)',
        paper_bgcolor='#0e1117',
        plot_bgcolor='#1e3a5f',
        font=dict(color='white'),
        height=500,
        yaxis=dict(scaleanchor='x', scaleratio=1)
    )
    
    return fig


def generate_pdf_report(seam_name, tonnage, volume, avg_thickness, classification, sg, avg_distance, df):
    """
    Generate a JORC/SAMREC compliant PDF report.
    
    The report includes:
    - Resource statement summary
    - Classification and methodology
    - Competent Person disclaimer
    """
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font('Helvetica', 'B', 24)
    pdf.set_text_color(45, 90, 135)
    pdf.cell(0, 15, 'StratAI Resource Statement', ln=True, align='C')
    
    # Subtitle
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=True, align='C')
    pdf.ln(10)
    
    # Horizontal line
    pdf.set_draw_color(45, 90, 135)
    pdf.set_line_width(0.5)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(10)
    
    # Target Seam Section
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, f'Target Seam: {seam_name}', ln=True)
    pdf.ln(5)
    
    # Resource Summary Table
    pdf.set_font('Helvetica', 'B', 12)
    pdf.set_fill_color(45, 90, 135)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(60, 10, 'Parameter', 1, 0, 'C', True)
    pdf.cell(60, 10, 'Value', 1, 0, 'C', True)
    pdf.cell(60, 10, 'Unit', 1, 1, 'C', True)
    
    pdf.set_font('Helvetica', '', 11)
    pdf.set_text_color(0, 0, 0)
    
    data = [
        ('Classification', classification, '-'),
        ('Total Tonnage', f'{tonnage:,.0f}', 'tonnes'),
        ('Total Volume', f'{volume:,.0f}', 'm3'),
        ('Average Thickness', f'{avg_thickness:.2f}', 'm'),
        ('Specific Gravity', f'{sg:.2f}', 't/m3'),
        ('Avg Drillhole Spacing', f'{avg_distance:.0f}', 'm'),
        ('Number of Drillholes', f'{df["HoleID"].nunique()}', '-')
    ]
    
    for row in data:
        pdf.cell(60, 8, row[0], 1, 0, 'L')
        pdf.cell(60, 8, row[1], 1, 0, 'C')
        pdf.cell(60, 8, row[2], 1, 1, 'C')
    
    pdf.ln(10)
    
    # Classification Methodology
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, 'Classification Methodology', ln=True)
    pdf.set_font('Helvetica', '', 10)
    pdf.multi_cell(0, 6, 
        'Resource classification has been determined based on drillhole spacing as a proxy for '
        'geological confidence, following industry standard guidelines:\n\n'
        '- MEASURED: Drillhole spacing < 250m - High confidence in geological and grade continuity\n'
        '- INDICATED: Drillhole spacing 250-500m - Reasonable confidence in continuity\n'
        '- INFERRED: Drillhole spacing > 500m - Limited confidence, inferred from geological evidence'
    )
    pdf.ln(10)
    
    # Competent Person Statement
    pdf.set_font('Helvetica', 'B', 12)
    pdf.set_text_color(220, 53, 69)
    pdf.cell(0, 10, 'COMPETENT PERSON STATEMENT', ln=True)
    pdf.set_font('Helvetica', 'I', 10)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 6,
        'This report has been generated automatically by StratAI. The information contained herein '
        'is based on the input data provided and standard interpolation methodologies. '
        'Validation by a registered Competent Person (as defined by JORC Code 2012 or SAMREC Code) '
        'is required before public release or use in investment decisions.\n\n'
        'The Competent Person must verify:\n'
        '- Data quality and QAQC procedures\n'
        '- Geological interpretation and domain boundaries\n'
        '- Estimation methodology appropriateness\n'
        '- Classification criteria applicability\n'
        '- Material modifying factors'
    )
    
    pdf.ln(10)
    
    # Footer
    pdf.set_font('Helvetica', '', 8)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 5, 'StratAI v1.0 - Stratiform Deposit Resource Estimation Solution', ln=True, align='C')
    pdf.cell(0, 5, 'This document is for technical review purposes only', ln=True, align='C')
    
    # Return bytes directly from fpdf2
    return pdf.output()


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    # Header
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("⛏️ StratAI")
        st.markdown("**Stratiform Deposit Resource Estimation Solution**")
    with col2:
        st.markdown("""
        <div style='text-align: right; padding-top: 10px;'>
            <span style='background-color: #28a745; color: white; padding: 5px 10px; border-radius: 15px; font-size: 12px;'>
                v1.0.0
            </span>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # ==========================================================================
    # SIDEBAR: Data Ingestion
    # ==========================================================================
    with st.sidebar:
        st.header("📁 Data Ingestion")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload Drillhole CSV",
            type=['csv'],
            help="Expected columns: HoleID, X, Y, Z, From, To, Lithology"
        )
        
        # Demo data option
        use_demo = st.checkbox("Use Demo Data", value=True if uploaded_file is None else False)
        
        st.markdown("---")
        
        # Load data
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} records")
        elif use_demo:
            df = create_sample_data()
            st.info("📊 Using demonstration data")
        else:
            df = None
        
        if df is not None:
            # Validate columns
            required_cols = ['HoleID', 'X', 'Y', 'Z', 'From', 'To', 'Lithology']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing columns: {', '.join(missing_cols)}")
                df = None
            else:
                st.markdown("---")
                st.header("🎯 Target Selection")
                
                # Target seam selection
                lithologies = sorted(df['Lithology'].unique())
                target_seam = st.selectbox(
                    "Select Target Seam",
                    lithologies,
                    help="Select the lithology unit to model"
                )
                
                # Specific Gravity input
                sg = st.number_input(
                    "Specific Gravity (SG)",
                    min_value=0.5,
                    max_value=5.0,
                    value=1.50,
                    step=0.01,
                    help="Density in tonnes per cubic meter"
                )
                
                st.markdown("---")
                st.header("📊 Data Summary")
                st.metric("Total Drillholes", df['HoleID'].nunique())
                st.metric("Total Records", len(df))
                st.metric("Lithology Units", len(lithologies))
    
    # ==========================================================================
    # MAIN PANEL
    # ==========================================================================
    if df is not None and 'target_seam' in dir():
        # Filter for target seam
        seam_df = df[df['Lithology'] == target_seam].copy()
        
        if len(seam_df) == 0:
            st.warning(f"No data found for {target_seam}")
        else:
            # Calculate metrics
            seam_df['Roof_Elevation'] = seam_df['Z'] - seam_df['From']
            seam_df['Floor_Elevation'] = seam_df['Z'] - seam_df['To']
            seam_df['Thickness'] = seam_df['To'] - seam_df['From']
            
            avg_thickness = seam_df['Thickness'].mean()
            avg_distance = calculate_drillhole_spacing(df)
            classification, class_color = classify_resource(avg_distance)
            
            # Calculate area using convex hull approximation
            from scipy.spatial import ConvexHull
            try:
                points = seam_df[['X', 'Y']].values
                hull = ConvexHull(points)
                area = hull.volume  # In 2D, volume gives area
            except:
                # Fallback to bounding box
                area = (seam_df['X'].max() - seam_df['X'].min()) * (seam_df['Y'].max() - seam_df['Y'].min())
            
            volume = area * avg_thickness
            tonnage = volume * sg
            
            # ==================================================================
            # METRICS DISPLAY
            # ==================================================================
            st.subheader(f"📈 Resource Estimate: {target_seam}")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label="Classification",
                    value=classification,
                    help="Based on average drillhole spacing"
                )
            
            with col2:
                st.metric(
                    label="Total Tonnage",
                    value=f"{tonnage:,.0f} t",
                    help="Volume × Specific Gravity"
                )
            
            with col3:
                st.metric(
                    label="Total Volume",
                    value=f"{volume:,.0f} m³",
                    help="Area × Average Thickness"
                )
            
            with col4:
                st.metric(
                    label="Avg Thickness",
                    value=f"{avg_thickness:.2f} m",
                    help="Mean seam thickness from drillholes"
                )
            
            # Additional metrics row
            col5, col6, col7, col8 = st.columns(4)
            
            with col5:
                st.metric(
                    label="Drillhole Spacing",
                    value=f"{avg_distance:.0f} m",
                    help="Average nearest-neighbor distance"
                )
            
            with col6:
                st.metric(
                    label="Seam Intersections",
                    value=len(seam_df),
                    help="Number of drillhole intersections"
                )
            
            with col7:
                st.metric(
                    label="Estimated Area",
                    value=f"{area/1e6:.2f} km²",
                    help="Convex hull area"
                )
            
            with col8:
                st.metric(
                    label="Specific Gravity",
                    value=f"{sg:.2f} t/m³",
                    help="User-defined density"
                )
            
            st.markdown("---")
            
            # ==================================================================
            # VISUALIZATION TABS
            # ==================================================================
            tab1, tab2, tab3, tab4 = st.tabs([
                "🌐 3D Model", 
                "📐 Cross Section", 
                "🗺️ Thickness Map",
                "📋 Data Table"
            ])
            
            with tab1:
                st.subheader("Interactive 3D Geological Model")
                fig_3d = create_3d_visualization(df, seam_df, target_seam)
                st.plotly_chart(fig_3d, use_container_width=True)
                
                with st.expander("ℹ️ 3D Model Guide"):
                    st.markdown("""
                    **Navigation:**
                    - **Rotate:** Click and drag
                    - **Zoom:** Scroll wheel
                    - **Pan:** Right-click and drag
                    
                    **Layers:**
                    - 🔴 Red diamonds: Drillhole collars
                    - ⬛ Grey surface: Seam roof
                    - 🟫 Brown surface: Seam floor
                    - 🔵 Cyan points: Seam intersections
                    """)
            
            with tab2:
                st.subheader("2D Cross Section View")
                
                y_min, y_max = seam_df['Y'].min(), seam_df['Y'].max()
                section_y = st.slider(
                    "Section Y Coordinate",
                    min_value=float(y_min),
                    max_value=float(y_max),
                    value=float((y_min + y_max) / 2),
                    step=50.0
                )
                
                fig_section = create_cross_section(df, seam_df, target_seam, section_y)
                st.plotly_chart(fig_section, use_container_width=True)
            
            with tab3:
                st.subheader("Seam Thickness Distribution")
                fig_thickness = create_thickness_map(seam_df, target_seam)
                st.plotly_chart(fig_thickness, use_container_width=True)
            
            with tab4:
                st.subheader("Drillhole Data")
                
                # Display options
                col1, col2 = st.columns(2)
                with col1:
                    show_all = st.checkbox("Show all lithologies", value=False)
                with col2:
                    show_calcs = st.checkbox("Show calculated fields", value=True)
                
                display_df = df if show_all else seam_df
                
                if show_calcs and not show_all:
                    display_df = display_df.copy()
                    display_df['Roof_Elev'] = display_df['Z'] - display_df['From']
                    display_df['Floor_Elev'] = display_df['Z'] - display_df['To']
                    display_df['Thickness'] = display_df['To'] - display_df['From']
                
                st.dataframe(
                    display_df.round(2),
                    use_container_width=True,
                    height=400
                )
                
                # Download data
                csv = display_df.to_csv(index=False)
                st.download_button(
                    "📥 Download Data as CSV",
                    csv,
                    f"{target_seam}_data.csv",
                    "text/csv"
                )
            
            st.markdown("---")
            
            # ==================================================================
            # REPORTING SECTION
            # ==================================================================
            st.subheader("📄 Generate CP Report")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("""
                Generate a JORC/SAMREC compliant resource statement report including:
                - Resource summary table
                - Classification methodology
                - Competent Person disclaimer
                """)
            
            with col2:
                pdf_bytes = generate_pdf_report(
                    target_seam, tonnage, volume, avg_thickness, 
                    classification, sg, avg_distance, df
                )
                
                st.download_button(
                    "📥 Download PDF Report",
                    pdf_bytes,
                    f"StratAI_Report_{target_seam}_{datetime.now().strftime('%Y%m%d')}.pdf",
                    "application/pdf",
                    use_container_width=True
                )
            
            # Classification explanation
            with st.expander("📚 Classification Guidelines"):
                st.markdown(f"""
                ### Current Classification: **{classification}**
                
                Based on an average drillhole spacing of **{avg_distance:.0f}m**, the resource 
                has been classified as **{classification}** according to the following guidelines:
                
                | Classification | Spacing | Confidence Level |
                |---------------|---------|------------------|
                | MEASURED | < 250m | High - Sufficient data for detailed mine planning |
                | INDICATED | 250-500m | Reasonable - Suitable for pre-feasibility studies |
                | INFERRED | > 500m | Low - Requires additional drilling |
                
                **Note:** These are rule-of-thumb guidelines for stratiform deposits. 
                Actual classification must consider geological complexity, grade variability, 
                and structural controls as assessed by a Competent Person.
                """)
    
    else:
        # Welcome screen when no data is loaded
        st.markdown("""
        ## Welcome to StratAI
        
        **StratAI** is a market-ready resource estimation solution designed for geologists 
        working with stratiform deposits such as coal and iron ore.
        
        ### Features
        
        | Feature | Description |
        |---------|-------------|
        | 📁 Data Import | Upload drillhole CSV data with lithology intervals |
        | 🌐 3D Visualization | Interactive Plotly-based geological models |
        | 📐 Cross Sections | Dynamic 2D section views |
        | 🗺️ Thickness Maps | Contoured plan views of seam thickness |
        | 📊 Resource Estimation | Volume and tonnage calculations |
        | 🏷️ Classification | Automatic JORC/SAMREC classification |
        | 📄 PDF Reports | Compliant resource statements |
        
        ### Getting Started
        
        1. **Upload your data** using the sidebar file uploader, or
        2. **Check "Use Demo Data"** to explore with sample drillhole data
        3. **Select a target seam** from the lithology dropdown
        4. **Explore** the 3D model, cross sections, and thickness maps
        5. **Generate** a PDF report for your Competent Person review
        
        ### Expected CSV Format
        
        | Column | Description | Example |
        |--------|-------------|---------|
        | HoleID | Drillhole identifier | DH001 |
        | X | Easting coordinate | 1500.0 |
        | Y | Northing coordinate | 2000.0 |
        | Z | Collar elevation | 450.0 |
        | From | Interval start depth | 25.0 |
        | To | Interval end depth | 28.5 |
        | Lithology | Rock/seam type | COAL_SEAM_1 |
        """)
        
        # Show sample data structure
        with st.expander("📋 View Sample Data Structure"):
            sample_df = create_sample_data()
            st.dataframe(sample_df.head(20), use_container_width=True)


if __name__ == "__main__":
    main()
