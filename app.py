"""
StratAI v2.0 - Stratiform Deposit Resource Estimation Solution
==============================================================
Enhanced with Google Gemini AI capabilities, workflow stages,
natural language interaction, and automated quality control.

Author: StratAI Development Team
Version: 2.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import distance, ConvexHull
import plotly.graph_objects as go
from fpdf import FPDF
import io
from datetime import datetime
import base64

# Import AI Copilot module
from ai_copilot import (
    initialize_gemini,
    WorkflowStage,
    render_workflow_progress,
    determine_current_stage,
    GeologistAgent,
    create_enhanced_3d_model,
    CPAuditor,
    render_confidence_scorecard,
    render_chat_interface
)

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="StratAI v2.0 - AI-Powered Resource Estimation",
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
        padding-top: 1rem;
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
    
    /* Version badge */
    .version-badge {
        background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
        display: inline-block;
    }
    
    /* AI badge */
    .ai-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 3px 10px;
        border-radius: 15px;
        font-size: 10px;
        font-weight: bold;
        margin-left: 10px;
    }
    
    /* Floating chat button */
    .floating-chat {
        position: fixed;
        bottom: 20px;
        right: 20px;
        z-index: 1000;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_sample_data():
    """
    Generate sample drillhole data for demonstration purposes.
    """
    np.random.seed(42)
    
    n_holes = 25
    x_base = np.linspace(1000, 3000, 5)
    y_base = np.linspace(1000, 3000, 5)
    
    data = []
    hole_id = 1
    
    for x in x_base:
        for y in y_base:
            x_pos = x + np.random.uniform(-50, 50)
            y_pos = y + np.random.uniform(-50, 50)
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
            
            # Iron Ore Layer
            from_fe = to_3 + 5 + np.random.uniform(-1, 1)
            to_fe = from_fe + 4 + np.random.uniform(-0.5, 0.5)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_fe, to_fe, "IRON_ORE"])
            
            # Chrome Layer
            from_cr = to_fe + 3 + np.random.uniform(-0.5, 0.5)
            to_cr = from_cr + 2 + np.random.uniform(-0.3, 0.3)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_cr, to_cr, "CHROME"])
            
            hole_id += 1
    
    df = pd.DataFrame(data, columns=['HoleID', 'X', 'Y', 'Z', 'From', 'To', 'Lithology'])
    return df


def calculate_drillhole_spacing(df):
    """Calculate the average distance between drillholes."""
    collars = df.groupby('HoleID')[['X', 'Y']].first().values
    
    if len(collars) < 2:
        return 0
    
    distances = distance.pdist(collars)
    dist_matrix = distance.squareform(distances)
    np.fill_diagonal(dist_matrix, np.inf)
    nearest_distances = np.min(dist_matrix, axis=1)
    
    return np.mean(nearest_distances)


def classify_resource(avg_distance):
    """Classify resources based on drillhole spacing."""
    if avg_distance < 250:
        return "MEASURED", "#28a745"
    elif avg_distance <= 500:
        return "INDICATED", "#ffc107"
    else:
        return "INFERRED", "#dc3545"


def interpolate_surface(x, y, z, grid_resolution=50):
    """Interpolate a surface from scattered drillhole data."""
    xi = np.linspace(x.min(), x.max(), grid_resolution)
    yi = np.linspace(y.min(), y.max(), grid_resolution)
    xi, yi = np.meshgrid(xi, yi)
    
    try:
        zi = griddata((x, y), z, (xi, yi), method='cubic')
        zi_linear = griddata((x, y), z, (xi, yi), method='linear')
        zi = np.where(np.isnan(zi), zi_linear, zi)
    except:
        zi = griddata((x, y), z, (xi, yi), method='linear')
    
    return xi, yi, zi


def create_cross_section(df, seam_df, seam_name, section_y, tolerance=200):
    """Create a 2D cross-section view."""
    section_data = seam_df[abs(seam_df['Y'] - section_y) < tolerance].copy()
    section_data = section_data.sort_values('X')
    
    fig = go.Figure()
    
    # All drillholes near section
    all_section = df[abs(df['Y'] - section_y) < tolerance]
    unique_holes = all_section.groupby('HoleID').first().reset_index()
    
    for _, hole in unique_holes.iterrows():
        hole_data = all_section[all_section['HoleID'] == hole['HoleID']]
        max_depth = hole_data['To'].max()
        
        fig.add_trace(go.Scatter(
            x=[hole['X'], hole['X']],
            y=[hole['Z'], hole['Z'] - max_depth],
            mode='lines',
            line=dict(color='#95a5a6', width=2),
            name=hole['HoleID'],
            showlegend=False
        ))
    
    # Seam intervals
    if len(section_data) > 0:
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Roof_Elevation'],
            mode='lines+markers',
            line=dict(color='#3498db', width=2),
            marker=dict(size=8),
            name=f'{seam_name} Roof'
        ))
        
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Floor_Elevation'],
            mode='lines+markers',
            line=dict(color='#e74c3c', width=2),
            marker=dict(size=8),
            name=f'{seam_name} Floor'
        ))
        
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
    """Create a plan view showing seam thickness distribution."""
    seam_df = seam_df.copy()
    seam_df['Thickness'] = seam_df['To'] - seam_df['From']
    
    x = seam_df['X'].values
    y = seam_df['Y'].values
    thickness = seam_df['Thickness'].values
    
    xi, yi, zi = interpolate_surface(x, y, thickness, grid_resolution=30)
    
    fig = go.Figure()
    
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


def generate_pdf_report(seam_name, tonnage, volume, avg_thickness, classification, sg, avg_distance, df, audit_results=None):
    """Generate a JORC/SAMREC compliant PDF report with AI audit results."""
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font('Helvetica', 'B', 24)
    pdf.set_text_color(45, 90, 135)
    pdf.cell(0, 15, 'StratAI Resource Statement', ln=True, align='C')
    
    # Subtitle with AI badge
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f'AI-Enhanced Report - Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=True, align='C')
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
    
    # AI Confidence Score (if available)
    if audit_results:
        pdf.set_font('Helvetica', 'B', 12)
        pdf.set_text_color(102, 126, 234)
        pdf.cell(0, 10, 'AI Quality Assessment', ln=True)
        pdf.set_font('Helvetica', '', 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 6, 
            f'Confidence Score: {audit_results["confidence_score"]}%\n'
            f'Data Errors: {audit_results["data_quality"]["error_count"]}\n'
            f'Warnings: {audit_results["data_quality"]["warning_count"]}\n'
            f'Coverage Area: {audit_results["coverage"]["area_km2"]:.2f} km2'
        )
        pdf.ln(5)
    
    # Classification Methodology
    pdf.set_font('Helvetica', 'B', 12)
    pdf.set_text_color(0, 0, 0)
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
        'This report has been generated automatically by StratAI v2.0 with AI-enhanced quality control. '
        'The information contained herein is based on the input data provided and standard interpolation methodologies. '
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
    pdf.cell(0, 5, 'StratAI v2.0 - AI-Powered Stratiform Deposit Resource Estimation Solution', ln=True, align='C')
    pdf.cell(0, 5, 'This document is for technical review purposes only', ln=True, align='C')
    
    return pdf.output()


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    # Initialize session state
    if 'workflow_stage' not in st.session_state:
        st.session_state.workflow_stage = WorkflowStage.DATA_MANAGEMENT
    if 'gemini_client' not in st.session_state:
        st.session_state.gemini_client = initialize_gemini()
    if 'audit_results' not in st.session_state:
        st.session_state.audit_results = None
    if 'show_ai_panel' not in st.session_state:
        st.session_state.show_ai_panel = True
    
    # Header
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.title("⛏️ StratAI")
        st.markdown("""
        <span style='font-size: 16px;'>**AI-Powered Stratiform Deposit Resource Estimation**</span>
        <span class='ai-badge'>GEMINI AI</span>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style='text-align: right; padding-top: 10px;'>
            <span class='version-badge'>v2.0.0</span>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        ai_toggle = st.toggle("🤖 AI Panel", value=st.session_state.show_ai_panel)
        st.session_state.show_ai_panel = ai_toggle
    
    # ==========================================================================
    # WORKFLOW PROGRESS BAR
    # ==========================================================================
    render_workflow_progress(st.session_state.workflow_stage)
    
    st.markdown("---")
    
    # ==========================================================================
    # SIDEBAR: Data Ingestion & AI Assistant
    # ==========================================================================
    with st.sidebar:
        st.header("📁 Data Management")
        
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
                # Update workflow stage
                st.session_state.workflow_stage = WorkflowStage.GEOLOGICAL_MODELLING
                
                st.markdown("---")
                st.header("🎯 Target Selection")
                
                # Commodity type
                commodity = st.selectbox(
                    "Commodity Type",
                    ["Coal", "Iron Ore", "Chrome"],
                    help="Select the primary commodity"
                )
                
                # Target seam selection
                lithologies = sorted(df['Lithology'].unique())
                target_seam = st.selectbox(
                    "Select Target Seam",
                    lithologies,
                    help="Select the lithology unit to model"
                )
                
                # Specific Gravity based on commodity
                sg_defaults = {"Coal": 1.50, "Iron Ore": 3.50, "Chrome": 4.20}
                sg = st.number_input(
                    "Specific Gravity (SG)",
                    min_value=0.5,
                    max_value=5.0,
                    value=sg_defaults.get(commodity, 2.0),
                    step=0.01,
                    help="Density in tonnes per cubic meter"
                )
                
                st.markdown("---")
                st.header("📊 Data Summary")
                st.metric("Total Drillholes", df['HoleID'].nunique())
                st.metric("Total Records", len(df))
                st.metric("Lithology Units", len(lithologies))
                
                # Run CP Audit
                if st.button("🔍 Run AI Audit", use_container_width=True):
                    with st.spinner("Running AI quality audit..."):
                        auditor = CPAuditor(df)
                        st.session_state.audit_results = auditor.run_full_audit()
                    st.success("Audit complete!")
                
                # Display Confidence Scorecard
                if st.session_state.audit_results:
                    st.markdown("---")
                    render_confidence_scorecard(st.session_state.audit_results)
    
    # ==========================================================================
    # MAIN PANEL
    # ==========================================================================
    if df is not None and 'target_seam' in dir():
        # Create main layout with optional AI panel
        if st.session_state.show_ai_panel:
            main_col, ai_col = st.columns([3, 1])
        else:
            main_col = st.container()
            ai_col = None
        
        with main_col:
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
                
                # Calculate area
                try:
                    points = seam_df[['X', 'Y']].values
                    hull = ConvexHull(points)
                    area = hull.volume
                except:
                    area = (seam_df['X'].max() - seam_df['X'].min()) * (seam_df['Y'].max() - seam_df['Y'].min())
                
                volume = area * avg_thickness
                tonnage = volume * sg
                
                # Update workflow stage
                st.session_state.workflow_stage = WorkflowStage.RESOURCE_ESTIMATION
                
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
                        help="Volume x Specific Gravity"
                    )
                
                with col3:
                    st.metric(
                        label="Total Volume",
                        value=f"{volume:,.0f} m3",
                        help="Area x Average Thickness"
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
                        value=f"{area/1e6:.2f} km2",
                        help="Convex hull area"
                    )
                
                with col8:
                    st.metric(
                        label="Specific Gravity",
                        value=f"{sg:.2f} t/m3",
                        help="User-defined density"
                    )
                
                st.markdown("---")
                
                # ==================================================================
                # VISUALIZATION TABS
                # ==================================================================
                tab1, tab2, tab3, tab4 = st.tabs([
                    "🌐 3D Implicit Model", 
                    "📐 Cross Section", 
                    "🗺️ Thickness Map",
                    "📋 Data Table"
                ])
                
                with tab1:
                    st.subheader("Interactive 3D Implicit Geological Model")
                    
                    col1, col2 = st.columns([3, 1])
                    with col2:
                        show_implicit = st.checkbox("Show Implicit Surfaces", value=True)
                    
                    fig_3d = create_enhanced_3d_model(df, seam_df, target_seam, show_implicit)
                    st.plotly_chart(fig_3d, use_container_width=True)
                    
                    with st.expander("ℹ️ 3D Model Guide"):
                        st.markdown("""
                        **Navigation:**
                        - **Rotate:** Click and drag
                        - **Zoom:** Scroll wheel
                        - **Pan:** Right-click and drag
                        
                        **Layers:**
                        - 🔴 Red diamonds: Drillhole collars
                        - ⬛ Grey surface: Seam roof (implicit RBF interpolation)
                        - 🟫 Brown surface: Seam floor (implicit RBF interpolation)
                        - 🌈 Colored points: Seam intersections (color = thickness)
                        
                        **AI Enhancement:**
                        The implicit surfaces use Radial Basis Function (RBF) interpolation
                        for smoother, more geologically realistic surfaces compared to
                        traditional linear interpolation.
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
                st.session_state.workflow_stage = WorkflowStage.REPORT_GENERATION
                
                st.subheader("📄 Generate CP Report")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown("""
                    Generate a JORC/SAMREC compliant resource statement report including:
                    - Resource summary table
                    - AI quality assessment (if audit completed)
                    - Classification methodology
                    - Competent Person disclaimer
                    """)
                
                with col2:
                    pdf_bytes = generate_pdf_report(
                        target_seam, tonnage, volume, avg_thickness, 
                        classification, sg, avg_distance, df,
                        st.session_state.audit_results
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
        
        # ==================================================================
        # AI ASSISTANT PANEL
        # ==================================================================
        if ai_col:
            with ai_col:
                st.markdown("---")
                # Initialize agent
                agent = GeologistAgent(st.session_state.gemini_client)
                
                # Render chat interface
                filtered_df, was_modified = render_chat_interface(agent, df)
                
                # If data was filtered, update the display
                if was_modified:
                    st.info(f"📊 Showing {len(filtered_df)} of {len(df)} records")
    
    else:
        # Welcome screen when no data is loaded
        st.markdown("""
        ## Welcome to StratAI v2.0
        
        **StratAI** is an AI-powered resource estimation solution designed for geologists 
        working with stratiform deposits including **Coal**, **Iron Ore**, and **Chrome**.
        
        ### New in v2.0 - AI-Powered Features
        
        | Feature | Description |
        |---------|-------------|
        | 🤖 **Gemini AI Assistant** | Natural language queries for your data |
        | 🎯 **Workflow Tracking** | Visual progress through estimation stages |
        | 🌐 **Implicit 3D Modeling** | RBF-based smooth surface interpolation |
        | 🔍 **CP Auditor** | Automated quality control and classification |
        | 📊 **Confidence Scorecard** | AI-generated data quality metrics |
        
        ### Workflow Stages
        
        1. **Data Management** - Import and validate drillhole data
        2. **Geological Modelling** - Create 3D implicit models
        3. **Resource Estimation** - Calculate volumes and tonnages
        4. **Report Generation** - Generate JORC/SAMREC compliant reports
        
        ### Getting Started
        
        1. **Upload your data** using the sidebar file uploader, or
        2. **Check "Use Demo Data"** to explore with sample drillhole data
        3. **Select a target seam** from the lithology dropdown
        4. **Run AI Audit** to check data quality
        5. **Explore** the 3D model, cross sections, and thickness maps
        6. **Generate** a PDF report for your Competent Person review
        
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
