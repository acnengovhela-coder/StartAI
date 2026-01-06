"""
StratAI v2.1 - Professional Mineral Resource Estimation Solution
================================================================
A full 3D modelling and estimation tool with:
- Beginner/Expert modes with coaching
- Stage-based optional audits
- South32-inspired professional design
- Google Gemini AI integration

Author: StratAI Development Team
Version: 2.1.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import griddata, Rbf
from scipy.spatial import distance, ConvexHull
import plotly.graph_objects as go
from fpdf import FPDF
import io
from datetime import datetime
import base64

# Import modules
from ai_copilot import (
    initialize_gemini,
    WorkflowStage,
    GeologistAgent,
    create_enhanced_3d_model,
    CPAuditor,
    render_chat_interface
)

from beginner_mode import (
    UserMode,
    initialize_user_mode,
    render_mode_selector,
    is_beginner_mode,
    is_expert_mode,
    render_stage_guidance,
    render_contextual_help,
    render_beginner_welcome,
    render_ask_ai_prompt,
    render_mode_switcher,
    render_suggested_questions,
    GLOSSARY
)

from audit_system import (
    AuditStage,
    DataManagementAuditor,
    GeologicalModellingAuditor,
    ResourceEstimationAuditor,
    ReportGenerationAuditor,
    render_audit_button,
    render_audit_results,
    render_audit_panel,
    StageAuditResult
)

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="StratAI v2.1 - Professional Resource Estimation",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# SOUTH32-INSPIRED PROFESSIONAL CSS
# =============================================================================
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Root variables - South32 Color Scheme */
    :root {
        --primary-dark: #1a1a1a;
        --primary-darker: #0d0d0d;
        --accent-lime: #c8ff00;
        --accent-yellow: #d4ff00;
        --text-white: #ffffff;
        --text-grey: #a0a0a0;
        --text-light-grey: #c0c0c0;
        --card-bg: #242424;
        --card-bg-hover: #2a2a2a;
        --border-color: #3a3a3a;
        --success-green: #00c853;
        --warning-orange: #ff9800;
        --error-red: #f44336;
        --info-blue: #2196f3;
    }
    
    /* Global styling */
    .stApp {
        background: linear-gradient(180deg, var(--primary-darker) 0%, var(--primary-dark) 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container */
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
        color: var(--text-white) !important;
    }
    
    /* Accent text */
    .accent-text {
        color: var(--accent-lime) !important;
        font-weight: 700;
    }
    
    /* Metric cards - South32 style */
    div[data-testid="metric-container"] {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    div[data-testid="metric-container"]:hover {
        border-color: var(--accent-lime);
        box-shadow: 0 4px 25px rgba(200, 255, 0, 0.15);
    }
    
    div[data-testid="metric-container"] label {
        color: var(--text-grey) !important;
        font-weight: 500;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: var(--text-white) !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: var(--primary-darker);
        border-right: 1px solid var(--border-color);
    }
    
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: var(--accent-lime) !important;
    }
    
    /* Button styling - South32 lime accent */
    .stButton > button {
        background: transparent;
        color: var(--accent-lime);
        border: 2px solid var(--accent-lime);
        border-radius: 4px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: var(--accent-lime);
        color: var(--primary-dark);
        box-shadow: 0 4px 15px rgba(200, 255, 0, 0.3);
    }
    
    /* Primary action button */
    .stButton > button[kind="primary"] {
        background: var(--accent-lime);
        color: var(--primary-dark);
        border: none;
    }
    
    .stButton > button[kind="primary"]:hover {
        background: var(--accent-yellow);
        box-shadow: 0 4px 20px rgba(200, 255, 0, 0.4);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--card-bg);
        border-radius: 8px;
        padding: 5px;
        gap: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--text-grey);
        border-radius: 6px;
        padding: 10px 20px;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--accent-lime) !important;
        color: var(--primary-dark) !important;
        font-weight: 700;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        color: var(--text-white) !important;
        font-weight: 600;
    }
    
    .streamlit-expanderHeader:hover {
        border-color: var(--accent-lime);
    }
    
    /* Select box styling */
    .stSelectbox > div > div {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 4px;
        color: var(--text-white);
    }
    
    /* Input styling */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 4px;
        color: var(--text-white);
    }
    
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus {
        border-color: var(--accent-lime);
        box-shadow: 0 0 0 2px rgba(200, 255, 0, 0.2);
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border: 1px solid var(--border-color);
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Success/Warning/Error messages */
    .stSuccess {
        background: rgba(0, 200, 83, 0.1);
        border-left: 4px solid var(--success-green);
    }
    
    .stWarning {
        background: rgba(255, 152, 0, 0.1);
        border-left: 4px solid var(--warning-orange);
    }
    
    .stError {
        background: rgba(244, 67, 54, 0.1);
        border-left: 4px solid var(--error-red);
    }
    
    .stInfo {
        background: rgba(200, 255, 0, 0.1);
        border-left: 4px solid var(--accent-lime);
    }
    
    /* Custom classes */
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        color: var(--text-white);
        line-height: 1.1;
        margin-bottom: 0.5rem;
    }
    
    .hero-accent {
        color: var(--accent-lime);
    }
    
    .version-badge {
        background: var(--accent-lime);
        color: var(--primary-dark);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
    }
    
    .mode-badge {
        background: var(--card-bg);
        border: 1px solid var(--accent-lime);
        color: var(--accent-lime);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .stage-card {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .stage-card.active {
        border-color: var(--accent-lime);
        box-shadow: 0 0 20px rgba(200, 255, 0, 0.2);
    }
    
    .stage-card.completed {
        border-color: var(--success-green);
    }
    
    .stage-number {
        font-size: 24px;
        font-weight: 800;
        color: var(--accent-lime);
    }
    
    .stage-title {
        font-size: 12px;
        color: var(--text-grey);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 5px;
    }
    
    .stage-status {
        font-size: 11px;
        margin-top: 8px;
        padding: 3px 8px;
        border-radius: 10px;
        display: inline-block;
    }
    
    .status-completed {
        background: rgba(0, 200, 83, 0.2);
        color: var(--success-green);
    }
    
    .status-active {
        background: rgba(200, 255, 0, 0.2);
        color: var(--accent-lime);
    }
    
    .status-pending {
        background: rgba(160, 160, 160, 0.2);
        color: var(--text-grey);
    }
    
    .coaching-card {
        background: linear-gradient(135deg, #1a2a1a 0%, #2a3a2a 100%);
        border: 1px solid var(--accent-lime);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    
    .coaching-title {
        color: var(--accent-lime);
        font-weight: 700;
        font-size: 16px;
        margin-bottom: 10px;
    }
    
    .coaching-content {
        color: var(--text-light-grey);
        font-size: 14px;
        line-height: 1.6;
    }
    
    .audit-score {
        font-size: 48px;
        font-weight: 800;
        text-align: center;
    }
    
    .audit-score.high {
        color: var(--success-green);
    }
    
    .audit-score.medium {
        color: var(--warning-orange);
    }
    
    .audit-score.low {
        color: var(--error-red);
    }
    
    /* Plotly chart dark theme */
    .js-plotly-plot {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--primary-darker);
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--border-color);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--accent-lime);
    }
    
    /* Animation for stage transitions */
    @keyframes pulse-lime {
        0%, 100% { box-shadow: 0 0 0 0 rgba(200, 255, 0, 0.4); }
        50% { box-shadow: 0 0 20px 5px rgba(200, 255, 0, 0.2); }
    }
    
    .pulse-animation {
        animation: pulse-lime 2s infinite;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# WORKFLOW PROGRESS COMPONENT
# =============================================================================

def render_workflow_progress(current_stage: int, audit_history: dict = None):
    """Render the workflow progress bar with South32 styling."""
    stages = [
        {"num": 1, "title": "Data Management", "icon": "📁"},
        {"num": 2, "title": "Geological Modelling", "icon": "🌐"},
        {"num": 3, "title": "Resource Estimation", "icon": "📊"},
        {"num": 4, "title": "Report Generation", "icon": "📄"}
    ]
    
    audit_history = audit_history or {}
    
    cols = st.columns(4)
    
    for i, stage in enumerate(stages):
        with cols[i]:
            # Determine status
            if stage["num"] < current_stage:
                status = "completed"
                status_text = "✓ Completed"
                status_class = "status-completed"
            elif stage["num"] == current_stage:
                status = "active"
                status_text = "● In Progress"
                status_class = "status-active"
            else:
                status = "pending"
                status_text = "○ Pending"
                status_class = "status-pending"
            
            # Check if audited
            stage_key = [AuditStage.DATA_MANAGEMENT, AuditStage.GEOLOGICAL_MODELLING, 
                        AuditStage.RESOURCE_ESTIMATION, AuditStage.REPORT_GENERATION][i]
            audited = stage_key in audit_history
            audit_icon = "🔍" if audited else ""
            
            st.markdown(f"""
            <div class="stage-card {'active' if status == 'active' else 'completed' if status == 'completed' else ''}">
                <div style="font-size: 24px;">{stage['icon']}</div>
                <div class="stage-number">Stage {stage['num']}</div>
                <div class="stage-title">{stage['title']}</div>
                <div class="stage-status {status_class}">{status_text} {audit_icon}</div>
            </div>
            """, unsafe_allow_html=True)


# =============================================================================
# COACHING SYSTEM
# =============================================================================

def render_coaching_panel(stage: int, context: str = ""):
    """Render the coaching panel with contextual guidance."""
    coaching_content = {
        1: {
            "title": "🎓 Data Management Coaching",
            "content": """
**What you're doing:** Loading and validating your drillhole data.

**Why it matters:** Quality data is the foundation of reliable resource estimates. Errors here propagate through the entire workflow.

**Key checks:**
• Ensure all required columns are present (HoleID, X, Y, Z, From, To, Lithology)
• Verify coordinates are in a consistent projection
• Check that From < To for all intervals
• Look for missing values or duplicates

**Pro tip:** Run the Data Management Audit before proceeding to catch issues early!
            """,
            "next_step": "Once your data is validated, select your target seam to begin geological modelling."
        },
        2: {
            "title": "🎓 Geological Modelling Coaching",
            "content": """
**What you're doing:** Creating a 3D representation of your deposit.

**Why it matters:** The geological model defines the shape and extent of your resource. Poor modelling leads to over or under-estimation.

**Key concepts:**
• **Implicit surfaces** - Mathematical surfaces fitted through your data points
• **RBF interpolation** - Creates smooth, geologically realistic surfaces
• **Cross-sections** - 2D slices to validate your model

**Pro tip:** Rotate the 3D model to view from different angles. Check if surfaces honor your drillhole intersections!
            """,
            "next_step": "Review your model carefully, then proceed to resource estimation."
        },
        3: {
            "title": "🎓 Resource Estimation Coaching",
            "content": """
**What you're doing:** Calculating tonnage and classifying your resource.

**Why it matters:** This is the core deliverable - the numbers that drive investment and mining decisions.

**Key concepts:**
• **Tonnage** = Volume × Specific Gravity
• **Classification** based on data confidence:
  - MEASURED: <250m spacing (highest confidence)
  - INDICATED: 250-500m spacing (reasonable confidence)
  - INFERRED: >500m spacing (lower confidence)

**Pro tip:** Always verify your specific gravity value is appropriate for your commodity!
            """,
            "next_step": "Run the Resource Estimation Audit to validate your numbers before reporting."
        },
        4: {
            "title": "🎓 Report Generation Coaching",
            "content": """
**What you're doing:** Creating a compliant resource statement.

**Why it matters:** Reports communicate your findings to stakeholders and must meet regulatory standards.

**Key requirements:**
• JORC/SAMREC compliance
• Competent Person sign-off required
• Clear documentation of assumptions
• Disclosure of limitations

**Pro tip:** The generated report is a template. Always have a qualified CP review before public release!
            """,
            "next_step": "Download your report and have it reviewed by a Competent Person."
        }
    }
    
    if stage in coaching_content:
        content = coaching_content[stage]
        st.markdown(f"""
        <div class="coaching-card">
            <div class="coaching-title">{content['title']}</div>
            <div class="coaching-content">{content['content']}</div>
            <div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid rgba(200, 255, 0, 0.3);">
                <strong style="color: #c8ff00;">Next Step:</strong> 
                <span style="color: #c0c0c0;">{content['next_step']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_quick_help(topic: str):
    """Render quick help tooltips."""
    help_topics = {
        "specific_gravity": "Specific Gravity (SG) is the density of the material in tonnes per cubic meter. Typical values: Coal (1.3-1.6), Iron Ore (3.0-4.5), Chrome (4.0-4.5)",
        "classification": "Resource classification reflects confidence level based on data density. Higher drillhole density = higher confidence = better classification.",
        "thickness": "Seam thickness is calculated as To - From depth. Average thickness is used for volume calculations.",
        "tonnage": "Tonnage = Volume × Specific Gravity. This represents the total mass of material in the deposit."
    }
    
    if topic in help_topics:
        return help_topics[topic]
    return ""


# =============================================================================
# DATA FUNCTIONS
# =============================================================================

def create_sample_data():
    """Create comprehensive sample drillhole data for demonstration."""
    np.random.seed(42)
    data = []
    hole_id = 1
    
    x_base = np.linspace(1000, 3000, 5)
    y_base = np.linspace(1000, 3000, 5)
    
    for x in x_base:
        for y in y_base:
            x_pos = x + np.random.uniform(-50, 50)
            y_pos = y + np.random.uniform(-50, 50)
            z_collar = 500 + 0.05 * (x_pos - 2000) + 0.03 * (y_pos - 2000) + np.random.uniform(-10, 10)
            
            # Coal Seam 1
            from_1 = 20 + np.random.uniform(-2, 2)
            to_1 = from_1 + 3 + np.random.uniform(-0.5, 0.5)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_1, to_1, "COAL_SEAM_1"])
            
            # Interburden
            from_ib = to_1
            to_ib = from_ib + 15 + np.random.uniform(-2, 2)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_ib, to_ib, "SANDSTONE"])
            
            # Coal Seam 2
            from_2 = to_ib
            to_2 = from_2 + 5 + np.random.uniform(-0.8, 0.8)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_2, to_2, "COAL_SEAM_2"])
            
            # Coal Seam 3
            from_3 = to_2 + 8 + np.random.uniform(-1, 1)
            to_3 = from_3 + 2.5 + np.random.uniform(-0.3, 0.3)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_3, to_3, "COAL_SEAM_3"])
            
            # Iron Ore
            from_fe = to_3 + 5 + np.random.uniform(-1, 1)
            to_fe = from_fe + 4 + np.random.uniform(-0.5, 0.5)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_fe, to_fe, "IRON_ORE"])
            
            # Chrome
            from_cr = to_fe + 3 + np.random.uniform(-0.5, 0.5)
            to_cr = from_cr + 2 + np.random.uniform(-0.3, 0.3)
            data.append([f"DH{hole_id:03d}", x_pos, y_pos, z_collar, from_cr, to_cr, "CHROME"])
            
            hole_id += 1
    
    df = pd.DataFrame(data, columns=['HoleID', 'X', 'Y', 'Z', 'From', 'To', 'Lithology'])
    return df


def calculate_drillhole_spacing(df):
    """Calculate average distance between drillholes."""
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
        return "MEASURED", "#00c853"
    elif avg_distance <= 500:
        return "INDICATED", "#c8ff00"
    else:
        return "INFERRED", "#ff9800"


def interpolate_surface(x, y, z, grid_resolution=50):
    """Interpolate a surface from scattered data."""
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


def create_3d_model(df, seam_df, seam_name, show_implicit=True):
    """Create enhanced 3D geological model with South32 styling."""
    fig = go.Figure()
    
    # Drillhole collars
    collars = df.groupby('HoleID')[['X', 'Y', 'Z']].first().reset_index()
    
    fig.add_trace(go.Scatter3d(
        x=collars['X'],
        y=collars['Y'],
        z=collars['Z'],
        mode='markers',
        marker=dict(size=6, color='#c8ff00', symbol='diamond'),
        name='Drillhole Collars',
        hovertemplate='<b>%{text}</b><br>X: %{x:.0f}<br>Y: %{y:.0f}<br>Z: %{z:.0f}<extra></extra>',
        text=collars['HoleID']
    ))
    
    # Drillhole traces
    for hole_id in df['HoleID'].unique():
        hole_data = df[df['HoleID'] == hole_id].iloc[0]
        max_depth = df[df['HoleID'] == hole_id]['To'].max()
        
        fig.add_trace(go.Scatter3d(
            x=[hole_data['X'], hole_data['X']],
            y=[hole_data['Y'], hole_data['Y']],
            z=[hole_data['Z'], hole_data['Z'] - max_depth],
            mode='lines',
            line=dict(color='#4a4a4a', width=2),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Seam intersections
    if len(seam_df) > 0:
        seam_df = seam_df.copy()
        seam_df['Roof_Elevation'] = seam_df['Z'] - seam_df['From']
        seam_df['Floor_Elevation'] = seam_df['Z'] - seam_df['To']
        seam_df['Thickness'] = seam_df['To'] - seam_df['From']
        seam_df['Mid_Elevation'] = (seam_df['Roof_Elevation'] + seam_df['Floor_Elevation']) / 2
        
        fig.add_trace(go.Scatter3d(
            x=seam_df['X'],
            y=seam_df['Y'],
            z=seam_df['Mid_Elevation'],
            mode='markers',
            marker=dict(
                size=8,
                color=seam_df['Thickness'],
                colorscale=[[0, '#1a1a1a'], [0.5, '#c8ff00'], [1, '#00c853']],
                colorbar=dict(title='Thickness (m)', tickfont=dict(color='white')),
                showscale=True
            ),
            name=f'{seam_name} Intersections',
            hovertemplate='<b>%{text}</b><br>Thickness: %{marker.color:.2f}m<extra></extra>',
            text=seam_df['HoleID']
        ))
        
        # Implicit surfaces
        if show_implicit and len(seam_df) >= 4:
            try:
                # Roof surface
                xi, yi, zi_roof = interpolate_surface(
                    seam_df['X'].values,
                    seam_df['Y'].values,
                    seam_df['Roof_Elevation'].values
                )
                
                fig.add_trace(go.Surface(
                    x=xi, y=yi, z=zi_roof,
                    colorscale=[[0, 'rgba(100,100,100,0.6)'], [1, 'rgba(150,150,150,0.6)']],
                    showscale=False,
                    name=f'{seam_name} Roof',
                    opacity=0.5,
                    hoverinfo='skip'
                ))
                
                # Floor surface
                xi, yi, zi_floor = interpolate_surface(
                    seam_df['X'].values,
                    seam_df['Y'].values,
                    seam_df['Floor_Elevation'].values
                )
                
                fig.add_trace(go.Surface(
                    x=xi, y=yi, z=zi_floor,
                    colorscale=[[0, 'rgba(80,60,40,0.6)'], [1, 'rgba(120,90,60,0.6)']],
                    showscale=False,
                    name=f'{seam_name} Floor',
                    opacity=0.5,
                    hoverinfo='skip'
                ))
            except Exception as e:
                pass
    
    # Layout with South32 dark theme
    fig.update_layout(
        scene=dict(
            xaxis=dict(
                title='Easting (m)',
                backgroundcolor='#1a1a1a',
                gridcolor='#3a3a3a',
                showbackground=True,
                color='#a0a0a0'
            ),
            yaxis=dict(
                title='Northing (m)',
                backgroundcolor='#1a1a1a',
                gridcolor='#3a3a3a',
                showbackground=True,
                color='#a0a0a0'
            ),
            zaxis=dict(
                title='Elevation (m)',
                backgroundcolor='#1a1a1a',
                gridcolor='#3a3a3a',
                showbackground=True,
                color='#a0a0a0'
            ),
            bgcolor='#0d0d0d'
        ),
        paper_bgcolor='#0d0d0d',
        plot_bgcolor='#0d0d0d',
        font=dict(color='#ffffff', family='Inter'),
        legend=dict(
            bgcolor='rgba(26, 26, 26, 0.9)',
            bordercolor='#3a3a3a',
            borderwidth=1,
            font=dict(color='#ffffff')
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=600
    )
    
    return fig


def create_cross_section(df, seam_df, seam_name, section_y, tolerance=200):
    """Create 2D cross-section with South32 styling."""
    section_data = seam_df[abs(seam_df['Y'] - section_y) < tolerance].copy()
    section_data = section_data.sort_values('X')
    
    fig = go.Figure()
    
    # Drillholes near section
    all_section = df[abs(df['Y'] - section_y) < tolerance]
    unique_holes = all_section.groupby('HoleID').first().reset_index()
    
    for _, hole in unique_holes.iterrows():
        hole_data = all_section[all_section['HoleID'] == hole['HoleID']]
        max_depth = hole_data['To'].max()
        
        fig.add_trace(go.Scatter(
            x=[hole['X'], hole['X']],
            y=[hole['Z'], hole['Z'] - max_depth],
            mode='lines',
            line=dict(color='#4a4a4a', width=2),
            name=hole['HoleID'],
            showlegend=False
        ))
    
    # Seam intervals
    if len(section_data) > 0:
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Roof_Elevation'],
            mode='lines+markers',
            line=dict(color='#c8ff00', width=3),
            marker=dict(size=8, color='#c8ff00'),
            name=f'{seam_name} Roof'
        ))
        
        fig.add_trace(go.Scatter(
            x=section_data['X'],
            y=section_data['Floor_Elevation'],
            mode='lines+markers',
            line=dict(color='#00c853', width=3),
            marker=dict(size=8, color='#00c853'),
            name=f'{seam_name} Floor'
        ))
        
        # Fill between
        fig.add_trace(go.Scatter(
            x=list(section_data['X']) + list(section_data['X'][::-1]),
            y=list(section_data['Roof_Elevation']) + list(section_data['Floor_Elevation'][::-1]),
            fill='toself',
            fillcolor='rgba(200, 255, 0, 0.2)',
            line=dict(color='rgba(0,0,0,0)'),
            name=f'{seam_name} Seam',
            showlegend=False
        ))
    
    fig.update_layout(
        title=dict(text=f'Cross Section at Y = {section_y:.0f}m', font=dict(color='#ffffff')),
        xaxis_title='Easting (m)',
        yaxis_title='Elevation (m)',
        paper_bgcolor='#0d0d0d',
        plot_bgcolor='#1a1a1a',
        font=dict(color='#a0a0a0', family='Inter'),
        legend=dict(bgcolor='rgba(26, 26, 26, 0.9)', bordercolor='#3a3a3a'),
        xaxis=dict(gridcolor='#3a3a3a', zerolinecolor='#3a3a3a'),
        yaxis=dict(gridcolor='#3a3a3a', zerolinecolor='#3a3a3a'),
        height=400
    )
    
    return fig


def create_thickness_map(seam_df, seam_name):
    """Create thickness contour map with South32 styling."""
    fig = go.Figure()
    
    fig.add_trace(go.Contour(
        x=seam_df['X'],
        y=seam_df['Y'],
        z=seam_df['Thickness'],
        colorscale=[[0, '#1a1a1a'], [0.25, '#3a3a3a'], [0.5, '#c8ff00'], [0.75, '#00c853'], [1, '#00ff88']],
        contours=dict(
            showlabels=True,
            labelfont=dict(size=10, color='white')
        ),
        colorbar=dict(title='Thickness (m)', tickfont=dict(color='white'))
    ))
    
    fig.add_trace(go.Scatter(
        x=seam_df['X'],
        y=seam_df['Y'],
        mode='markers',
        marker=dict(size=10, color='#c8ff00', symbol='circle', line=dict(width=1, color='#ffffff')),
        text=[f"{t:.2f}m" for t in seam_df['Thickness']],
        hovertemplate='<b>%{text}</b><br>X: %{x:.0f}<br>Y: %{y:.0f}<extra></extra>',
        name='Drillholes'
    ))
    
    fig.update_layout(
        title=dict(text=f'{seam_name} Thickness Distribution', font=dict(color='#ffffff')),
        xaxis_title='Easting (m)',
        yaxis_title='Northing (m)',
        paper_bgcolor='#0d0d0d',
        plot_bgcolor='#1a1a1a',
        font=dict(color='#a0a0a0', family='Inter'),
        xaxis=dict(gridcolor='#3a3a3a', scaleanchor='y'),
        yaxis=dict(gridcolor='#3a3a3a'),
        height=500
    )
    
    return fig


def generate_pdf_report(seam_name, tonnage, volume, avg_thickness, classification, 
                       sg, avg_distance, df, audit_results=None):
    """Generate professional PDF report."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Header
    pdf.set_font('Helvetica', 'B', 24)
    pdf.set_text_color(200, 255, 0)
    pdf.cell(0, 15, 'StratAI', ln=True, align='C')
    
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(160, 160, 160)
    pdf.cell(0, 8, 'Professional Resource Estimation Report', ln=True, align='C')
    pdf.cell(0, 6, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}', ln=True, align='C')
    
    pdf.ln(10)
    
    # Resource Summary
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(200, 255, 0)
    pdf.cell(0, 10, f'Resource Estimate: {seam_name}', ln=True)
    
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(0, 0, 0)
    
    # Table
    pdf.set_fill_color(240, 240, 240)
    pdf.set_font('Helvetica', 'B', 10)
    pdf.cell(60, 8, 'Parameter', 1, 0, 'C', True)
    pdf.cell(60, 8, 'Value', 1, 0, 'C', True)
    pdf.cell(60, 8, 'Unit', 1, 1, 'C', True)
    
    pdf.set_font('Helvetica', '', 10)
    data = [
        ('Classification', classification, '-'),
        ('Total Tonnage', f'{tonnage:,.0f}', 't'),
        ('Total Volume', f'{volume:,.0f}', 'm3'),
        ('Average Thickness', f'{avg_thickness:.2f}', 'm'),
        ('Specific Gravity', f'{sg:.2f}', 't/m3'),
        ('Drillhole Spacing', f'{avg_distance:.0f}', 'm'),
        ('Number of Drillholes', f'{df["HoleID"].nunique()}', '-')
    ]
    
    for row in data:
        pdf.cell(60, 8, row[0], 1, 0, 'L')
        pdf.cell(60, 8, row[1], 1, 0, 'C')
        pdf.cell(60, 8, row[2], 1, 1, 'C')
    
    pdf.ln(10)
    
    # Audit Results
    if audit_results:
        pdf.set_font('Helvetica', 'B', 12)
        pdf.set_text_color(200, 255, 0)
        pdf.cell(0, 10, 'Quality Assessment', ln=True)
        pdf.set_font('Helvetica', '', 10)
        pdf.set_text_color(0, 0, 0)
        
        for stage, result in audit_results.items():
            if hasattr(result, 'score'):
                pdf.cell(0, 6, f'{result.stage_name}: {result.score:.0f}% - {result.summary}', ln=True)
    
    pdf.ln(5)
    
    # Competent Person Statement
    pdf.set_font('Helvetica', 'B', 12)
    pdf.set_text_color(220, 53, 69)
    pdf.cell(0, 10, 'COMPETENT PERSON STATEMENT', ln=True)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 5,
        'This report has been generated by StratAI v2.1. The information is based on input data and '
        'standard methodologies. Validation by a registered Competent Person (JORC/SAMREC) is required '
        'before public release or investment decisions.'
    )
    
    pdf.ln(10)
    pdf.set_font('Helvetica', '', 8)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 5, 'StratAI v2.1 - Professional Resource Estimation Solution', ln=True, align='C')
    
    return pdf.output()


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    # Initialize session state
    initialize_user_mode()
    
    if 'workflow_stage' not in st.session_state:
        st.session_state.workflow_stage = WorkflowStage.DATA_MANAGEMENT
    if 'gemini_client' not in st.session_state:
        st.session_state.gemini_client = initialize_gemini()
    if 'audit_history' not in st.session_state:
        st.session_state.audit_history = {}
    if 'show_coaching' not in st.session_state:
        st.session_state.show_coaching = True
    if 'df' not in st.session_state:
        st.session_state.df = None
    
    # Mode selection screen
    if st.session_state.get('user_mode') is None:
        render_mode_selector()
        return
    
    # Main application header
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        st.markdown("""
        <div style="display: flex; align-items: center; gap: 15px;">
            <div>
                <span class="hero-title">Strat<span class="hero-accent">AI</span></span>
            </div>
        </div>
        <p style="color: #a0a0a0; margin-top: 5px;">Professional Mineral Resource Estimation</p>
        """, unsafe_allow_html=True)
    
    with col2:
        mode_text = "🎓 BEGINNER" if is_beginner_mode() else "⚡ EXPERT"
        st.markdown(f'<span class="mode-badge">{mode_text}</span>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<span class="version-badge">v2.1.0</span>', unsafe_allow_html=True)
    
    # Workflow Progress
    st.markdown("---")
    render_workflow_progress(st.session_state.workflow_stage, st.session_state.audit_history)
    st.markdown("---")
    
    # ==========================================================================
    # SIDEBAR
    # ==========================================================================
    with st.sidebar:
        st.markdown("## ⛏️ StratAI")
        
        # Mode switcher
        render_mode_switcher()
        
        st.markdown("---")
        
        # Coaching toggle
        st.session_state.show_coaching = st.toggle(
            "🎓 Show Coaching",
            value=st.session_state.show_coaching,
            help="Enable/disable contextual coaching and guidance"
        )
        
        st.markdown("---")
        st.markdown("### 📁 Data Management")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload Drillhole CSV",
            type=['csv'],
            help="Required columns: HoleID, X, Y, Z, From, To, Lithology"
        )
        
        use_demo = st.checkbox("Use Demo Data", value=True if uploaded_file is None else False)
        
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
            st.session_state.df = df
            
            # Validate columns
            required_cols = ['HoleID', 'X', 'Y', 'Z', 'From', 'To', 'Lithology']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing columns: {', '.join(missing_cols)}")
                df = None
            else:
                st.session_state.workflow_stage = WorkflowStage.GEOLOGICAL_MODELLING
                
                st.markdown("---")
                
                # Data Management Audit Button
                if st.button("🔍 Audit Data", use_container_width=True, key="audit_data_btn"):
                    with st.spinner("Running data audit..."):
                        auditor = DataManagementAuditor(df)
                        st.session_state.audit_history[AuditStage.DATA_MANAGEMENT] = auditor.audit()
                    st.success("Data audit complete!")
                
                st.markdown("---")
                st.markdown("### 🎯 Target Selection")
                
                commodity = st.selectbox(
                    "Commodity Type",
                    ["Coal", "Iron Ore", "Chrome"],
                    help="Select the primary commodity"
                )
                
                lithologies = sorted(df['Lithology'].unique())
                target_seam = st.selectbox(
                    "Select Target Seam",
                    lithologies,
                    help="Select the lithology unit to model"
                )
                
                sg_defaults = {"Coal": 1.50, "Iron Ore": 3.50, "Chrome": 4.20}
                sg = st.number_input(
                    "Specific Gravity (SG)",
                    min_value=0.5,
                    max_value=5.0,
                    value=sg_defaults.get(commodity, 2.0),
                    step=0.01,
                    help=render_quick_help("specific_gravity")
                )
                
                st.markdown("---")
                st.markdown("### 📊 Data Summary")
                st.metric("Total Drillholes", df['HoleID'].nunique())
                st.metric("Total Records", len(df))
                st.metric("Lithology Units", len(lithologies))
    
    # ==========================================================================
    # MAIN CONTENT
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
            
            try:
                points = seam_df[['X', 'Y']].values
                hull = ConvexHull(points)
                area = hull.volume
            except:
                area = (seam_df['X'].max() - seam_df['X'].min()) * (seam_df['Y'].max() - seam_df['Y'].min())
            
            volume = area * avg_thickness
            tonnage = volume * sg
            
            st.session_state.workflow_stage = WorkflowStage.RESOURCE_ESTIMATION
            
            # Coaching panel (if enabled)
            if st.session_state.show_coaching:
                render_coaching_panel(st.session_state.workflow_stage)
            
            # Metrics display
            st.markdown(f"## 📈 Resource Estimate: {target_seam}")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Classification", classification, help=render_quick_help("classification"))
            with col2:
                st.metric("Total Tonnage", f"{tonnage:,.0f} t", help=render_quick_help("tonnage"))
            with col3:
                st.metric("Total Volume", f"{volume:,.0f} m³")
            with col4:
                st.metric("Avg Thickness", f"{avg_thickness:.2f} m", help=render_quick_help("thickness"))
            
            col5, col6, col7, col8 = st.columns(4)
            
            with col5:
                st.metric("Drillhole Spacing", f"{avg_distance:.0f} m")
            with col6:
                st.metric("Seam Intersections", len(seam_df))
            with col7:
                st.metric("Estimated Area", f"{area/1e6:.2f} km²")
            with col8:
                st.metric("Specific Gravity", f"{sg:.2f} t/m³")
            
            st.markdown("---")
            
            # Stage Audit Buttons
            audit_col1, audit_col2, audit_col3 = st.columns(3)
            
            with audit_col1:
                if st.button("🔍 Audit Geological Model", use_container_width=True):
                    with st.spinner("Running geological model audit..."):
                        auditor = GeologicalModellingAuditor(df, seam_df, target_seam)
                        st.session_state.audit_history[AuditStage.GEOLOGICAL_MODELLING] = auditor.audit()
                    st.success("Geological model audit complete!")
            
            with audit_col2:
                if st.button("🔍 Audit Resource Estimate", use_container_width=True):
                    with st.spinner("Running resource estimation audit..."):
                        auditor = ResourceEstimationAuditor(
                            df, seam_df, tonnage, volume, classification, avg_distance, sg
                        )
                        st.session_state.audit_history[AuditStage.RESOURCE_ESTIMATION] = auditor.audit()
                    st.success("Resource estimation audit complete!")
            
            with audit_col3:
                if st.button("🔍 Run Full Audit", use_container_width=True):
                    with st.spinner("Running comprehensive audit..."):
                        # Data audit
                        data_auditor = DataManagementAuditor(df)
                        st.session_state.audit_history[AuditStage.DATA_MANAGEMENT] = data_auditor.audit()
                        
                        # Model audit
                        model_auditor = GeologicalModellingAuditor(df, seam_df, target_seam)
                        st.session_state.audit_history[AuditStage.GEOLOGICAL_MODELLING] = model_auditor.audit()
                        
                        # Estimation audit
                        est_auditor = ResourceEstimationAuditor(
                            df, seam_df, tonnage, volume, classification, avg_distance, sg
                        )
                        st.session_state.audit_history[AuditStage.RESOURCE_ESTIMATION] = est_auditor.audit()
                        
                        # Report audit
                        report_auditor = ReportGenerationAuditor(st.session_state.audit_history)
                        st.session_state.audit_history[AuditStage.REPORT_GENERATION] = report_auditor.audit()
                    
                    st.success("Full audit complete!")
            
            # Display audit results if available
            if st.session_state.audit_history:
                with st.expander("📋 View Audit Results", expanded=False):
                    for stage_key, result in st.session_state.audit_history.items():
                        st.markdown(f"### {result.stage_name}")
                        render_audit_results(result)
                        st.markdown("---")
            
            st.markdown("---")
            
            # Visualization tabs
            tab1, tab2, tab3, tab4 = st.tabs([
                "🌐 3D Geological Model",
                "📐 Cross Section",
                "🗺️ Thickness Map",
                "📋 Data Table"
            ])
            
            with tab1:
                st.markdown("### Interactive 3D Implicit Geological Model")
                
                col1, col2 = st.columns([3, 1])
                with col2:
                    show_implicit = st.checkbox("Show Implicit Surfaces", value=True)
                
                fig_3d = create_3d_model(df, seam_df, target_seam, show_implicit)
                st.plotly_chart(fig_3d, use_container_width=True)
                
                if is_beginner_mode():
                    with st.expander("ℹ️ 3D Model Guide"):
                        st.markdown("""
                        **Navigation:**
                        - **Rotate:** Click and drag
                        - **Zoom:** Scroll wheel
                        - **Pan:** Right-click and drag
                        
                        **Layers:**
                        - 💛 Yellow diamonds: Drillhole collars
                        - ⬛ Grey surface: Seam roof
                        - 🟫 Brown surface: Seam floor
                        - 🌈 Colored points: Seam intersections (color = thickness)
                        """)
            
            with tab2:
                st.markdown("### 2D Cross Section View")
                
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
                st.markdown("### Seam Thickness Distribution")
                fig_thickness = create_thickness_map(seam_df, target_seam)
                st.plotly_chart(fig_thickness, use_container_width=True)
            
            with tab4:
                st.markdown("### Drillhole Data")
                
                col1, col2 = st.columns(2)
                with col1:
                    show_all = st.checkbox("Show all lithologies", value=False)
                with col2:
                    show_calcs = st.checkbox("Show calculated fields", value=True)
                
                display_df = df if show_all else seam_df
                
                if show_calcs and not show_all:
                    display_df = display_df.copy()
                
                st.dataframe(display_df.round(2), use_container_width=True, height=400)
                
                csv = display_df.to_csv(index=False)
                st.download_button(
                    "📥 Download Data as CSV",
                    csv,
                    f"{target_seam}_data.csv",
                    "text/csv"
                )
            
            st.markdown("---")
            
            # Report Generation
            st.session_state.workflow_stage = WorkflowStage.REPORT_GENERATION
            
            st.markdown("## 📄 Generate Report")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("""
                Generate a JORC/SAMREC compliant resource statement including:
                - Resource summary table
                - Quality assessment (if audits completed)
                - Classification methodology
                - Competent Person disclaimer
                """)
            
            with col2:
                pdf_bytes = generate_pdf_report(
                    target_seam, tonnage, volume, avg_thickness,
                    classification, sg, avg_distance, df,
                    st.session_state.audit_history if st.session_state.audit_history else None
                )
                
                st.download_button(
                    "📥 Download PDF Report",
                    pdf_bytes,
                    f"StratAI_Report_{target_seam}_{datetime.now().strftime('%Y%m%d')}.pdf",
                    "application/pdf",
                    use_container_width=True
                )
            
            # Classification guidelines
            with st.expander("📚 Classification Guidelines"):
                st.markdown(f"""
                ### Current Classification: **{classification}**
                
                Based on average drillhole spacing of **{avg_distance:.0f}m**:
                
                | Classification | Spacing | Confidence Level |
                |---------------|---------|------------------|
                | MEASURED | < 250m | High - Detailed mine planning |
                | INDICATED | 250-500m | Reasonable - Feasibility studies |
                | INFERRED | > 500m | Low - Requires additional drilling |
                
                **Note:** These are guidelines for stratiform deposits. Actual classification 
                must consider geological complexity and be assessed by a Competent Person.
                """)
    
    else:
        # Welcome screen when no data
        st.markdown("""
        <div style="text-align: center; padding: 50px 20px;">
            <h1 style="color: #c8ff00; font-size: 3rem;">Welcome to StratAI</h1>
            <p style="color: #a0a0a0; font-size: 1.2rem; max-width: 600px; margin: 20px auto;">
                Professional mineral resource estimation for Coal, Iron Ore, and Chrome deposits.
                Upload your drillhole data or use demo data to get started.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        if is_beginner_mode():
            render_stage_guidance(1)


if __name__ == "__main__":
    main()
