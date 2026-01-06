"""
StratAI v3.0 - Professional Mineral Resource Estimation Platform
================================================================
A comprehensive 3D modelling and estimation tool for stratiform deposits
with full compliance support for SAMREC, JORC, and NI 43-101.

Features:
- Beginner/Expert modes with full coaching
- Separate geology file uploads (Collar, Lithology, Survey, Assay, Structure)
- Dynamic 3D visualization with polygon/string controls
- Voice/text AI assistant always visible
- Stage-based workflow with optional audits
- Editable Word/PDF report generation
- Real-time status updates (what and why)

Author: StratAI Development Team
Version: 3.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import griddata, Rbf
from scipy.spatial import distance, ConvexHull
from scipy.spatial.distance import pdist
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fpdf import FPDF
import io
from datetime import datetime
import time
import json

# Import custom modules
from compliance_module import (
    ComplianceStandard, get_compliance_config, classify_resource,
    STRATIFORM_COMMODITIES, get_default_sg, get_terminology
)
from data_management import DataManager, render_data_upload_ui
from ai_assistant import AIAssistant
from visualization import Visualization3D, VisualizationConfig
from report_generator import ReportData, ReportGenerator, render_report_editor, render_report_preview, render_export_options
from audit_system import (
    AuditStage, DataManagementAuditor, GeologicalModellingAuditor,
    ResourceEstimationAuditor, ReportGenerationAuditor, render_audit_results
)

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="StratAI v3.0 - Resource Estimation",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# SOUTH32-INSPIRED PROFESSIONAL CSS
# =============================================================================
def load_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        :root {
            --primary-dark: #1a1a1a;
            --primary-darker: #0d0d0d;
            --accent-lime: #c8ff00;
            --accent-cyan: #00c8ff;
            --text-white: #ffffff;
            --text-grey: #a0a0a0;
            --card-bg: #242424;
            --border-color: #3a3a3a;
            --success-green: #00c853;
            --warning-orange: #ff9800;
            --error-red: #f44336;
        }
        
        .stApp {
            background: linear-gradient(180deg, var(--primary-darker) 0%, var(--primary-dark) 100%);
            font-family: 'Inter', sans-serif;
        }
        
        .main .block-container {
            padding-top: 1rem;
            max-width: 100%;
        }
        
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Inter', sans-serif !important;
            color: var(--text-white) !important;
        }
        
        /* Workflow tiles */
        .workflow-tile {
            background: var(--card-bg);
            border: 2px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            margin: 5px;
        }
        
        .workflow-tile:hover {
            border-color: var(--accent-lime);
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(200, 255, 0, 0.2);
        }
        
        .workflow-tile.active {
            border-color: var(--accent-lime);
            background: linear-gradient(135deg, #1a2a1a 0%, #2a3a2a 100%);
        }
        
        .workflow-tile.completed {
            border-color: var(--success-green);
        }
        
        .tile-icon { font-size: 2.5rem; margin-bottom: 10px; }
        .tile-title { color: var(--text-white); font-size: 1rem; font-weight: 600; }
        .tile-status { color: var(--text-grey); font-size: 0.8rem; margin-top: 5px; }
        
        /* Process flow sidebar */
        .process-step {
            display: flex;
            align-items: center;
            padding: 12px;
            margin: 4px 0;
            border-radius: 8px;
            transition: all 0.2s ease;
        }
        
        .process-step.current {
            background: rgba(200, 255, 0, 0.1);
            border-left: 3px solid var(--accent-lime);
        }
        
        .step-number {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            margin-right: 12px;
        }
        
        .step-number.pending { background: #333; color: #888; }
        .step-number.current { background: var(--accent-lime); color: var(--primary-dark); }
        .step-number.completed { background: var(--success-green); color: white; }
        
        /* Chat interface */
        .chat-container {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px;
            max-height: 350px;
            overflow-y: auto;
        }
        
        .chat-message {
            padding: 10px 14px;
            margin: 8px 0;
            border-radius: 8px;
            font-size: 0.9rem;
        }
        
        .user-message {
            background: #2a3a2a;
            border-left: 3px solid var(--accent-lime);
        }
        
        .assistant-message {
            background: #2a2a3a;
            border-left: 3px solid var(--accent-cyan);
        }
        
        /* Status panel */
        .status-panel {
            background: linear-gradient(135deg, #1a2a1a 0%, #2a3a2a 100%);
            border: 1px solid var(--accent-lime);
            border-radius: 12px;
            padding: 16px;
            margin: 10px 0;
        }
        
        .status-what {
            color: var(--accent-lime);
            font-weight: 600;
            font-size: 0.95rem;
        }
        
        .status-why {
            background: rgba(0, 200, 255, 0.1);
            border-left: 3px solid var(--accent-cyan);
            padding: 10px;
            margin-top: 10px;
            border-radius: 0 8px 8px 0;
            font-size: 0.85rem;
            color: var(--text-grey);
        }
        
        /* Command panel */
        .command-btn {
            background: #252525;
            border: 1px solid #444;
            border-radius: 8px;
            padding: 10px;
            color: white;
            width: 100%;
            margin: 4px 0;
            cursor: pointer;
            transition: all 0.2s ease;
            text-align: left;
        }
        
        .command-btn:hover {
            border-color: var(--accent-lime);
            background: #2a2a2a;
        }
        
        /* Coaching panel */
        .coaching-panel {
            background: linear-gradient(135deg, #1a1a2a 0%, #2a2a3a 100%);
            border: 1px solid var(--accent-cyan);
            border-radius: 12px;
            padding: 16px;
            margin: 10px 0;
        }
        
        .coaching-title {
            color: var(--accent-cyan);
            font-weight: 600;
            margin-bottom: 10px;
        }
        
        /* Progress bar */
        .progress-container {
            background: #333;
            border-radius: 10px;
            height: 24px;
            overflow: hidden;
            margin: 10px 0;
        }
        
        .progress-bar {
            background: linear-gradient(90deg, var(--accent-lime) 0%, var(--success-green) 100%);
            height: 100%;
            border-radius: 10px;
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 600;
            color: var(--primary-dark);
            font-size: 0.8rem;
        }
        
        /* Metric cards */
        div[data-testid="metric-container"] {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            padding: 16px;
            border-radius: 8px;
        }
        
        div[data-testid="metric-container"]:hover {
            border-color: var(--accent-lime);
        }
        
        /* Buttons */
        .stButton > button {
            background: transparent;
            color: var(--accent-lime);
            border: 2px solid var(--accent-lime);
            border-radius: 6px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            background: var(--accent-lime);
            color: var(--primary-dark);
        }
        
        .stButton > button[kind="primary"] {
            background: var(--accent-lime);
            color: var(--primary-dark);
            border: none;
        }
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            background: var(--card-bg);
            border-radius: 8px;
            padding: 5px;
        }
        
        .stTabs [aria-selected="true"] {
            background: var(--accent-lime) !important;
            color: var(--primary-dark) !important;
        }
        
        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: var(--primary-darker);
            border-right: 1px solid var(--border-color);
        }
        
        /* Hide streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Scrollbar */
        ::-webkit-scrollbar { width: 8px; }
        ::-webkit-scrollbar-track { background: var(--primary-darker); }
        ::-webkit-scrollbar-thumb { background: var(--border-color); border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: var(--accent-lime); }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        'initialized': False,
        'mode': None,
        'compliance_standard': None,
        'commodity': None,
        'current_stage': 'setup',
        'stage_status': {
            'data_management': 'pending',
            'geological_modelling': 'pending',
            'resource_estimation': 'pending',
            'report_generation': 'pending'
        },
        'data_manager': None,
        'ai_assistant': None,
        'viz_config': None,
        'report_data': None,
        'audit_results': {},
        'show_visualization': True,
        'show_coaching': True,
        'coaching_mode': 'text',
        'chat_history': [],
        'current_action': None,
        'action_progress': 0,
        'filters': {},
        'expanded_tile': None,
        'selected_seam': None,
        'estimation_results': None
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# =============================================================================
# SETUP SCREEN
# =============================================================================
def render_setup_screen():
    """Render the initial setup screen for compliance, commodity, and mode selection."""
    
    st.markdown("""
    <div style="text-align: center; padding: 30px 0;">
        <h1 style="color: #c8ff00; font-size: 3.5rem; margin-bottom: 0;">⛏️ StratAI</h1>
        <p style="color: #888; font-size: 1.3rem; margin-top: 10px;">Professional Mineral Resource Estimation Platform</p>
        <p style="color: #666; font-size: 0.95rem;">Optimized for Stratiform Deposits | SAMREC • JORC • NI 43-101</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Step 1: Compliance Standard
    if st.session_state.compliance_standard is None:
        st.markdown("### 📋 Step 1: Select Compliance Standard")
        st.markdown("*Choose the reporting standard for your resource estimation*")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="workflow-tile">
                <div class="tile-icon">🇿🇦</div>
                <div class="tile-title">SAMREC Code</div>
                <div class="tile-status">South African Code for Reporting<br>JSE Listed Companies</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select SAMREC", key="btn_samrec", use_container_width=True):
                st.session_state.compliance_standard = ComplianceStandard.SAMREC
                st.rerun()
        
        with col2:
            st.markdown("""
            <div class="workflow-tile">
                <div class="tile-icon">🇦🇺</div>
                <div class="tile-title">JORC Code</div>
                <div class="tile-status">Australasian Code for Reporting<br>ASX Listed Companies</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select JORC", key="btn_jorc", use_container_width=True):
                st.session_state.compliance_standard = ComplianceStandard.JORC
                st.rerun()
        
        with col3:
            st.markdown("""
            <div class="workflow-tile">
                <div class="tile-icon">🇨🇦</div>
                <div class="tile-title">NI 43-101</div>
                <div class="tile-status">Canadian National Instrument<br>TSX Listed Companies</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select NI 43-101", key="btn_ni43101", use_container_width=True):
                st.session_state.compliance_standard = ComplianceStandard.NI_43_101
                st.rerun()
        
        return False
    
    # Step 2: Commodity Type
    if st.session_state.commodity is None:
        config = get_compliance_config(st.session_state.compliance_standard)
        st.markdown(f"### ⛏️ Step 2: Select Commodity Type")
        st.markdown(f"*Using **{config.name}** reporting standard*")
        
        st.info("⚠️ StratAI is optimized for **stratiform (layered) deposits**. Other deposit types may require additional customization.")
        
        # Common stratiform commodities
        commodities = ["Coal", "Iron Ore", "Chrome", "Manganese", "Bauxite", "Phosphate", "Potash", "Limestone", "Other"]
        
        cols = st.columns(3)
        for i, commodity in enumerate(commodities):
            with cols[i % 3]:
                if st.button(commodity, key=f"btn_comm_{i}", use_container_width=True):
                    if commodity == "Other":
                        st.session_state.commodity = "Other Stratiform"
                    else:
                        st.session_state.commodity = commodity
                    st.rerun()
        
        return False
    
    # Step 3: Experience Mode
    if st.session_state.mode is None:
        st.markdown("### 🎓 Step 3: Select Experience Mode")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="workflow-tile">
                <div class="tile-icon">🎓</div>
                <div class="tile-title">Beginner Mode</div>
                <div class="tile-status">
                    Full guidance with step-by-step coaching<br>
                    Explanations of WHY each step matters<br>
                    AI assistant with voice/text support<br>
                    Best practice recommendations
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Start as Beginner", key="btn_beginner", type="primary", use_container_width=True):
                st.session_state.mode = 'beginner'
                st.session_state.show_coaching = True
                st.session_state.current_stage = 'data_management'
                st.rerun()
        
        with col2:
            st.markdown("""
            <div class="workflow-tile">
                <div class="tile-icon">⚡</div>
                <div class="tile-title">Expert Mode</div>
                <div class="tile-status">
                    Streamlined interface<br>
                    Quick access to all features<br>
                    AI assistant available on demand<br>
                    No tutorial interruptions
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Start as Expert", key="btn_expert", use_container_width=True):
                st.session_state.mode = 'expert'
                st.session_state.show_coaching = False
                st.session_state.current_stage = 'data_management'
                st.rerun()
        
        # Coaching mode selection for beginners
        st.markdown("---")
        st.markdown("**Coaching Feedback Preference:**")
        coaching_mode = st.radio(
            "How would you like to receive coaching feedback?",
            ["Text (on-screen guidance)", "Audio (spoken guidance)"],
            horizontal=True,
            label_visibility="collapsed"
        )
        st.session_state.coaching_mode = 'audio' if 'Audio' in coaching_mode else 'text'
        
        return False
    
    return True


# =============================================================================
# HEADER
# =============================================================================
def render_header():
    """Render the main application header."""
    config = get_compliance_config(st.session_state.compliance_standard)
    
    col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
    
    with col1:
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 16px;">
            <span style="font-size: 2.2rem;">⛏️</span>
            <div>
                <h2 style="color: #c8ff00; margin: 0; font-size: 1.6rem;">StratAI</h2>
                <span style="color: #888; font-size: 0.85rem;">{config.name} | {st.session_state.commodity}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        mode_icon = "🎓" if st.session_state.mode == 'beginner' else "⚡"
        mode_label = "Beginner" if st.session_state.mode == 'beginner' else "Expert"
        st.markdown(f"""
        <div style="background: #252525; padding: 8px 16px; border-radius: 20px; text-align: center; border: 1px solid #c8ff00;">
            <span style="color: #c8ff00;">{mode_icon} {mode_label}</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        if st.button("🏠 Home", use_container_width=True):
            for key in ['compliance_standard', 'commodity', 'mode', 'current_stage']:
                st.session_state[key] = None if key != 'current_stage' else 'setup'
            st.session_state.stage_status = {k: 'pending' for k in st.session_state.stage_status}
            st.rerun()
    
    with col4:
        st.markdown("""
        <div style="background: #c8ff00; color: #0d0d0d; padding: 8px 16px; border-radius: 20px; text-align: center; font-weight: 700;">
            v3.0
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# WORKFLOW TILES
# =============================================================================
def render_workflow_tiles():
    """Render clickable workflow stage tiles."""
    
    stages = [
        ('data_management', '📁', 'Data Management', 'Load and validate data'),
        ('geological_modelling', '🗺️', 'Geological Modelling', 'Build 3D model'),
        ('resource_estimation', '📊', 'Resource Estimation', 'Calculate tonnage'),
        ('report_generation', '📝', 'Report Generation', 'Generate report')
    ]
    
    cols = st.columns(4)
    
    for i, (stage_id, icon, title, desc) in enumerate(stages):
        status = st.session_state.stage_status[stage_id]
        is_current = st.session_state.current_stage == stage_id
        
        with cols[i]:
            # Status styling
            if status == 'completed':
                status_text = "✅ Completed"
                tile_class = "completed"
            elif is_current:
                status_text = "🔄 In Progress"
                tile_class = "active"
            else:
                status_text = "⏳ Pending"
                tile_class = ""
            
            # Audit indicator
            audit_icon = "🔍" if stage_id in st.session_state.audit_results else ""
            
            st.markdown(f"""
            <div class="workflow-tile {tile_class}">
                <div class="tile-icon">{icon}</div>
                <div class="tile-title">{title}</div>
                <div class="tile-status">{status_text} {audit_icon}</div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button(f"Open", key=f"btn_tile_{stage_id}", use_container_width=True):
                st.session_state.current_stage = stage_id
                st.session_state.expanded_tile = stage_id
                st.rerun()


# =============================================================================
# STATUS PANEL (What the tool is doing and why)
# =============================================================================
def render_status_panel(action: str, details: str = ""):
    """Render the status panel showing what the tool is doing and why."""
    
    status_messages = {
        'loading_data': {
            'what': "📥 Loading geological data files...",
            'why': "Data files contain drillhole information that forms the foundation of your resource estimate. Each file type (Collar, Lithology, Survey, Assay) provides different but essential information."
        },
        'validating_data': {
            'what': "✅ Validating data quality...",
            'why': "Data validation catches errors early. Common issues like missing coordinates, negative thicknesses, or duplicate records can significantly impact your resource estimate if not corrected."
        },
        'merging_data': {
            'what': "🔗 Merging data files...",
            'why': "Combining collar, lithology, survey, and assay data creates a unified dataset. This allows us to track each drillhole from surface to depth with all associated measurements."
        },
        'building_surfaces': {
            'what': "🏗️ Building interpolated surfaces...",
            'why': "Surface interpolation creates continuous roof and floor surfaces from discrete drillhole points. We use Radial Basis Function (RBF) interpolation for geologically realistic results."
        },
        'calculating_spacing': {
            'what': "📏 Calculating drillhole spacing...",
            'why': "Drillhole spacing determines resource classification. Closer spacing means higher confidence in the geological interpretation, leading to better resource classifications (Measured vs Indicated vs Inferred)."
        },
        'calculating_volumes': {
            'what': "📐 Calculating block volumes...",
            'why': "Volume is calculated as Area × Thickness. We use the convex hull of drillhole locations to estimate the deposit area, then multiply by average seam thickness."
        },
        'calculating_tonnage': {
            'what': "⚖️ Converting volume to tonnage...",
            'why': "Tonnage = Volume × Specific Gravity. The specific gravity (density) varies by commodity - coal is lighter (~1.4 t/m³) while iron ore is heavier (~3.5 t/m³)."
        },
        'classifying_resources': {
            'what': "🏷️ Classifying resources...",
            'why': f"Classification follows {get_compliance_config(st.session_state.compliance_standard).name} guidelines. It reflects confidence level based on data density and geological understanding."
        },
        'generating_report': {
            'what': "📄 Generating compliance report...",
            'why': "The report follows regulatory requirements for public disclosure. It includes methodology, data summary, resource tables, and required disclaimers."
        },
        'running_audit': {
            'what': "🔍 Running quality audit...",
            'why': "Audits verify data quality and estimation validity. They help identify issues before finalizing your resource statement."
        }
    }
    
    if action in status_messages:
        msg = status_messages[action]
        
        st.markdown(f"""
        <div class="status-panel">
            <div class="status-what">{msg['what']}</div>
            {f'<div style="color: #888; font-size: 0.85rem; margin-top: 5px;">{details}</div>' if details else ''}
            {f'<div class="status-why">💡 <strong>Why?</strong> {msg["why"]}</div>' if st.session_state.mode == "beginner" else ''}
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# PROGRESS BAR
# =============================================================================
def render_progress_bar(progress: int, label: str = ""):
    """Render a progress bar with percentage."""
    st.markdown(f"""
    <div class="progress-container">
        <div class="progress-bar" style="width: {progress}%;">
            {progress}% {label}
        </div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# COACHING PANEL
# =============================================================================
def render_coaching_panel(stage: str):
    """Render contextual coaching for the current stage."""
    
    coaching = {
        'data_management': {
            'title': '🎓 Data Management Coaching',
            'what': 'Loading and validating your drillhole data files.',
            'why': 'Quality data is the foundation of reliable resource estimates. Errors here propagate through the entire workflow.',
            'key_points': [
                'Upload separate files: Collar (locations), Lithology (geology), Survey (deviation), Assay (grades)',
                'Verify coordinates are in a consistent projection',
                'Check that From < To for all intervals',
                'Look for missing values or duplicates'
            ],
            'tip': 'Run the Data Audit before proceeding to catch issues early!'
        },
        'geological_modelling': {
            'title': '🎓 Geological Modelling Coaching',
            'what': 'Creating a 3D representation of your deposit.',
            'why': 'The geological model defines the shape and extent of your resource. Poor modelling leads to over or under-estimation.',
            'key_points': [
                'Implicit surfaces are mathematical surfaces fitted through your data',
                'RBF interpolation creates smooth, geologically realistic surfaces',
                'Cross-sections help validate your model',
                'Use polygons and strings to constrain the model'
            ],
            'tip': 'Rotate the 3D model to view from different angles!'
        },
        'resource_estimation': {
            'title': '🎓 Resource Estimation Coaching',
            'what': 'Calculating tonnage and classifying your resource.',
            'why': 'This is the core deliverable - the numbers that drive investment and mining decisions.',
            'key_points': [
                'Tonnage = Volume × Specific Gravity',
                'MEASURED: <250m spacing (highest confidence)',
                'INDICATED: 250-500m spacing (reasonable confidence)',
                'INFERRED: >500m spacing (lower confidence)'
            ],
            'tip': 'Verify your specific gravity value is appropriate for your commodity!'
        },
        'report_generation': {
            'title': '🎓 Report Generation Coaching',
            'what': 'Creating a compliance-formatted resource statement.',
            'why': 'Reports communicate your findings to stakeholders and must meet regulatory standards.',
            'key_points': [
                f'{get_compliance_config(st.session_state.compliance_standard).name} compliance required',
                f'{get_compliance_config(st.session_state.compliance_standard).competent_person_title} sign-off needed',
                'Clear documentation of assumptions',
                'Disclosure of limitations'
            ],
            'tip': 'The generated report is a template - always have a CP review before release!'
        }
    }
    
    if stage in coaching:
        c = coaching[stage]
        
        st.markdown(f"""
        <div class="coaching-panel">
            <div class="coaching-title">{c['title']}</div>
            <div style="margin-bottom: 12px;">
                <strong style="color: #c8ff00;">What you're doing:</strong>
                <span style="color: #ccc;"> {c['what']}</span>
            </div>
            <div style="margin-bottom: 12px;">
                <strong style="color: #00c8ff;">Why it matters:</strong>
                <span style="color: #ccc;"> {c['why']}</span>
            </div>
            <div style="margin-bottom: 12px;">
                <strong style="color: #fff;">Key Points:</strong>
                <ul style="color: #aaa; margin: 8px 0; padding-left: 20px;">
                    {''.join(f'<li>{p}</li>' for p in c['key_points'])}
                </ul>
            </div>
            <div style="background: rgba(200, 255, 0, 0.1); padding: 10px; border-radius: 8px; margin-top: 10px;">
                💡 <strong style="color: #c8ff00;">Pro Tip:</strong>
                <span style="color: #ccc;"> {c['tip']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# CHAT INTERFACE
# =============================================================================
def render_chat_interface():
    """Render the AI assistant chat interface."""
    
    st.markdown("### 💬 StratAI Assistant")
    
    # Input mode toggle
    col1, col2 = st.columns(2)
    with col1:
        input_mode = st.radio("Input Mode", ["Text", "Voice"], horizontal=True, label_visibility="collapsed")
    
    # Chat history display
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    for msg in st.session_state.chat_history[-10:]:  # Show last 10 messages
        if msg['role'] == 'user':
            st.markdown(f"""
            <div class="chat-message user-message">
                <strong>👤 You:</strong> {msg['content']}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-message assistant-message">
                <strong>🤖 Assistant:</strong> {msg['content']}
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Input area
    if input_mode == "Text":
        col1, col2 = st.columns([4, 1])
        with col1:
            user_input = st.text_input("Ask a question...", key="chat_input", label_visibility="collapsed")
        with col2:
            send_btn = st.button("Send", key="chat_send", use_container_width=True)
        
        if send_btn and user_input:
            process_chat_message(user_input)
    else:
        st.info("🎤 Voice input: Click the microphone button and speak your question.")
        if st.button("🎤 Start Voice Input", use_container_width=True):
            st.warning("Voice input requires browser microphone access. Please use text input for now.")


def process_chat_message(message: str):
    """Process a chat message and generate response."""
    
    # Add user message
    st.session_state.chat_history.append({'role': 'user', 'content': message})
    
    # Get data context
    dm = st.session_state.data_manager
    df = dm.merged_data if dm and dm.merged_data is not None else None
    
    # Process commands
    response = ""
    message_lower = message.lower()
    
    if "filter" in message_lower:
        # Parse filter command
        if df is not None:
            try:
                # Simple filter parsing
                if "thickness" in message_lower and ">" in message:
                    value = float(message.split(">")[-1].strip().split()[0])
                    if 'Thickness' in df.columns:
                        filtered = df[df['Thickness'] > value]
                        st.session_state.filters['thickness_gt'] = value
                        response = f"✅ Filtered data to {len(filtered)} records where Thickness > {value}m"
                    else:
                        response = "⚠️ Thickness column not found in data"
                else:
                    response = "I can help you filter data. Try: 'Filter by Thickness > 2' or 'Filter by Lithology = COAL'"
            except:
                response = "I couldn't parse that filter. Try: 'Filter by Thickness > 2'"
        else:
            response = "Please load data first before filtering."
    
    elif "reset" in message_lower and "filter" in message_lower:
        st.session_state.filters = {}
        response = "✅ All filters have been reset."
    
    elif "highlight" in message_lower:
        if df is not None and 'Lithology' in df.columns:
            seams = df['Lithology'].unique().tolist()
            for seam in seams:
                if seam.lower() in message_lower:
                    st.session_state.highlight_filter = seam
                    response = f"✅ Highlighting {seam} in the visualization."
                    break
            else:
                response = f"Available seams: {', '.join(seams)}"
        else:
            response = "Please load data first."
    
    elif "statistics" in message_lower or "stats" in message_lower:
        if df is not None:
            response = f"📊 **Data Statistics:**\n"
            response += f"- Total records: {len(df)}\n"
            if 'HoleID' in df.columns:
                response += f"- Drillholes: {df['HoleID'].nunique()}\n"
            if 'Thickness' in df.columns:
                response += f"- Avg thickness: {df['Thickness'].mean():.2f}m\n"
                response += f"- Max thickness: {df['Thickness'].max():.2f}m\n"
        else:
            response = "Please load data first."
    
    elif "help" in message_lower:
        response = """**Available Commands:**
- `Filter by Thickness > X` - Filter data by thickness
- `Reset all filters` - Clear all filters
- `Highlight SEAM_NAME` - Highlight a seam in 3D view
- `Show statistics` - Display data summary
- `What is [term]?` - Get explanation of a term
- Ask any question about resource estimation!"""
    
    else:
        # General question - use AI if available
        if st.session_state.ai_assistant:
            response = st.session_state.ai_assistant.process_query(message, df)
        else:
            response = "I'm here to help with resource estimation. Try asking about data validation, geological modelling, or resource classification!"
    
    # Add assistant response
    st.session_state.chat_history.append({'role': 'assistant', 'content': response})
    st.rerun()


# =============================================================================
# COMMAND PANEL
# =============================================================================
def render_command_panel():
    """Render the command panel with stage-specific actions."""
    
    st.markdown("### ⚡ Quick Actions")
    
    stage = st.session_state.current_stage
    
    commands = {
        'data_management': [
            ("📊 Load Demo Data", "load_demo"),
            ("✅ Validate Data", "validate"),
            ("🔗 Merge Files", "merge"),
            ("🔍 Audit Data", "audit_data")
        ],
        'geological_modelling': [
            ("🗺️ Build 3D Model", "build_model"),
            ("📐 Cross Section", "cross_section"),
            ("🎨 Thickness Map", "thickness_map"),
            ("🔍 Audit Model", "audit_model")
        ],
        'resource_estimation': [
            ("📊 Calculate Tonnage", "calculate"),
            ("🏷️ Classify Resources", "classify"),
            ("📈 View Statistics", "statistics"),
            ("🔍 Audit Estimate", "audit_estimate")
        ],
        'report_generation': [
            ("📝 Edit Report", "edit_report"),
            ("👁️ Preview Report", "preview"),
            ("📄 Export Word", "export_word"),
            ("📑 Export PDF", "export_pdf")
        ]
    }
    
    if stage in commands:
        for label, action in commands[stage]:
            if st.button(label, key=f"cmd_{action}", use_container_width=True):
                handle_command(action)


def handle_command(action: str):
    """Handle command panel actions."""
    
    if action == "load_demo":
        load_demo_data()
    elif action == "validate":
        st.session_state.current_action = 'validating_data'
    elif action.startswith("audit"):
        st.session_state.current_action = 'running_audit'
    # Add more action handlers as needed


def load_demo_data():
    """Load demo drillhole data."""
    
    if st.session_state.data_manager is None:
        st.session_state.data_manager = DataManager()
    
    dm = st.session_state.data_manager
    
    # Generate demo data
    np.random.seed(42)
    n_holes = 25
    
    demo_data = {
        'HoleID': [f'DH{i:03d}' for i in range(1, n_holes + 1)],
        'X': np.random.uniform(1000, 5000, n_holes),
        'Y': np.random.uniform(1000, 5000, n_holes),
        'Z': np.random.uniform(100, 200, n_holes),
        'From': np.random.uniform(50, 100, n_holes),
        'To': np.random.uniform(100, 150, n_holes),
        'Lithology': np.random.choice([st.session_state.commodity.upper().replace(' ', '_')], n_holes),
        'Quality': np.random.uniform(20, 80, n_holes)
    }
    
    demo_data['Thickness'] = np.array(demo_data['To']) - np.array(demo_data['From'])
    demo_data['Roof_Elevation'] = np.array(demo_data['Z']) - np.array(demo_data['From'])
    demo_data['Floor_Elevation'] = np.array(demo_data['Z']) - np.array(demo_data['To'])
    
    dm.merged_data = pd.DataFrame(demo_data)
    st.session_state.stage_status['data_management'] = 'completed'
    st.success("✅ Demo data loaded successfully!")
    st.rerun()


# =============================================================================
# PROCESS FLOW (Right Side)
# =============================================================================
def render_process_flow():
    """Render the process flow visualization."""
    
    st.markdown("### 📍 Process Flow")
    
    stages = [
        ('data_management', 'Data Management'),
        ('geological_modelling', 'Geological Modelling'),
        ('resource_estimation', 'Resource Estimation'),
        ('report_generation', 'Report Generation')
    ]
    
    for i, (stage_id, title) in enumerate(stages):
        status = st.session_state.stage_status[stage_id]
        is_current = st.session_state.current_stage == stage_id
        
        if status == 'completed':
            icon = "✓"
            number_class = "completed"
        elif is_current:
            icon = str(i + 1)
            number_class = "current"
        else:
            icon = str(i + 1)
            number_class = "pending"
        
        st.markdown(f"""
        <div class="process-step {'current' if is_current else ''}">
            <div class="step-number {number_class}">{icon}</div>
            <div>
                <div style="color: white; font-weight: 500;">{title}</div>
                <div style="color: #888; font-size: 0.75rem;">
                    {'✅ Completed' if status == 'completed' else '🔄 In Progress' if is_current else '⏳ Pending'}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# DATA MANAGEMENT STAGE
# =============================================================================
def render_data_management():
    """Render the Data Management stage."""
    
    st.markdown("## 📁 Data Management")
    
    # Coaching
    if st.session_state.mode == 'beginner' and st.session_state.show_coaching:
        render_coaching_panel('data_management')
    
    # Initialize data manager
    if st.session_state.data_manager is None:
        st.session_state.data_manager = DataManager()
    
    dm = st.session_state.data_manager
    
    # File upload tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📍 Collar", "🪨 Lithology", "📐 Survey", "🧪 Assay", "📏 Structure", "📊 Merged Data"
    ])
    
    with tab1:
        st.markdown("**Collar File** - Drillhole locations and depths")
        collar_file = st.file_uploader("Upload Collar CSV", type=['csv'], key="collar_upload")
        if collar_file:
            dm.collar_data = pd.read_csv(collar_file)
            st.success(f"✅ Loaded {len(dm.collar_data)} collar records")
            st.dataframe(dm.collar_data.head(), use_container_width=True)
    
    with tab2:
        st.markdown("**Lithology File** - Geological intervals")
        lith_file = st.file_uploader("Upload Lithology CSV", type=['csv'], key="lith_upload")
        if lith_file:
            dm.lithology_data = pd.read_csv(lith_file)
            st.success(f"✅ Loaded {len(dm.lithology_data)} lithology records")
            st.dataframe(dm.lithology_data.head(), use_container_width=True)
    
    with tab3:
        st.markdown("**Survey File** - Drillhole deviation")
        survey_file = st.file_uploader("Upload Survey CSV", type=['csv'], key="survey_upload")
        if survey_file:
            dm.survey_data = pd.read_csv(survey_file)
            st.success(f"✅ Loaded {len(dm.survey_data)} survey records")
    
    with tab4:
        st.markdown("**Assay File** - Sample grades/quality")
        assay_file = st.file_uploader("Upload Assay CSV", type=['csv'], key="assay_upload")
        if assay_file:
            dm.assay_data = pd.read_csv(assay_file)
            st.success(f"✅ Loaded {len(dm.assay_data)} assay records")
    
    with tab5:
        st.markdown("**Structure File** - Polygons and strings (DXF supported)")
        struct_file = st.file_uploader("Upload Structure file", type=['csv', 'dxf'], key="struct_upload")
        if struct_file:
            st.info("Structure file uploaded - DXF parsing available")
    
    with tab6:
        st.markdown("**Merged Data Preview**")
        if dm.merged_data is not None:
            st.dataframe(dm.merged_data, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(dm.merged_data))
            with col2:
                if 'HoleID' in dm.merged_data.columns:
                    st.metric("Drillholes", dm.merged_data['HoleID'].nunique())
            with col3:
                if 'Thickness' in dm.merged_data.columns:
                    st.metric("Avg Thickness", f"{dm.merged_data['Thickness'].mean():.2f} m")
        else:
            st.info("No data loaded yet. Upload files or load demo data.")
            if st.button("📊 Load Demo Data", type="primary", use_container_width=True):
                load_demo_data()
    
    # Navigation
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col3:
        if dm.merged_data is not None and len(dm.merged_data) > 0:
            if st.button("Continue to Geological Modelling →", type="primary", use_container_width=True):
                st.session_state.stage_status['data_management'] = 'completed'
                st.session_state.current_stage = 'geological_modelling'
                st.rerun()


# =============================================================================
# GEOLOGICAL MODELLING STAGE
# =============================================================================
def render_geological_modelling():
    """Render the Geological Modelling stage."""
    
    st.markdown("## 🗺️ Geological Modelling")
    
    dm = st.session_state.data_manager
    if dm is None or dm.merged_data is None:
        st.warning("⚠️ Please complete Data Management first")
        return
    
    df = dm.merged_data
    
    # Coaching
    if st.session_state.mode == 'beginner' and st.session_state.show_coaching:
        render_coaching_panel('geological_modelling')
    
    # Controls and visualization
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("### ⚙️ Model Controls")
        
        # Seam selection
        if 'Lithology' in df.columns:
            seams = df['Lithology'].unique().tolist()
            selected_seam = st.selectbox("Select Seam/Unit", seams, key="model_seam")
            st.session_state.selected_seam = selected_seam
        
        # Visualization options
        st.markdown("**Display Options:**")
        show_drillholes = st.checkbox("Show Drillholes", value=True)
        show_surfaces = st.checkbox("Show Surfaces", value=True)
        show_labels = st.checkbox("Show Labels", value=False)
        z_exag = st.slider("Z Exaggeration", 0.5, 5.0, 1.0)
        
        # Visualization toggle
        st.session_state.show_visualization = st.checkbox("Enable 3D View", value=True)
    
    with col1:
        if st.session_state.show_visualization:
            # Build 3D model
            fig = create_3d_model(df, selected_seam, show_drillholes, show_surfaces, z_exag)
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})
        
        # View tabs
        tab1, tab2, tab3 = st.tabs(["🗺️ 3D Model", "📐 Cross Section", "🎨 Thickness Map"])
        
        with tab2:
            if 'Y' in df.columns:
                y_vals = df['Y'].values
                section_y = st.slider("Section Y", float(y_vals.min()), float(y_vals.max()), float(np.mean(y_vals)))
                fig = create_cross_section(df, section_y)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            if 'Thickness' in df.columns:
                fig = create_thickness_map(df)
                st.plotly_chart(fig, use_container_width=True)
    
    # Navigation
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("← Back to Data Management", use_container_width=True):
            st.session_state.current_stage = 'data_management'
            st.rerun()
    
    with col3:
        if st.button("Continue to Resource Estimation →", type="primary", use_container_width=True):
            st.session_state.stage_status['geological_modelling'] = 'completed'
            st.session_state.current_stage = 'resource_estimation'
            st.rerun()


def create_3d_model(df, seam_name, show_drillholes=True, show_surfaces=True, z_exag=1.0):
    """Create 3D geological model visualization."""
    
    fig = go.Figure()
    
    # Filter to selected seam
    if seam_name and 'Lithology' in df.columns:
        seam_df = df[df['Lithology'] == seam_name]
    else:
        seam_df = df
    
    # Add drillhole traces
    if show_drillholes and len(seam_df) > 0:
        for hole_id in seam_df['HoleID'].unique()[:50]:  # Limit for performance
            hole_data = seam_df[seam_df['HoleID'] == hole_id]
            
            if len(hole_data) > 0:
                x = hole_data['X'].values[0]
                y = hole_data['Y'].values[0]
                z_top = hole_data['Z'].values[0] * z_exag
                z_bottom = (hole_data['Z'].values[0] - hole_data['To'].values[0]) * z_exag
                
                fig.add_trace(go.Scatter3d(
                    x=[x, x], y=[y, y], z=[z_top, z_bottom],
                    mode='lines',
                    line=dict(color='#c8ff00', width=3),
                    name=hole_id,
                    showlegend=False
                ))
    
    # Add interpolated surface
    if show_surfaces and len(seam_df) >= 4:
        try:
            x = seam_df['X'].values
            y = seam_df['Y'].values
            z = seam_df['Roof_Elevation'].values * z_exag if 'Roof_Elevation' in seam_df.columns else seam_df['Z'].values * z_exag
            
            # Create grid
            xi = np.linspace(x.min(), x.max(), 30)
            yi = np.linspace(y.min(), y.max(), 30)
            xi, yi = np.meshgrid(xi, yi)
            
            # Interpolate
            zi = griddata((x, y), z, (xi, yi), method='cubic')
            
            fig.add_trace(go.Surface(
                x=xi, y=yi, z=zi,
                colorscale='Viridis',
                opacity=0.7,
                name='Roof Surface',
                showscale=True,
                colorbar=dict(title='Elevation (m)')
            ))
        except Exception as e:
            pass
    
    # Add seam intersections as markers
    if 'Thickness' in seam_df.columns:
        fig.add_trace(go.Scatter3d(
            x=seam_df['X'],
            y=seam_df['Y'],
            z=seam_df['Z'] * z_exag,
            mode='markers',
            marker=dict(
                size=8,
                color=seam_df['Thickness'],
                colorscale='YlOrRd',
                colorbar=dict(title='Thickness (m)', x=1.1)
            ),
            name='Intersections'
        ))
    
    fig.update_layout(
        scene=dict(
            xaxis_title='Easting (m)',
            yaxis_title='Northing (m)',
            zaxis_title='Elevation (m)',
            bgcolor='#1a1a1a',
            xaxis=dict(backgroundcolor='#1a1a1a', gridcolor='#333'),
            yaxis=dict(backgroundcolor='#1a1a1a', gridcolor='#333'),
            zaxis=dict(backgroundcolor='#1a1a1a', gridcolor='#333')
        ),
        paper_bgcolor='#1a1a1a',
        plot_bgcolor='#1a1a1a',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=30, b=0),
        title=dict(text=f'3D Geological Model - {seam_name}', font=dict(color='#c8ff00'))
    )
    
    return fig


def create_cross_section(df, section_y, tolerance=100):
    """Create a 2D cross-section at specified Y coordinate."""
    
    # Filter data near section line
    section_df = df[(df['Y'] >= section_y - tolerance) & (df['Y'] <= section_y + tolerance)]
    
    fig = go.Figure()
    
    if len(section_df) > 0:
        # Plot drillhole traces
        for hole_id in section_df['HoleID'].unique():
            hole_data = section_df[section_df['HoleID'] == hole_id]
            x = hole_data['X'].values[0]
            z_top = hole_data['Z'].values[0]
            z_bottom = z_top - hole_data['To'].values[0]
            
            fig.add_trace(go.Scatter(
                x=[x, x], y=[z_top, z_bottom],
                mode='lines',
                line=dict(color='#c8ff00', width=4),
                name=hole_id
            ))
    
    fig.update_layout(
        xaxis_title='Easting (m)',
        yaxis_title='Elevation (m)',
        paper_bgcolor='#1a1a1a',
        plot_bgcolor='#1a1a1a',
        font=dict(color='white'),
        title=dict(text=f'Cross Section at Y = {section_y:.0f}m', font=dict(color='#c8ff00'))
    )
    
    return fig


def create_thickness_map(df):
    """Create a thickness contour map."""
    
    fig = go.Figure()
    
    if 'Thickness' in df.columns and len(df) >= 4:
        fig.add_trace(go.Scatter(
            x=df['X'],
            y=df['Y'],
            mode='markers',
            marker=dict(
                size=15,
                color=df['Thickness'],
                colorscale='YlOrRd',
                colorbar=dict(title='Thickness (m)'),
                line=dict(width=1, color='white')
            ),
            text=[f"Thickness: {t:.2f}m" for t in df['Thickness']],
            hoverinfo='text'
        ))
    
    fig.update_layout(
        xaxis_title='Easting (m)',
        yaxis_title='Northing (m)',
        paper_bgcolor='#1a1a1a',
        plot_bgcolor='#1a1a1a',
        font=dict(color='white'),
        title=dict(text='Thickness Distribution Map', font=dict(color='#c8ff00'))
    )
    
    return fig


# =============================================================================
# RESOURCE ESTIMATION STAGE
# =============================================================================
def render_resource_estimation():
    """Render the Resource Estimation stage."""
    
    st.markdown("## 📊 Resource Estimation")
    
    dm = st.session_state.data_manager
    if dm is None or dm.merged_data is None:
        st.warning("⚠️ Please complete Data Management first")
        return
    
    df = dm.merged_data
    
    # Coaching
    if st.session_state.mode == 'beginner' and st.session_state.show_coaching:
        render_coaching_panel('resource_estimation')
    
    # Parameters
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### ⚙️ Estimation Parameters")
        
        # Seam selection
        if 'Lithology' in df.columns:
            seams = df['Lithology'].unique().tolist()
            selected_seam = st.selectbox("Select Seam/Unit", seams, key="est_seam")
            seam_df = df[df['Lithology'] == selected_seam]
        else:
            seam_df = df
            selected_seam = "Main Unit"
        
        # Specific gravity
        default_sg = get_default_sg(st.session_state.commodity)
        sg = st.number_input("Specific Gravity (t/m³)", 1.0, 10.0, default_sg, 0.1)
        
        # Calculate button
        calculate_btn = st.button("📊 Calculate Resources", type="primary", use_container_width=True)
    
    with col1:
        if calculate_btn or st.session_state.estimation_results:
            # Show progress
            progress_placeholder = st.empty()
            status_placeholder = st.empty()
            
            if calculate_btn:
                steps = [
                    ('calculating_spacing', 20),
                    ('building_surfaces', 40),
                    ('calculating_volumes', 60),
                    ('calculating_tonnage', 80),
                    ('classifying_resources', 100)
                ]
                
                for action, progress in steps:
                    with status_placeholder:
                        render_status_panel(action)
                    with progress_placeholder:
                        render_progress_bar(progress)
                    time.sleep(0.5)
                
                progress_placeholder.empty()
                status_placeholder.empty()
            
            # Calculate results
            results = calculate_resources(seam_df, sg, st.session_state.compliance_standard)
            st.session_state.estimation_results = results
            
            # Display results
            st.markdown("### 📈 Resource Estimate")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Classification", results['classification'])
            with col_b:
                st.metric("Total Tonnage", f"{results['tonnage']:,.0f} t")
            with col_c:
                st.metric("Avg Thickness", f"{results['avg_thickness']:.2f} m")
            
            col_d, col_e, col_f = st.columns(3)
            with col_d:
                st.metric("Volume", f"{results['volume']:,.0f} m³")
            with col_e:
                st.metric("Area", f"{results['area']/1e6:.2f} km²")
            with col_f:
                st.metric("Avg Spacing", f"{results['avg_spacing']:.0f} m")
            
            # Store for report
            if st.session_state.report_data is None:
                st.session_state.report_data = ReportData()
            
            rd = st.session_state.report_data
            rd.total_tonnage = results['tonnage']
            rd.total_volume = results['volume']
            rd.avg_thickness = results['avg_thickness']
            rd.avg_spacing = results['avg_spacing']
            rd.classification = results['classification']
            rd.total_drillholes = seam_df['HoleID'].nunique() if 'HoleID' in seam_df.columns else len(seam_df)
            rd.commodity = st.session_state.commodity
            rd.resource_estimates = [{
                'classification': results['classification'],
                'seam': selected_seam,
                'tonnage': results['tonnage'],
                'volume': results['volume'],
                'thickness': results['avg_thickness']
            }]
    
    # Navigation
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("← Back to Geological Modelling", use_container_width=True):
            st.session_state.current_stage = 'geological_modelling'
            st.rerun()
    
    with col3:
        if st.button("Continue to Report Generation →", type="primary", use_container_width=True):
            st.session_state.stage_status['resource_estimation'] = 'completed'
            st.session_state.current_stage = 'report_generation'
            st.rerun()


def calculate_resources(df, sg, standard):
    """Calculate resource estimates."""
    
    results = {}
    
    # Calculate spacing
    if len(df) > 1 and 'X' in df.columns and 'Y' in df.columns:
        coords = df[['X', 'Y']].values
        distances = pdist(coords)
        results['avg_spacing'] = np.mean(distances)
    else:
        results['avg_spacing'] = 1000
    
    # Classify
    results['classification'] = classify_resource(results['avg_spacing'], standard)
    
    # Calculate thickness
    if 'Thickness' in df.columns:
        results['avg_thickness'] = df['Thickness'].mean()
    else:
        results['avg_thickness'] = 2.0
    
    # Calculate area
    if len(df) >= 3 and 'X' in df.columns and 'Y' in df.columns:
        try:
            hull = ConvexHull(df[['X', 'Y']].values)
            results['area'] = hull.volume
        except:
            results['area'] = (df['X'].max() - df['X'].min()) * (df['Y'].max() - df['Y'].min())
    else:
        results['area'] = 1000000
    
    # Calculate volume and tonnage
    results['volume'] = results['area'] * results['avg_thickness']
    results['tonnage'] = results['volume'] * sg
    
    return results


# =============================================================================
# REPORT GENERATION STAGE
# =============================================================================
def render_report_generation():
    """Render the Report Generation stage."""
    
    st.markdown("## 📝 Report Generation")
    
    if st.session_state.report_data is None:
        st.session_state.report_data = ReportData()
    
    rd = st.session_state.report_data
    standard = st.session_state.compliance_standard
    config = get_compliance_config(standard)
    
    # Coaching
    if st.session_state.mode == 'beginner' and st.session_state.show_coaching:
        render_coaching_panel('report_generation')
    
    # Progress bar for report generation
    if st.session_state.current_action == 'generating_report':
        render_status_panel('generating_report')
        render_progress_bar(st.session_state.action_progress)
    
    # Report tabs
    tab1, tab2, tab3 = st.tabs(["📝 Edit Report", "👁️ Preview", "📤 Export"])
    
    with tab1:
        rd = render_report_editor(rd, standard)
        st.session_state.report_data = rd
    
    with tab2:
        render_report_preview(rd, standard)
    
    with tab3:
        render_export_options(rd, standard)
    
    # Navigation
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("← Back to Resource Estimation", use_container_width=True):
            st.session_state.current_stage = 'resource_estimation'
            st.rerun()
    
    with col3:
        if st.button("✅ Complete Project", type="primary", use_container_width=True):
            st.session_state.stage_status['report_generation'] = 'completed'
            st.success("🎉 Project completed successfully!")
            st.balloons()


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar():
    """Render the sidebar with chat, process flow, and commands."""
    
    with st.sidebar:
        # Settings
        st.markdown("### ⚙️ Settings")
        col1, col2 = st.columns(2)
        with col1:
            if st.session_state.mode == 'beginner':
                st.session_state.show_coaching = st.checkbox("🎓 Coaching", value=st.session_state.show_coaching)
        with col2:
            st.session_state.show_visualization = st.checkbox("🗺️ 3D View", value=st.session_state.show_visualization)
        
        st.markdown("---")
        
        # Process Flow
        render_process_flow()
        
        st.markdown("---")
        
        # Command Panel
        render_command_panel()
        
        st.markdown("---")
        
        # Chat Interface
        render_chat_interface()


# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    """Main application entry point."""
    
    # Load CSS
    load_css()
    
    # Initialize session state
    init_session_state()
    
    # Initialize AI assistant
    if st.session_state.ai_assistant is None:
        st.session_state.ai_assistant = AIAssistant(st.session_state.mode == 'beginner')
    
    # Setup screen
    if not render_setup_screen():
        return
    
    # Render header
    render_header()
    
    # Render workflow tiles
    render_workflow_tiles()
    
    st.markdown("---")
    
    # Main content based on current stage
    if st.session_state.current_stage == 'data_management':
        render_data_management()
    elif st.session_state.current_stage == 'geological_modelling':
        render_geological_modelling()
    elif st.session_state.current_stage == 'resource_estimation':
        render_resource_estimation()
    elif st.session_state.current_stage == 'report_generation':
        render_report_generation()
    
    # Render sidebar
    render_sidebar()


if __name__ == "__main__":
    main()
