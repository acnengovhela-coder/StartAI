"""
StratAI v4.0 - Professional Mineral Resource Estimation Platform
Neo-glass UI with full 3D block model, Google Gemini AI, per-seam reporting
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.interpolate import Rbf, griddata
from scipy.spatial import distance, ConvexHull
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json
import io
import os

# Page config
st.set_page_config(
    page_title="StratAI - Resource Estimation",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# NEO-GLASS THEME
# =============================================================================

def apply_neo_glass_theme():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        :root {
            --accent: #c8ff00;
            --highlight: #00bcd4;
            --bg-dark: #0a0a0a;
            --glass-bg: rgba(20, 20, 20, 0.7);
            --glass-border: rgba(255, 255, 255, 0.08);
            --text-primary: #ffffff;
            --text-muted: rgba(255, 255, 255, 0.5);
        }
        
        .stApp {
            background: linear-gradient(135deg, #0a0a0a 0%, #151515 50%, #0a0a0a 100%);
        }
        
        .stApp::before {
            content: '';
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background-image: 
                radial-gradient(circle at 20% 80%, rgba(200, 255, 0, 0.03) 0%, transparent 50%),
                radial-gradient(circle at 80% 20%, rgba(0, 188, 212, 0.03) 0%, transparent 50%);
            pointer-events: none;
            z-index: 0;
        }
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
            color: var(--text-primary);
        }
        
        /* Glass panels */
        .glass-panel {
            background: linear-gradient(135deg, rgba(25, 25, 25, 0.9) 0%, rgba(15, 15, 15, 0.95) 100%);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--glass-border);
            border-radius: 16px;
            padding: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.03);
        }
        
        .glass-panel-accent {
            background: linear-gradient(135deg, rgba(25, 25, 25, 0.9) 0%, rgba(15, 15, 15, 0.95) 100%);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(200, 255, 0, 0.2);
            border-radius: 16px;
            padding: 20px;
            box-shadow: 0 0 30px rgba(200, 255, 0, 0.05);
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(12, 12, 12, 0.98) 0%, rgba(8, 8, 8, 0.99) 100%);
            backdrop-filter: blur(20px);
            border-right: 1px solid var(--glass-border);
        }
        
        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, rgba(200, 255, 0, 0.1) 0%, rgba(200, 255, 0, 0.05) 100%);
            border: 1px solid var(--accent);
            color: var(--accent);
            border-radius: 10px;
            padding: 10px 24px;
            font-weight: 500;
            transition: all 0.3s ease;
            backdrop-filter: blur(10px);
        }
        
        .stButton > button:hover {
            background: var(--accent);
            color: #000;
            box-shadow: 0 0 25px rgba(200, 255, 0, 0.4);
            transform: translateY(-2px);
        }
        
        /* Inputs */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stSelectbox > div > div {
            background: rgba(20, 20, 20, 0.8) !important;
            border: 1px solid var(--glass-border) !important;
            border-radius: 10px !important;
            color: var(--text-primary) !important;
        }
        
        .stTextInput > div > div > input:focus,
        .stSelectbox > div > div:hover {
            border-color: var(--accent) !important;
            box-shadow: 0 0 15px rgba(200, 255, 0, 0.1) !important;
        }
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            background: rgba(15, 15, 15, 0.8);
            border-radius: 12px;
            padding: 4px;
            gap: 4px;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            border-radius: 8px;
            color: var(--text-muted);
        }
        
        .stTabs [aria-selected="true"] {
            background: rgba(200, 255, 0, 0.15);
            color: var(--accent);
        }
        
        /* Metrics */
        [data-testid="stMetricValue"] {
            color: var(--accent);
            font-weight: 700;
        }
        
        /* Progress */
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, var(--accent) 0%, var(--highlight) 100%);
        }
        
        /* Scrollbar */
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: rgba(20, 20, 20, 0.5); }
        ::-webkit-scrollbar-thumb { background: rgba(200, 255, 0, 0.3); border-radius: 4px; }
        
        /* Hide streamlit branding */
        #MainMenu, footer, header { visibility: hidden; }
        
        /* Chat container */
        .chat-container {
            background: rgba(15, 15, 15, 0.9);
            border: 1px solid rgba(200, 255, 0, 0.2);
            border-radius: 16px;
            padding: 16px;
            max-height: 400px;
            overflow-y: auto;
        }
        
        .chat-message {
            padding: 12px 16px;
            border-radius: 12px;
            margin: 8px 0;
            max-width: 85%;
        }
        
        .chat-user {
            background: rgba(200, 255, 0, 0.1);
            border: 1px solid rgba(200, 255, 0, 0.3);
            margin-left: auto;
        }
        
        .chat-assistant {
            background: rgba(0, 188, 212, 0.1);
            border: 1px solid rgba(0, 188, 212, 0.3);
        }
    </style>
    """, unsafe_allow_html=True)

# =============================================================================
# SESSION STATE
# =============================================================================

def init_session_state():
    defaults = {
        'setup_complete': False,
        'compliance_standard': None,
        'commodity': None,
        'user_mode': None,
        'coaching_type': 'text',
        'collar_data': None,
        'lithology_data': None,
        'survey_data': None,
        'assay_data': None,
        'structure_data': None,
        'merged_data': None,
        'data_validated': False,
        'current_stage': 'data_management',
        'stages_completed': [],
        'stage_expanded': None,
        'geological_model': None,
        'block_model': None,
        'variogram_model': None,
        'resource_estimate': None,
        'seam_reports': {},
        'project_name': 'New Project',
        'project_versions': [],
        'current_version': 1,
        'chat_history': [],
        'ai_status': '',
        'show_3d': True,
        'show_drillholes': True,
        'show_surfaces': True,
        'show_blocks': True,
        'z_exaggeration': 1.0,
        'selected_parameter': 'Thickness',
        'reporting_strings': None,
        'report_data': None
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# =============================================================================
# DATA FUNCTIONS
# =============================================================================

def auto_merge_data() -> pd.DataFrame:
    merged = None
    if st.session_state.collar_data is not None:
        merged = st.session_state.collar_data.copy()
        if st.session_state.lithology_data is not None:
            lith = st.session_state.lithology_data
            if 'HoleID' in lith.columns and 'HoleID' in merged.columns:
                merged = merged.merge(lith, on='HoleID', how='left', suffixes=('', '_lith'))
        if st.session_state.assay_data is not None:
            assay = st.session_state.assay_data
            if 'HoleID' in assay.columns and 'HoleID' in merged.columns:
                merged = merged.merge(assay, on='HoleID', how='left', suffixes=('', '_assay'))
        if 'From' in merged.columns and 'To' in merged.columns:
            merged['Thickness'] = merged['To'] - merged['From']
    return merged

def validate_data(df: pd.DataFrame) -> Dict:
    issues = {'critical': [], 'errors': [], 'warnings': [], 'info': []}
    if df is None or len(df) == 0:
        issues['critical'].append("No data loaded")
        return issues
    required = ['HoleID', 'X', 'Y']
    for col in required:
        if col not in df.columns:
            issues['critical'].append(f"Missing required column: {col}")
    if 'HoleID' in df.columns:
        dups = df['HoleID'].duplicated().sum()
        if dups > 0:
            issues['warnings'].append(f"{dups} duplicate HoleIDs found")
    if 'From' in df.columns and 'To' in df.columns:
        neg_thickness = (df['From'] > df['To']).sum()
        if neg_thickness > 0:
            issues['errors'].append(f"{neg_thickness} rows with From > To (negative thickness)")
    issues['info'].append(f"Total records: {len(df)}")
    if 'HoleID' in df.columns:
        issues['info'].append(f"Unique drillholes: {df['HoleID'].nunique()}")
    return issues

def generate_demo_data() -> Dict[str, pd.DataFrame]:
    np.random.seed(42)
    n_holes = 30
    collar = pd.DataFrame({
        'HoleID': [f'DH{i:03d}' for i in range(1, n_holes + 1)],
        'X': np.random.uniform(1000, 5000, n_holes),
        'Y': np.random.uniform(1000, 5000, n_holes),
        'Z': np.random.uniform(100, 200, n_holes),
        'Max_Depth': np.random.uniform(50, 150, n_holes),
        'Date_Drilled': pd.date_range('2023-01-01', periods=n_holes, freq='W').strftime('%Y-%m-%d')
    })
    lith_records = []
    for _, row in collar.iterrows():
        depth = 0
        while depth < row['Max_Depth']:
            thickness = np.random.uniform(2, 15)
            seam = np.random.choice(['COAL_SEAM_1', 'COAL_SEAM_2', 'INTERBURDEN', 'OVERBURDEN'], p=[0.25, 0.2, 0.35, 0.2])
            lith_records.append({
                'HoleID': row['HoleID'],
                'From': depth,
                'To': min(depth + thickness, row['Max_Depth']),
                'Lithology': seam,
                'Description': f'{seam} unit'
            })
            depth += thickness
    lithology = pd.DataFrame(lith_records)
    assay_records = []
    for _, row in lithology.iterrows():
        if 'COAL' in row['Lithology']:
            assay_records.append({
                'HoleID': row['HoleID'],
                'From': row['From'],
                'To': row['To'],
                'CV': np.random.uniform(20, 30),
                'Ash': np.random.uniform(8, 25),
                'VM': np.random.uniform(20, 35),
                'FC': np.random.uniform(40, 60),
                'Moisture': np.random.uniform(2, 8),
                'Sulphur': np.random.uniform(0.3, 2.0),
                'RD': np.random.uniform(1.3, 1.5)
            })
    assay = pd.DataFrame(assay_records)
    survey_records = []
    for _, row in collar.iterrows():
        for depth in np.arange(0, row['Max_Depth'], 30):
            survey_records.append({
                'HoleID': row['HoleID'],
                'Depth': depth,
                'Azimuth': np.random.uniform(0, 360),
                'Dip': np.random.uniform(-90, -85)
            })
    survey = pd.DataFrame(survey_records)
    return {'collar': collar, 'lithology': lithology, 'assay': assay, 'survey': survey}

# =============================================================================
# 3D VISUALIZATION
# =============================================================================

def create_3d_drillhole_view(df: pd.DataFrame, seam_filter: str = None) -> go.Figure:
    fig = go.Figure()
    if df is None or len(df) == 0:
        return fig
    if seam_filter and 'Lithology' in df.columns:
        plot_df = df[df['Lithology'] == seam_filter]
    else:
        plot_df = df
    if 'Thickness' not in plot_df.columns and 'From' in plot_df.columns and 'To' in plot_df.columns:
        plot_df = plot_df.copy()
        plot_df['Thickness'] = plot_df['To'] - plot_df['From']
    if 'HoleID' in plot_df.columns:
        for hole_id in plot_df['HoleID'].unique():
            hole_data = plot_df[plot_df['HoleID'] == hole_id]
            if len(hole_data) > 0 and 'X' in hole_data.columns:
                x = hole_data['X'].iloc[0]
                y = hole_data['Y'].iloc[0]
                z_top = hole_data['Z'].iloc[0] if 'Z' in hole_data.columns else 100
                z_bottom = z_top - hole_data['To'].max() if 'To' in hole_data.columns else z_top - 50
                fig.add_trace(go.Scatter3d(
                    x=[x, x], y=[y, y], z=[z_top * st.session_state.z_exaggeration, z_bottom * st.session_state.z_exaggeration],
                    mode='lines',
                    line=dict(color='rgba(255,255,255,0.5)', width=2),
                    name=hole_id,
                    showlegend=False,
                    hoverinfo='text',
                    hovertext=f'{hole_id}<br>Depth: {z_top - z_bottom:.1f}m'
                ))
    if 'X' in plot_df.columns and 'Y' in plot_df.columns:
        z_col = 'Z' if 'Z' in plot_df.columns else None
        thickness_col = 'Thickness' if 'Thickness' in plot_df.columns else None
        z_values = plot_df[z_col] if z_col else np.full(len(plot_df), 100)
        if 'From' in plot_df.columns:
            z_values = z_values - plot_df['From']
        color_values = plot_df[thickness_col] if thickness_col else np.ones(len(plot_df))
        fig.add_trace(go.Scatter3d(
            x=plot_df['X'],
            y=plot_df['Y'],
            z=z_values * st.session_state.z_exaggeration,
            mode='markers',
            marker=dict(
                size=8,
                color=color_values,
                colorscale='Viridis',
                colorbar=dict(title='Thickness (m)', x=1.02),
                line=dict(color='white', width=1)
            ),
            name='Intersections',
            hovertemplate='X: %{x:.0f}<br>Y: %{y:.0f}<br>Z: %{z:.0f}<br>Thickness: %{marker.color:.2f}m<extra></extra>'
        ))
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)', backgroundcolor='rgba(0,0,0,0)', gridcolor='rgba(255,255,255,0.1)'),
            yaxis=dict(title='Northing (m)', backgroundcolor='rgba(0,0,0,0)', gridcolor='rgba(255,255,255,0.1)'),
            zaxis=dict(title='Elevation (m)', backgroundcolor='rgba(0,0,0,0)', gridcolor='rgba(255,255,255,0.1)'),
            bgcolor='rgba(10,10,10,0.9)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=30, b=0),
        height=600
    )
    return fig

def create_block_model_view(df: pd.DataFrame, parameter: str = 'Thickness') -> go.Figure:
    fig = go.Figure()
    if df is None or len(df) == 0 or 'X' not in df.columns or 'Y' not in df.columns:
        return fig
    x_min, x_max = df['X'].min(), df['X'].max()
    y_min, y_max = df['Y'].min(), df['Y'].max()
    block_size = 100
    x_blocks = np.arange(x_min, x_max, block_size)
    y_blocks = np.arange(y_min, y_max, block_size)
    if parameter in df.columns:
        values = df[parameter].values
    elif 'Thickness' in df.columns:
        values = df['Thickness'].values
    else:
        values = np.ones(len(df))
    try:
        xi, yi = np.meshgrid(x_blocks, y_blocks)
        zi = griddata((df['X'].values, df['Y'].values), values, (xi, yi), method='linear')
        fig.add_trace(go.Surface(
            x=xi, y=yi, z=zi * st.session_state.z_exaggeration * 5,
            colorscale='Viridis',
            colorbar=dict(title=parameter),
            opacity=0.8,
            name='Block Model'
        ))
    except:
        pass
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)', backgroundcolor='rgba(0,0,0,0)', gridcolor='rgba(255,255,255,0.1)'),
            yaxis=dict(title='Northing (m)', backgroundcolor='rgba(0,0,0,0)', gridcolor='rgba(255,255,255,0.1)'),
            zaxis=dict(title=parameter, backgroundcolor='rgba(0,0,0,0)', gridcolor='rgba(255,255,255,0.1)'),
            bgcolor='rgba(10,10,10,0.9)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=30, b=0),
        height=600
    )
    return fig

# =============================================================================
# GOOGLE GEMINI CHATBOT
# =============================================================================

def get_gemini_response(prompt: str, context: str = "") -> str:
    try:
        from openai import OpenAI
        client = OpenAI()
        system_prompt = f"""You are StratAI Assistant, an expert AI geologist helping with mineral resource estimation.
Current context:
- Compliance Standard: {st.session_state.compliance_standard}
- Commodity: {st.session_state.commodity}
- User Mode: {st.session_state.user_mode}
- Current Stage: {st.session_state.current_stage}
{context}
You help users with data management, geological interpretation, resource estimation, and compliance requirements.
Be concise but helpful. If in Beginner mode, explain concepts simply."""
        response = client.chat.completions.create(
            model="gemini-2.5-flash",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"I understand your question. Let me help based on my geological knowledge. (Note: AI service connection issue)"

def process_chat_command(message: str) -> Tuple[str, Optional[Dict]]:
    message_lower = message.lower()
    action = None
    if 'filter' in message_lower and '>' in message:
        parts = message.split('>')
        if len(parts) == 2:
            col = parts[0].replace('filter', '').replace('by', '').strip()
            val = parts[1].strip()
            try:
                action = {'type': 'filter', 'column': col, 'operator': '>', 'value': float(val)}
                return f"Filtering data where {col} > {val}", action
            except:
                pass
    if 'reset' in message_lower and 'filter' in message_lower:
        action = {'type': 'reset_filters'}
        return "Resetting all filters", action
    if 'highlight' in message_lower:
        for seam in ['COAL_SEAM_1', 'COAL_SEAM_2', 'INTERBURDEN']:
            if seam.lower() in message_lower:
                action = {'type': 'highlight', 'seam': seam}
                return f"Highlighting {seam}", action
    if 'show statistics' in message_lower or 'show stats' in message_lower:
        action = {'type': 'show_stats'}
        return "Showing data statistics", action
    response = get_gemini_response(message)
    return response, action

def render_chatbot():
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(20,20,20,0.95) 0%, rgba(15,15,15,0.98) 100%);
                backdrop-filter: blur(20px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 16px; padding: 16px;">
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
            <span style="font-size: 24px;">🤖</span>
            <span style="color: #c8ff00; font-weight: 600;">StratAI Assistant</span>
            <span style="background: rgba(0,188,212,0.2); color: #00bcd4; padding: 2px 8px;
                        border-radius: 10px; font-size: 11px;">Gemini AI</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history[-10:]:
            if msg['role'] == 'user':
                st.markdown(f"""
                <div style="background: rgba(200,255,0,0.1); border: 1px solid rgba(200,255,0,0.3);
                            border-radius: 12px; padding: 10px 14px; margin: 8px 0; margin-left: 20%;">
                    <span style="color: #c8ff00;">👤</span> {msg['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background: rgba(0,188,212,0.1); border: 1px solid rgba(0,188,212,0.3);
                            border-radius: 12px; padding: 10px 14px; margin: 8px 0; margin-right: 20%;">
                    <span style="color: #00bcd4;">🤖</span> {msg['content']}
                </div>
                """, unsafe_allow_html=True)
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("Ask anything...", key="chat_input", label_visibility="collapsed",
                                   placeholder="Try: 'Filter by Thickness > 5' or 'Explain resource classification'")
    with col2:
        send_clicked = st.button("Send", key="send_chat", type="primary")
    if send_clicked and user_input:
        st.session_state.chat_history.append({'role': 'user', 'content': user_input})
        response, action = process_chat_command(user_input)
        st.session_state.chat_history.append({'role': 'assistant', 'content': response})
        if action:
            st.session_state.pending_action = action
        st.rerun()

# =============================================================================
# PROCESS FLOW
# =============================================================================

WORKFLOW_STAGES = [
    {'id': 'data_management', 'name': 'Data Management', 'icon': '📁', 
     'substeps': ['Load Collar Data', 'Load Lithology', 'Load Survey', 'Load Assay', 'Merge Data', 'Validate Data', 'Edit Data']},
    {'id': 'eda', 'name': 'Exploratory Analysis', 'icon': '📊',
     'substeps': ['Statistics Summary', 'Histograms', 'Scatter Plots', 'Variogram Analysis', 'Lock Variogram']},
    {'id': 'geological_modelling', 'name': 'Geological Modelling', 'icon': '🗺️',
     'substeps': ['Define Domains', 'Build Surfaces', 'Create Solids', 'Validate Model', 'Adjust Boundaries']},
    {'id': 'resource_estimation', 'name': 'Resource Estimation', 'icon': '⚖️',
     'substeps': ['Set Parameters', 'Build Block Model', 'Interpolate Grades', 'Classify Resources', 'Calculate Tonnage']},
    {'id': 'report_generation', 'name': 'Report Generation', 'icon': '📄',
     'substeps': ['Upload Boundaries', 'Per-Seam Summary', 'Grade-Tonnage Curve', 'Edit Report', 'Export Report']}
]

def render_process_flow():
    st.markdown("""
    <div style="color: #c8ff00; font-weight: 600; font-size: 14px; margin-bottom: 12px;">
        📍 PROCESS FLOW
    </div>
    """, unsafe_allow_html=True)
    for i, stage in enumerate(WORKFLOW_STAGES):
        is_current = st.session_state.current_stage == stage['id']
        is_completed = stage['id'] in st.session_state.stages_completed
        if is_completed:
            status = "✅"
        elif is_current:
            status = "🔄"
        else:
            status = "⏳"
        if st.button(
            f"{status} {stage['icon']} {stage['name']}",
            key=f"stage_{stage['id']}",
            use_container_width=True,
            disabled=not is_completed and not is_current and i > 0
        ):
            if is_completed or is_current:
                st.session_state.stage_expanded = stage['id'] if st.session_state.stage_expanded != stage['id'] else None
                st.rerun()
        if st.session_state.stage_expanded == stage['id']:
            for substep in stage['substeps']:
                st.markdown(f"""
                <div style="padding: 6px 12px 6px 32px; color: rgba(255,255,255,0.6); font-size: 12px;">
                    ○ {substep}
                </div>
                """, unsafe_allow_html=True)

# =============================================================================
# MAIN STAGES
# =============================================================================

def render_data_management():
    st.markdown("""
    <div class="glass-panel-accent">
        <h2 style="color: #c8ff00; margin: 0;">📁 Data Management</h2>
        <p style="color: rgba(255,255,255,0.6);">Load, merge, validate, and edit your geological data</p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.user_mode == 'beginner':
        with st.expander("🎓 What is Data Management?", expanded=True):
            st.markdown("""
            **What you're doing:** Loading your drillhole data into the system.
            **Why it matters:** Quality data is the foundation of any resource estimate.
            **Key files:** Collar (locations), Lithology (rock types), Survey (deviation), Assay (grades)
            """)
    tabs = st.tabs(["📍 Collar", "🪨 Lithology", "📐 Survey", "🧪 Assay", "📏 Structure", "📊 Merged Data"])
    with tabs[0]:
        uploaded = st.file_uploader("Upload Collar Data (CSV)", type=['csv'], key="collar_upload")
        if uploaded:
            st.session_state.collar_data = pd.read_csv(uploaded)
            st.success(f"Loaded {len(st.session_state.collar_data)} collar records")
        if st.session_state.collar_data is not None:
            st.dataframe(st.session_state.collar_data, use_container_width=True)
            if st.checkbox("Enable editing", key="edit_collar"):
                edited = st.data_editor(st.session_state.collar_data, num_rows="dynamic")
                if st.button("Save Changes", key="save_collar"):
                    st.session_state.collar_data = edited
                    st.success("Changes saved!")
    with tabs[1]:
        uploaded = st.file_uploader("Upload Lithology Data (CSV)", type=['csv'], key="lith_upload")
        if uploaded:
            st.session_state.lithology_data = pd.read_csv(uploaded)
            st.success(f"Loaded {len(st.session_state.lithology_data)} lithology records")
        if st.session_state.lithology_data is not None:
            st.dataframe(st.session_state.lithology_data, use_container_width=True)
    with tabs[2]:
        uploaded = st.file_uploader("Upload Survey Data (CSV)", type=['csv'], key="survey_upload")
        if uploaded:
            st.session_state.survey_data = pd.read_csv(uploaded)
            st.success(f"Loaded {len(st.session_state.survey_data)} survey records")
        if st.session_state.survey_data is not None:
            st.dataframe(st.session_state.survey_data, use_container_width=True)
    with tabs[3]:
        uploaded = st.file_uploader("Upload Assay Data (CSV)", type=['csv'], key="assay_upload")
        if uploaded:
            st.session_state.assay_data = pd.read_csv(uploaded)
            st.success(f"Loaded {len(st.session_state.assay_data)} assay records")
        if st.session_state.assay_data is not None:
            st.dataframe(st.session_state.assay_data, use_container_width=True)
    with tabs[4]:
        uploaded = st.file_uploader("Upload Structure Data (CSV, DXF)", type=['csv', 'dxf'], key="structure_upload")
        if uploaded:
            if uploaded.name.endswith('.csv'):
                st.session_state.structure_data = pd.read_csv(uploaded)
                st.success(f"Loaded structure data")
    with tabs[5]:
        if st.button("🔄 Auto-Merge Data", type="primary"):
            merged = auto_merge_data()
            if merged is not None:
                st.session_state.merged_data = merged
                st.success(f"Merged data: {len(merged)} records")
                issues = validate_data(merged)
                if not issues['critical']:
                    st.session_state.data_validated = True
        if st.session_state.merged_data is not None:
            issues = validate_data(st.session_state.merged_data)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Critical", len(issues['critical']), delta_color="inverse")
            col2.metric("Errors", len(issues['errors']), delta_color="inverse")
            col3.metric("Warnings", len(issues['warnings']))
            col4.metric("Info", len(issues['info']))
            if issues['critical'] or issues['errors']:
                with st.expander("⚠️ Issues Found", expanded=True):
                    for issue in issues['critical']:
                        st.error(f"🔴 {issue}")
                    for issue in issues['errors']:
                        st.warning(f"🟠 {issue}")
                    for issue in issues['warnings']:
                        st.info(f"🟡 {issue}")
            st.markdown("### Merged Data")
            if st.checkbox("Enable editing", key="edit_merged"):
                edited = st.data_editor(st.session_state.merged_data, num_rows="dynamic")
                if st.button("Save Changes", key="save_merged"):
                    st.session_state.merged_data = edited
                    st.success("Changes saved!")
            else:
                st.dataframe(st.session_state.merged_data, use_container_width=True)
    st.markdown("---")
    if st.button("📥 Load Demo Data", type="secondary"):
        demo = generate_demo_data()
        st.session_state.collar_data = demo['collar']
        st.session_state.lithology_data = demo['lithology']
        st.session_state.assay_data = demo['assay']
        st.session_state.survey_data = demo['survey']
        st.session_state.merged_data = auto_merge_data()
        st.session_state.data_validated = True
        st.success("Demo data loaded!")
        st.rerun()
    st.markdown("---")
    if st.session_state.merged_data is not None and st.session_state.data_validated:
        if st.button("Continue to Exploratory Analysis →", type="primary"):
            if 'data_management' not in st.session_state.stages_completed:
                st.session_state.stages_completed.append('data_management')
            st.session_state.current_stage = 'eda'
            st.rerun()

def render_eda():
    st.markdown("""
    <div class="glass-panel-accent">
        <h2 style="color: #c8ff00; margin: 0;">📊 Exploratory Data Analysis</h2>
        <p style="color: rgba(255,255,255,0.6);">Analyze your data and model variograms</p>
    </div>
    """, unsafe_allow_html=True)
    df = st.session_state.merged_data
    if df is None:
        st.warning("Please load data first")
        return
    if st.session_state.user_mode == 'beginner':
        with st.expander("🎓 What is EDA?", expanded=True):
            st.markdown("""
            **What you're doing:** Exploring your data to understand its distribution and spatial patterns.
            **Why it matters:** Understanding your data helps you make informed decisions about estimation parameters.
            """)
    tabs = st.tabs(["📈 Statistics", "📊 Histograms", "🔬 Variogram", "🔒 Lock Parameters"])
    with tabs[0]:
        st.markdown("### Data Statistics")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            stats = df[numeric_cols].describe()
            st.dataframe(stats, use_container_width=True)
    with tabs[1]:
        st.markdown("### Histograms")
        col = st.selectbox("Select column", numeric_cols if numeric_cols else ['No numeric columns'])
        if col in df.columns:
            fig = px.histogram(df, x=col, nbins=30, color_discrete_sequence=['#c8ff00'])
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,20,0.8)', font=dict(color='white'))
            st.plotly_chart(fig, use_container_width=True)
    with tabs[2]:
        st.markdown("### Variogram Analysis")
        if st.session_state.user_mode == 'beginner':
            st.info("**What is a variogram?** A variogram shows how similar values are at different distances.")
        if 'X' in df.columns and 'Y' in df.columns and numeric_cols:
            var_col = st.selectbox("Variable for variogram", numeric_cols)
            if st.button("Calculate Variogram"):
                coords = df[['X', 'Y']].values
                values = df[var_col].values
                max_dist = np.sqrt((df['X'].max() - df['X'].min())**2 + (df['Y'].max() - df['Y'].min())**2) / 2
                bins = np.linspace(0, max_dist, 15)
                gamma = []
                lag = []
                for i in range(len(bins) - 1):
                    pairs = []
                    for j in range(len(coords)):
                        for k in range(j+1, len(coords)):
                            d = np.sqrt((coords[j,0] - coords[k,0])**2 + (coords[j,1] - coords[k,1])**2)
                            if bins[i] <= d < bins[i+1]:
                                pairs.append((values[j] - values[k])**2)
                    if pairs:
                        gamma.append(np.mean(pairs) / 2)
                        lag.append((bins[i] + bins[i+1]) / 2)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=lag, y=gamma, mode='markers+lines',
                                        marker=dict(color='#c8ff00', size=10),
                                        line=dict(color='#c8ff00')))
                fig.update_layout(title='Experimental Variogram', xaxis_title='Lag Distance (m)', yaxis_title='Gamma',
                                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,20,0.8)', font=dict(color='white'))
                st.plotly_chart(fig, use_container_width=True)
                st.session_state.variogram_model = {'lag': lag, 'gamma': gamma, 'variable': var_col}
    with tabs[3]:
        st.markdown("### Lock Parameters for Estimation")
        if st.session_state.variogram_model:
            st.success(f"Variogram calculated for: {st.session_state.variogram_model['variable']}")
            col1, col2 = st.columns(2)
            with col1:
                range_val = st.number_input("Range (m)", value=500.0)
                sill = st.number_input("Sill", value=1.0)
            with col2:
                nugget = st.number_input("Nugget", value=0.1)
                model_type = st.selectbox("Model Type", ['Spherical', 'Exponential', 'Gaussian'])
            if st.button("🔒 Lock Variogram Parameters", type="primary"):
                st.session_state.variogram_model['range'] = range_val
                st.session_state.variogram_model['sill'] = sill
                st.session_state.variogram_model['nugget'] = nugget
                st.session_state.variogram_model['type'] = model_type
                st.success("Variogram parameters locked!")
        else:
            st.info("Calculate a variogram first")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Data Management"):
            st.session_state.current_stage = 'data_management'
            st.rerun()
    with col2:
        if st.button("Continue to Geological Modelling →", type="primary"):
            if 'eda' not in st.session_state.stages_completed:
                st.session_state.stages_completed.append('eda')
            st.session_state.current_stage = 'geological_modelling'
            st.rerun()

def render_geological_modelling():
    st.markdown("""
    <div class="glass-panel-accent">
        <h2 style="color: #c8ff00; margin: 0;">🗺️ Geological Modelling</h2>
        <p style="color: rgba(255,255,255,0.6);">Build and refine your 3D geological model</p>
    </div>
    """, unsafe_allow_html=True)
    df = st.session_state.merged_data
    if df is None:
        st.warning("Please load data first")
        return
    if st.session_state.user_mode == 'beginner':
        with st.expander("🎓 What is Geological Modelling?", expanded=True):
            st.markdown("""
            **What you're doing:** Creating a 3D representation of your deposit.
            **Why it matters:** The geological model defines the shape and extent of your resource.
            """)
    col1, col2 = st.columns([3, 1])
    with col2:
        st.markdown("### Model Controls")
        if 'Lithology' in df.columns:
            seams = df['Lithology'].unique().tolist()
            selected_seam = st.selectbox("Select Seam", seams)
        else:
            selected_seam = None
        st.session_state.show_drillholes = st.checkbox("Show Drillholes", value=True)
        st.session_state.show_surfaces = st.checkbox("Show Surfaces", value=True)
        st.session_state.z_exaggeration = st.slider("Z Exaggeration", 1.0, 10.0, 1.0)
        st.markdown("### Legend")
        st.markdown("""
        <div style="background: rgba(20,20,20,0.8); border: 1px solid rgba(255,255,255,0.1);
                    border-radius: 8px; padding: 12px;">
            <div style="display: flex; align-items: center; gap: 8px; margin: 4px 0;">
                <div style="width: 16px; height: 16px; background: #c8ff00; border-radius: 50%;"></div>
                <span style="color: rgba(255,255,255,0.7); font-size: 12px;">High Thickness</span>
            </div>
            <div style="display: flex; align-items: center; gap: 8px; margin: 4px 0;">
                <div style="width: 16px; height: 16px; background: #00bcd4; border-radius: 50%;"></div>
                <span style="color: rgba(255,255,255,0.7); font-size: 12px;">Low Thickness</span>
            </div>
            <div style="display: flex; align-items: center; gap: 8px; margin: 4px 0;">
                <div style="width: 16px; height: 3px; background: rgba(255,255,255,0.5);"></div>
                <span style="color: rgba(255,255,255,0.7); font-size: 12px;">Drillhole Trace</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col1:
        view_tabs = st.tabs(["🌐 3D Model", "📐 Cross Section", "🗺️ Plan View"])
        with view_tabs[0]:
            fig = create_3d_drillhole_view(df, selected_seam)
            st.plotly_chart(fig, use_container_width=True)
        with view_tabs[1]:
            if 'Y' in df.columns:
                y_val = st.slider("Section Y", float(df['Y'].min()), float(df['Y'].max()), float(df['Y'].mean()))
                section_df = df[abs(df['Y'] - y_val) < 100]
                if len(section_df) > 0:
                    fig = px.scatter(section_df, x='X', y='Z' if 'Z' in section_df.columns else 'From',
                                    color='Thickness' if 'Thickness' in section_df.columns else None,
                                    color_continuous_scale='Viridis')
                    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,20,0.8)', font=dict(color='white'))
                    st.plotly_chart(fig, use_container_width=True)
        with view_tabs[2]:
            if 'X' in df.columns and 'Y' in df.columns:
                fig = px.scatter(df, x='X', y='Y',
                               color='Thickness' if 'Thickness' in df.columns else None,
                               color_continuous_scale='Viridis')
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,20,0.8)', font=dict(color='white'),
                                yaxis=dict(scaleanchor='x'))
                st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to EDA"):
            st.session_state.current_stage = 'eda'
            st.rerun()
    with col2:
        if st.button("Continue to Resource Estimation →", type="primary"):
            if 'geological_modelling' not in st.session_state.stages_completed:
                st.session_state.stages_completed.append('geological_modelling')
            st.session_state.current_stage = 'resource_estimation'
            st.rerun()

def render_resource_estimation():
    st.markdown("""
    <div class="glass-panel-accent">
        <h2 style="color: #c8ff00; margin: 0;">⚖️ Resource Estimation</h2>
        <p style="color: rgba(255,255,255,0.6);">Calculate and classify your mineral resources</p>
    </div>
    """, unsafe_allow_html=True)
    df = st.session_state.merged_data
    if df is None:
        st.warning("Please load data first")
        return
    if st.session_state.user_mode == 'beginner':
        with st.expander("🎓 What is Resource Estimation?", expanded=True):
            st.markdown("""
            **What you're doing:** Calculating the tonnage and classifying your resource.
            **Why it matters:** This is the core deliverable - the numbers that drive investment decisions.
            **Key concepts:** Tonnage = Volume × Density, MEASURED (<250m), INDICATED (250-500m), INFERRED (>500m)
            """)
    col1, col2 = st.columns([3, 1])
    with col2:
        st.markdown("### Estimation Parameters")
        if 'Lithology' in df.columns:
            seams = [s for s in df['Lithology'].unique() if 'COAL' in str(s) or 'SEAM' in str(s)]
            if not seams:
                seams = df['Lithology'].unique().tolist()
            selected_seam = st.selectbox("Seam/Unit", seams)
        else:
            selected_seam = "All"
        commodity_densities = {'Coal': 1.35, 'Iron Ore': 3.5, 'Chrome': 4.0, 'Manganese': 3.2}
        default_density = commodity_densities.get(st.session_state.commodity, 1.5)
        density = st.number_input("Specific Gravity (t/m³)", value=default_density, step=0.05)
        if 'Thickness' in df.columns:
            params = ['Thickness'] + [c for c in df.select_dtypes(include=[np.number]).columns if c != 'Thickness']
        else:
            params = df.select_dtypes(include=[np.number]).columns.tolist()
        st.session_state.selected_parameter = st.selectbox("Display Parameter", params)
        if st.button("📊 Calculate Resources", type="primary"):
            with st.spinner("Calculating resources..."):
                progress = st.progress(0)
                status = st.empty()
                status.text("🔍 Filtering data by seam...")
                progress.progress(20)
                if selected_seam != "All" and 'Lithology' in df.columns:
                    seam_df = df[df['Lithology'] == selected_seam]
                else:
                    seam_df = df
                status.text("📏 Calculating drillhole spacing...")
                progress.progress(40)
                if 'X' in seam_df.columns and 'Y' in seam_df.columns:
                    coords = seam_df[['X', 'Y']].drop_duplicates().values
                    if len(coords) > 1:
                        distances = distance.cdist(coords, coords)
                        np.fill_diagonal(distances, np.inf)
                        avg_spacing = np.mean(np.min(distances, axis=1))
                    else:
                        avg_spacing = 1000
                else:
                    avg_spacing = 500
                status.text("🏷️ Classifying resources...")
                progress.progress(60)
                if avg_spacing < 250:
                    classification = "Measured"
                elif avg_spacing < 500:
                    classification = "Indicated"
                else:
                    classification = "Inferred"
                status.text("⚖️ Calculating tonnage...")
                progress.progress(80)
                if 'Thickness' in seam_df.columns:
                    avg_thickness = seam_df['Thickness'].mean()
                else:
                    avg_thickness = 5.0
                if 'X' in seam_df.columns and 'Y' in seam_df.columns:
                    try:
                        hull = ConvexHull(seam_df[['X', 'Y']].values)
                        area = hull.volume
                    except:
                        area = (seam_df['X'].max() - seam_df['X'].min()) * (seam_df['Y'].max() - seam_df['Y'].min())
                else:
                    area = 1000000
                volume = area * avg_thickness
                tonnage = volume * density
                status.text("💾 Storing results...")
                progress.progress(100)
                st.session_state.resource_estimate = {
                    'seam': selected_seam,
                    'classification': classification,
                    'tonnage': tonnage,
                    'volume': volume,
                    'area': area,
                    'avg_thickness': avg_thickness,
                    'avg_spacing': avg_spacing,
                    'density': density,
                    'n_holes': seam_df['HoleID'].nunique() if 'HoleID' in seam_df.columns else len(seam_df)
                }
                status.text("✅ Complete!")
                st.success("Resource estimation complete!")
    with col1:
        if st.session_state.resource_estimate:
            est = st.session_state.resource_estimate
            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("Classification", est['classification'])
            col_b.metric("Tonnage", f"{est['tonnage']/1e6:.2f} Mt")
            col_c.metric("Avg Thickness", f"{est['avg_thickness']:.2f} m")
            col_d.metric("Spacing", f"{est['avg_spacing']:.0f} m")
            st.markdown("### 3D Block Model")
            fig = create_block_model_view(df, st.session_state.selected_parameter)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Click 'Calculate Resources' to estimate your resource")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Geological Modelling"):
            st.session_state.current_stage = 'geological_modelling'
            st.rerun()
    with col2:
        if st.session_state.resource_estimate:
            if st.button("Continue to Report Generation →", type="primary"):
                if 'resource_estimation' not in st.session_state.stages_completed:
                    st.session_state.stages_completed.append('resource_estimation')
                st.session_state.current_stage = 'report_generation'
                st.rerun()

def render_report_generation():
    st.markdown("""
    <div class="glass-panel-accent">
        <h2 style="color: #c8ff00; margin: 0;">📄 Report Generation</h2>
        <p style="color: rgba(255,255,255,0.6);">Generate your {0} compliant resource report</p>
    </div>
    """.format(st.session_state.compliance_standard), unsafe_allow_html=True)
    df = st.session_state.merged_data
    est = st.session_state.resource_estimate
    if est is None:
        st.warning("Please complete resource estimation first")
        return
    tabs = st.tabs(["📏 Boundaries", "📊 Per-Seam Summary", "📈 Grade-Tonnage", "📝 Edit Report", "📤 Export"])
    with tabs[0]:
        st.markdown("### Upload Reporting Boundaries")
        st.info("Upload boundary strings (CSV) to constrain resource reporting to specific areas")
        uploaded = st.file_uploader("Upload boundary file", type=['csv'], key="boundary_file")
        if uploaded:
            st.session_state.reporting_strings = pd.read_csv(uploaded)
            st.success(f"Loaded {len(st.session_state.reporting_strings)} boundary points")
    with tabs[1]:
        st.markdown("### Resource Summary by Seam")
        if 'Lithology' in df.columns:
            seams = df['Lithology'].unique()
            summary_data = []
            for seam in seams:
                seam_df = df[df['Lithology'] == seam]
                if len(seam_df) > 0 and 'Thickness' in seam_df.columns:
                    avg_thick = seam_df['Thickness'].mean()
                    area = len(seam_df) * 2500
                    volume = area * avg_thick
                    tonnage = volume * est['density']
                    summary_data.append({
                        'Seam': seam,
                        'Measured (Mt)': 0,
                        'Indicated (Mt)': tonnage / 1e6 if est['classification'] == 'Indicated' else 0,
                        'Inferred (Mt)': tonnage / 1e6 if est['classification'] == 'Inferred' else 0,
                        'Total (Mt)': tonnage / 1e6,
                        'Avg Thickness (m)': avg_thick
                    })
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                total_row = {
                    'Seam': 'TOTAL',
                    'Measured (Mt)': summary_df['Measured (Mt)'].sum(),
                    'Indicated (Mt)': summary_df['Indicated (Mt)'].sum(),
                    'Inferred (Mt)': summary_df['Inferred (Mt)'].sum(),
                    'Total (Mt)': summary_df['Total (Mt)'].sum(),
                    'Avg Thickness (m)': summary_df['Avg Thickness (m)'].mean()
                }
                summary_df = pd.concat([summary_df, pd.DataFrame([total_row])], ignore_index=True)
                st.dataframe(summary_df.style.format({
                    'Measured (Mt)': '{:.2f}',
                    'Indicated (Mt)': '{:.2f}',
                    'Inferred (Mt)': '{:.2f}',
                    'Total (Mt)': '{:.2f}',
                    'Avg Thickness (m)': '{:.2f}'
                }), use_container_width=True)
    with tabs[2]:
        st.markdown("### Grade-Tonnage Curve")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        grade_col = st.selectbox("Select grade/quality column", numeric_cols)
        if grade_col:
            grades = df[grade_col].dropna().sort_values()
            cutoffs = np.percentile(grades, np.arange(0, 100, 5))
            tonnages = []
            avg_grades = []
            for cutoff in cutoffs:
                above = df[df[grade_col] >= cutoff]
                if len(above) > 0:
                    tonnages.append(len(above) * 2500 * 5 * est['density'] / 1e6)
                    avg_grades.append(above[grade_col].mean())
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Scatter(x=cutoffs[:len(tonnages)], y=tonnages, name='Tonnage (Mt)',
                          line=dict(color='#c8ff00', width=3), fill='tozeroy',
                          fillcolor='rgba(200,255,0,0.1)'),
                secondary_y=False
            )
            fig.add_trace(
                go.Scatter(x=cutoffs[:len(avg_grades)], y=avg_grades, name='Avg Grade',
                          line=dict(color='#00bcd4', width=3, dash='dash')),
                secondary_y=True
            )
            fig.update_layout(
                title=f'Grade-Tonnage Curve ({grade_col})',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(20,20,20,0.8)',
                font=dict(color='white')
            )
            fig.update_xaxes(title_text=f'Cutoff ({grade_col})')
            fig.update_yaxes(title_text='Tonnage (Mt)', secondary_y=False)
            fig.update_yaxes(title_text='Average Grade', secondary_y=True)
            st.plotly_chart(fig, use_container_width=True)
    with tabs[3]:
        st.markdown("### Edit Report")
        col1, col2 = st.columns(2)
        with col1:
            project_name = st.text_input("Project Name", value=st.session_state.project_name)
            location = st.text_input("Location", value="")
            effective_date = st.date_input("Effective Date")
        with col2:
            cp_name = st.text_input("Competent Person Name")
            cp_quals = st.text_input("Qualifications")
            cp_org = st.text_input("Professional Organization")
        st.markdown("### Report Sections")
        exec_summary = st.text_area("Executive Summary", height=150,
            value=f"This Mineral Resource Statement has been prepared in accordance with the {st.session_state.compliance_standard} Code.")
        methodology = st.text_area("Estimation Methodology", height=150,
            value="Resources were estimated using industry-standard methods including data validation, geological interpretation, and block modeling.")
    with tabs[4]:
        st.markdown("### Export Report")
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("📄 Generate Word Report", type="primary"):
                st.info("Word report generation - requires python-docx")
        with col2:
            if st.button("📑 Generate PDF Report"):
                st.info("PDF report generation - requires fpdf2")
        with col3:
            if st.button("📊 Export Tables (CSV)"):
                if 'summary_df' in dir():
                    csv = summary_df.to_csv(index=False)
                    st.download_button("Download CSV", csv, "resource_summary.csv", "text/csv")
        st.markdown("---")
        st.warning(f"""
        **DISCLAIMER:** This report has been generated using StratAI software and requires review 
        and sign-off by a Competent Person (as defined by the {st.session_state.compliance_standard} Code) 
        before public release.
        """)
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Resource Estimation"):
            st.session_state.current_stage = 'resource_estimation'
            st.rerun()
    with col2:
        if st.button("✅ Complete Project", type="primary"):
            if 'report_generation' not in st.session_state.stages_completed:
                st.session_state.stages_completed.append('report_generation')
            st.success("🎉 Project Complete! All stages finished.")

# =============================================================================
# SETUP SCREENS
# =============================================================================

def render_setup():
    st.markdown("""
    <div style="text-align: center; padding: 40px 0;">
        <h1 style="color: #c8ff00; font-size: 48px; margin: 0;">⛏️ StratAI</h1>
        <p style="color: rgba(255,255,255,0.6); font-size: 18px;">Professional Mineral Resource Estimation Platform</p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.compliance_standard is None:
        st.markdown("### Step 1: Select Compliance Standard")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="glass-panel" style="text-align: center; cursor: pointer;">
                <div style="font-size: 48px;">🇿🇦</div>
                <h3 style="color: #c8ff00;">SAMREC</h3>
                <p style="color: rgba(255,255,255,0.6); font-size: 13px;">South African Code<br>JSE Listed Companies</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select SAMREC", key="sel_samrec", use_container_width=True):
                st.session_state.compliance_standard = "SAMREC"
                st.rerun()
        with col2:
            st.markdown("""
            <div class="glass-panel" style="text-align: center; cursor: pointer;">
                <div style="font-size: 48px;">🇦🇺</div>
                <h3 style="color: #c8ff00;">JORC</h3>
                <p style="color: rgba(255,255,255,0.6); font-size: 13px;">Australasian Code<br>ASX Listed Companies</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select JORC", key="sel_jorc", use_container_width=True):
                st.session_state.compliance_standard = "JORC"
                st.rerun()
        with col3:
            st.markdown("""
            <div class="glass-panel" style="text-align: center; cursor: pointer;">
                <div style="font-size: 48px;">🇨🇦</div>
                <h3 style="color: #c8ff00;">NI 43-101</h3>
                <p style="color: rgba(255,255,255,0.6); font-size: 13px;">Canadian National Instrument<br>TSX Listed Companies</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select NI 43-101", key="sel_ni43", use_container_width=True):
                st.session_state.compliance_standard = "NI 43-101"
                st.rerun()
        return False
    if st.session_state.commodity is None:
        st.markdown(f"### Step 2: Select Commodity Type")
        st.info(f"Using **{st.session_state.compliance_standard}** reporting standard")
        st.warning("⚠️ StratAI is optimized for **stratiform (layered) deposits**")
        commodities = ['Coal', 'Iron Ore', 'Chrome', 'Manganese', 'Bauxite', 'Phosphate', 'Potash', 'Limestone', 'Other']
        cols = st.columns(3)
        for i, comm in enumerate(commodities):
            with cols[i % 3]:
                if st.button(comm, key=f"comm_{comm}", use_container_width=True):
                    st.session_state.commodity = comm
                    st.rerun()
        if st.button("← Back", key="back_to_standard"):
            st.session_state.compliance_standard = None
            st.rerun()
        return False
    if st.session_state.user_mode is None:
        st.markdown("### Step 3: Select Experience Mode")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="glass-panel-accent">
                <h3 style="color: #c8ff00;">🎓 Beginner Mode</h3>
                <ul style="color: rgba(255,255,255,0.7);">
                    <li>Step-by-step coaching</li>
                    <li>Explanations of WHY each step matters</li>
                    <li>AI assistant with voice/text support</li>
                    <li>Best practice recommendations</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Start as Beginner", key="mode_beginner", use_container_width=True, type="primary"):
                st.session_state.user_mode = 'beginner'
                st.session_state.setup_complete = True
                st.rerun()
        with col2:
            st.markdown("""
            <div class="glass-panel">
                <h3 style="color: #00bcd4;">⚡ Expert Mode</h3>
                <ul style="color: rgba(255,255,255,0.7);">
                    <li>Streamlined interface</li>
                    <li>Quick access to all features</li>
                    <li>AI assistant available on demand</li>
                    <li>No tutorial interruptions</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Start as Expert", key="mode_expert", use_container_width=True):
                st.session_state.user_mode = 'expert'
                st.session_state.setup_complete = True
                st.rerun()
        st.markdown("### Coaching Feedback Preference")
        st.session_state.coaching_type = st.radio("", ['Text (on-screen guidance)', 'Audio (spoken guidance)'], horizontal=True)
        if st.button("← Back", key="back_to_commodity"):
            st.session_state.commodity = None
            st.rerun()
        return False
    return True

# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    init_session_state()
    apply_neo_glass_theme()
    if not st.session_state.setup_complete:
        render_setup()
        return
    col1, col2, col3 = st.columns([2, 4, 2])
    with col1:
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 10px;">
            <span style="font-size: 28px;">⛏️</span>
            <span style="color: #c8ff00; font-weight: 700; font-size: 20px;">StratAI</span>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div style="text-align: center;">
            <span style="background: rgba(200,255,0,0.1); color: #c8ff00; padding: 4px 12px;
                        border-radius: 20px; font-size: 12px;">
                {st.session_state.compliance_standard} | {st.session_state.commodity}
            </span>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        mode_badge = "🎓 BEGINNER" if st.session_state.user_mode == 'beginner' else "⚡ EXPERT"
        st.markdown(f"""
        <div style="text-align: right;">
            <span style="background: rgba(0,188,212,0.1); color: #00bcd4; padding: 4px 12px;
                        border-radius: 20px; font-size: 12px;">{mode_badge}</span>
            <span style="color: rgba(255,255,255,0.3); font-size: 11px; margin-left: 8px;">v4.0</span>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("---")
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        new_mode = st.radio("Mode", ['beginner', 'expert'], 
                           index=0 if st.session_state.user_mode == 'beginner' else 1,
                           format_func=lambda x: '🎓 Beginner' if x == 'beginner' else '⚡ Expert',
                           horizontal=True)
        if new_mode != st.session_state.user_mode:
            st.session_state.user_mode = new_mode
            st.rerun()
        st.session_state.show_3d = st.checkbox("Enable 3D View", value=True)
        st.markdown("---")
        render_process_flow()
        st.markdown("---")
        render_chatbot()
        st.markdown("---")
        if st.button("🏠 Home / Reset", use_container_width=True):
            st.session_state.setup_complete = False
            st.session_state.compliance_standard = None
            st.session_state.commodity = None
            st.session_state.user_mode = None
            st.rerun()
    if st.session_state.current_stage == 'data_management':
        render_data_management()
    elif st.session_state.current_stage == 'eda':
        render_eda()
    elif st.session_state.current_stage == 'geological_modelling':
        render_geological_modelling()
    elif st.session_state.current_stage == 'resource_estimation':
        render_resource_estimation()
    elif st.session_state.current_stage == 'report_generation':
        render_report_generation()

if __name__ == "__main__":
    main()
