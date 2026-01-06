"""
StratAI v4.0 - Neo-Glass UI Theme Module
Glassmorphism design with dark background, frosted panels, subtle borders, soft glow
Key rule: 1 accent color (#c8ff00) + 1 highlight color (#00bcd4) only. Everything else neutral.
"""

import streamlit as st

# =============================================================================
# COLOR PALETTE
# =============================================================================

COLORS = {
    # Primary colors
    'accent': '#c8ff00',        # Lime green - primary accent
    'highlight': '#00bcd4',     # Cyan - secondary highlight
    
    # Backgrounds
    'bg_dark': '#0a0a0a',       # Near black
    'bg_panel': 'rgba(20, 20, 20, 0.8)',
    'bg_card': 'rgba(30, 30, 30, 0.6)',
    'bg_glass': 'rgba(40, 40, 40, 0.4)',
    
    # Text
    'text_primary': '#ffffff',
    'text_secondary': 'rgba(255, 255, 255, 0.7)',
    'text_muted': 'rgba(255, 255, 255, 0.5)',
    
    # Status
    'success': '#00c853',
    'warning': '#ffc107',
    'error': '#ff5722',
    'info': '#00bcd4',
    
    # Borders
    'border_accent': 'rgba(200, 255, 0, 0.3)',
    'border_subtle': 'rgba(255, 255, 255, 0.1)',
    'border_glass': 'rgba(255, 255, 255, 0.05)',
    
    # Glow
    'glow_accent': '0 0 20px rgba(200, 255, 0, 0.3)',
    'glow_highlight': '0 0 20px rgba(0, 188, 212, 0.3)',
}

# =============================================================================
# GLOBAL STYLES
# =============================================================================

def apply_neo_glass_theme():
    """Apply the neo-glass theme to the entire app"""
    
    st.markdown(f"""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
        
        /* Root variables */
        :root {{
            --accent: {COLORS['accent']};
            --highlight: {COLORS['highlight']};
            --bg-dark: {COLORS['bg_dark']};
            --bg-panel: {COLORS['bg_panel']};
            --bg-card: {COLORS['bg_card']};
            --bg-glass: {COLORS['bg_glass']};
            --text-primary: {COLORS['text_primary']};
            --text-secondary: {COLORS['text_secondary']};
            --text-muted: {COLORS['text_muted']};
            --border-accent: {COLORS['border_accent']};
            --border-subtle: {COLORS['border_subtle']};
        }}
        
        /* Main app background */
        .stApp {{
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a1a 50%, #0a0a0a 100%);
            background-attachment: fixed;
        }}
        
        /* Add subtle grid pattern */
        .stApp::before {{
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-image: 
                linear-gradient(rgba(200, 255, 0, 0.02) 1px, transparent 1px),
                linear-gradient(90deg, rgba(200, 255, 0, 0.02) 1px, transparent 1px);
            background-size: 50px 50px;
            pointer-events: none;
            z-index: 0;
        }}
        
        /* Typography */
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }}
        
        code, pre, .stCode {{
            font-family: 'JetBrains Mono', monospace;
        }}
        
        /* Headers */
        h1, h2, h3, h4, h5, h6 {{
            font-family: 'Inter', sans-serif;
            font-weight: 600;
            color: var(--text-primary);
        }}
        
        h1 {{ color: var(--accent); }}
        
        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(15, 15, 15, 0.95) 0%, rgba(10, 10, 10, 0.98) 100%);
            backdrop-filter: blur(20px);
            border-right: 1px solid var(--border-subtle);
        }}
        
        [data-testid="stSidebar"] > div:first-child {{
            background: transparent;
        }}
        
        /* Glass panels */
        .glass-panel {{
            background: linear-gradient(135deg, rgba(30, 30, 30, 0.8) 0%, rgba(20, 20, 20, 0.9) 100%);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--border-accent);
            border-radius: 16px;
            padding: 20px;
            box-shadow: 
                0 8px 32px rgba(0, 0, 0, 0.4),
                inset 0 1px 0 rgba(255, 255, 255, 0.05);
        }}
        
        .glass-card {{
            background: rgba(30, 30, 30, 0.6);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 16px;
            transition: all 0.3s ease;
        }}
        
        .glass-card:hover {{
            border-color: var(--border-accent);
            box-shadow: {COLORS['glow_accent']};
            transform: translateY(-2px);
        }}
        
        /* Buttons */
        .stButton > button {{
            background: linear-gradient(135deg, rgba(200, 255, 0, 0.1) 0%, rgba(200, 255, 0, 0.05) 100%);
            border: 1px solid var(--accent);
            color: var(--accent);
            border-radius: 8px;
            padding: 8px 20px;
            font-weight: 500;
            transition: all 0.3s ease;
            backdrop-filter: blur(10px);
        }}
        
        .stButton > button:hover {{
            background: var(--accent);
            color: #000;
            box-shadow: {COLORS['glow_accent']};
            transform: translateY(-1px);
        }}
        
        .stButton > button[kind="primary"] {{
            background: var(--accent);
            color: #000;
            font-weight: 600;
        }}
        
        .stButton > button[kind="primary"]:hover {{
            background: #d4ff33;
            box-shadow: {COLORS['glow_accent']};
        }}
        
        /* Input fields */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stTextArea > div > div > textarea {{
            background: rgba(30, 30, 30, 0.8);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            color: var(--text-primary);
            padding: 10px 14px;
            transition: all 0.3s ease;
        }}
        
        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus,
        .stTextArea > div > div > textarea:focus {{
            border-color: var(--accent);
            box-shadow: 0 0 0 2px rgba(200, 255, 0, 0.1);
        }}
        
        /* Select boxes */
        .stSelectbox > div > div {{
            background: rgba(30, 30, 30, 0.8);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
        }}
        
        .stSelectbox > div > div:hover {{
            border-color: var(--accent);
        }}
        
        /* Sliders */
        .stSlider > div > div > div > div {{
            background: var(--accent);
        }}
        
        .stSlider > div > div > div > div > div {{
            background: var(--accent);
            box-shadow: {COLORS['glow_accent']};
        }}
        
        /* Checkboxes */
        .stCheckbox > label > div[data-testid="stMarkdownContainer"] {{
            color: var(--text-secondary);
        }}
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            background: rgba(20, 20, 20, 0.8);
            border-radius: 12px;
            padding: 4px;
            gap: 4px;
        }}
        
        .stTabs [data-baseweb="tab"] {{
            background: transparent;
            border-radius: 8px;
            color: var(--text-secondary);
            padding: 8px 16px;
        }}
        
        .stTabs [data-baseweb="tab"]:hover {{
            background: rgba(200, 255, 0, 0.1);
            color: var(--accent);
        }}
        
        .stTabs [aria-selected="true"] {{
            background: rgba(200, 255, 0, 0.15);
            color: var(--accent);
            border-bottom: none;
        }}
        
        /* Expanders */
        .streamlit-expanderHeader {{
            background: rgba(30, 30, 30, 0.6);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            color: var(--text-primary);
        }}
        
        .streamlit-expanderHeader:hover {{
            border-color: var(--accent);
            color: var(--accent);
        }}
        
        /* Metrics */
        [data-testid="stMetricValue"] {{
            color: var(--accent);
            font-weight: 600;
        }}
        
        [data-testid="stMetricLabel"] {{
            color: var(--text-muted);
        }}
        
        /* Progress bars */
        .stProgress > div > div > div > div {{
            background: linear-gradient(90deg, var(--accent) 0%, var(--highlight) 100%);
        }}
        
        /* Dataframes */
        .stDataFrame {{
            background: rgba(20, 20, 20, 0.8);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
        }}
        
        /* Plotly charts */
        .js-plotly-plot {{
            border-radius: 12px;
            overflow: hidden;
        }}
        
        /* Scrollbar */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        
        ::-webkit-scrollbar-track {{
            background: rgba(20, 20, 20, 0.5);
        }}
        
        ::-webkit-scrollbar-thumb {{
            background: rgba(200, 255, 0, 0.3);
            border-radius: 4px;
        }}
        
        ::-webkit-scrollbar-thumb:hover {{
            background: rgba(200, 255, 0, 0.5);
        }}
        
        /* Alerts */
        .stAlert {{
            background: rgba(30, 30, 30, 0.8);
            border-radius: 8px;
            backdrop-filter: blur(10px);
        }}
        
        /* File uploader */
        [data-testid="stFileUploader"] {{
            background: rgba(30, 30, 30, 0.6);
            border: 2px dashed var(--border-subtle);
            border-radius: 12px;
            padding: 20px;
        }}
        
        [data-testid="stFileUploader"]:hover {{
            border-color: var(--accent);
        }}
        
        /* Hide Streamlit branding */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{visibility: hidden;}}
    </style>
    """, unsafe_allow_html=True)

# =============================================================================
# UI COMPONENTS
# =============================================================================

def glass_panel(content: str, title: str = None, icon: str = None):
    """Create a glass panel with optional title"""
    title_html = ""
    if title:
        icon_html = f"{icon} " if icon else ""
        title_html = f'<h4 style="color: {COLORS["accent"]}; margin: 0 0 16px 0;">{icon_html}{title}</h4>'
    
    st.markdown(f"""
    <div class="glass-panel">
        {title_html}
        {content}
    </div>
    """, unsafe_allow_html=True)

def glass_card(content: str, title: str = None, accent: bool = False):
    """Create a glass card"""
    border_color = COLORS['accent'] if accent else COLORS['border_subtle']
    title_html = ""
    if title:
        title_html = f'<div style="color: {COLORS["accent"]}; font-weight: 600; margin-bottom: 8px;">{title}</div>'
    
    st.markdown(f"""
    <div style="background: rgba(30, 30, 30, 0.6); backdrop-filter: blur(10px);
                border: 1px solid {border_color}; border-radius: 12px; padding: 16px;
                transition: all 0.3s ease;">
        {title_html}
        <div style="color: {COLORS['text_secondary']};">{content}</div>
    </div>
    """, unsafe_allow_html=True)

def metric_card(label: str, value: str, delta: str = None, icon: str = None):
    """Create a metric card"""
    delta_html = ""
    if delta:
        delta_color = COLORS['success'] if delta.startswith('+') else COLORS['error']
        delta_html = f'<div style="color: {delta_color}; font-size: 12px;">{delta}</div>'
    
    icon_html = f'<div style="font-size: 24px; margin-bottom: 8px;">{icon}</div>' if icon else ""
    
    st.markdown(f"""
    <div style="background: rgba(30, 30, 30, 0.6); backdrop-filter: blur(10px);
                border: 1px solid {COLORS['border_subtle']}; border-radius: 12px;
                padding: 16px; text-align: center;">
        {icon_html}
        <div style="color: {COLORS['text_muted']}; font-size: 12px; text-transform: uppercase;">{label}</div>
        <div style="color: {COLORS['accent']}; font-size: 24px; font-weight: 700; margin: 4px 0;">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)

def status_badge(text: str, status: str = 'default'):
    """Create a status badge"""
    colors = {
        'success': (COLORS['success'], 'rgba(0, 200, 83, 0.1)'),
        'warning': (COLORS['warning'], 'rgba(255, 193, 7, 0.1)'),
        'error': (COLORS['error'], 'rgba(255, 87, 34, 0.1)'),
        'info': (COLORS['highlight'], 'rgba(0, 188, 212, 0.1)'),
        'default': (COLORS['text_secondary'], 'rgba(255, 255, 255, 0.05)')
    }
    
    text_color, bg_color = colors.get(status, colors['default'])
    
    return f"""
    <span style="background: {bg_color}; color: {text_color}; padding: 4px 12px;
                 border-radius: 20px; font-size: 12px; font-weight: 500;">
        {text}
    </span>
    """

def progress_indicator(current: int, total: int, labels: list = None):
    """Create a progress indicator"""
    steps_html = ""
    for i in range(total):
        if i < current:
            status = 'completed'
            color = COLORS['success']
            icon = '✓'
        elif i == current:
            status = 'active'
            color = COLORS['accent']
            icon = '●'
        else:
            status = 'pending'
            color = COLORS['text_muted']
            icon = '○'
        
        label = labels[i] if labels and i < len(labels) else f"Step {i+1}"
        
        connector = ""
        if i < total - 1:
            connector_color = COLORS['success'] if i < current else COLORS['border_subtle']
            connector = f'<div style="flex: 1; height: 2px; background: {connector_color}; margin: 0 8px;"></div>'
        
        steps_html += f"""
        <div style="display: flex; flex-direction: column; align-items: center; min-width: 80px;">
            <div style="width: 32px; height: 32px; border-radius: 50%; background: rgba(30,30,30,0.8);
                        border: 2px solid {color}; display: flex; align-items: center; justify-content: center;
                        color: {color}; font-weight: bold;">{icon}</div>
            <div style="color: {color}; font-size: 11px; margin-top: 4px; text-align: center;">{label}</div>
        </div>
        {connector}
        """
    
    st.markdown(f"""
    <div style="display: flex; align-items: flex-start; justify-content: space-between; padding: 16px 0;">
        {steps_html}
    </div>
    """, unsafe_allow_html=True)

def action_button(label: str, icon: str = None, primary: bool = False, key: str = None):
    """Create a styled action button"""
    icon_html = f"{icon} " if icon else ""
    button_type = "primary" if primary else "secondary"
    return st.button(f"{icon_html}{label}", key=key, type=button_type if primary else "secondary")

def section_header(title: str, icon: str = None, subtitle: str = None):
    """Create a section header"""
    icon_html = f"{icon} " if icon else ""
    subtitle_html = f'<div style="color: {COLORS["text_muted"]}; font-size: 14px; margin-top: 4px;">{subtitle}</div>' if subtitle else ""
    
    st.markdown(f"""
    <div style="margin-bottom: 20px;">
        <h3 style="color: {COLORS['accent']}; margin: 0;">{icon_html}{title}</h3>
        {subtitle_html}
    </div>
    """, unsafe_allow_html=True)

def info_box(message: str, type: str = 'info'):
    """Create an info box"""
    icons = {'info': 'ℹ️', 'success': '✅', 'warning': '⚠️', 'error': '❌'}
    colors = {
        'info': (COLORS['highlight'], 'rgba(0, 188, 212, 0.1)'),
        'success': (COLORS['success'], 'rgba(0, 200, 83, 0.1)'),
        'warning': (COLORS['warning'], 'rgba(255, 193, 7, 0.1)'),
        'error': (COLORS['error'], 'rgba(255, 87, 34, 0.1)')
    }
    
    icon = icons.get(type, 'ℹ️')
    text_color, bg_color = colors.get(type, colors['info'])
    
    st.markdown(f"""
    <div style="background: {bg_color}; border: 1px solid {text_color}30;
                border-radius: 8px; padding: 12px 16px; display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 20px;">{icon}</span>
        <span style="color: {COLORS['text_primary']};">{message}</span>
    </div>
    """, unsafe_allow_html=True)

def legend_item(label: str, color: str, shape: str = 'circle'):
    """Create a legend item"""
    shapes = {
        'circle': 'border-radius: 50%;',
        'square': 'border-radius: 2px;',
        'line': 'height: 3px; width: 20px;'
    }
    
    shape_style = shapes.get(shape, shapes['circle'])
    size = "16px" if shape != 'line' else "3px"
    
    return f"""
    <div style="display: flex; align-items: center; gap: 8px; margin: 4px 0;">
        <div style="width: 16px; height: {size}; background: {color}; {shape_style}"></div>
        <span style="color: {COLORS['text_secondary']}; font-size: 13px;">{label}</span>
    </div>
    """

def render_legend(items: list):
    """Render a complete legend"""
    items_html = "".join([legend_item(item['label'], item['color'], item.get('shape', 'circle')) for item in items])
    
    st.markdown(f"""
    <div style="background: rgba(30, 30, 30, 0.8); border: 1px solid {COLORS['border_subtle']};
                border-radius: 8px; padding: 12px;">
        <div style="color: {COLORS['accent']}; font-weight: 600; margin-bottom: 8px;">📋 Legend</div>
        {items_html}
    </div>
    """, unsafe_allow_html=True)
