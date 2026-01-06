"""
StratAI v4.0 - AI Engine Module
Smart data extraction, validation, and intelligent warnings
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import re
import json
from datetime import datetime

# Try to import OpenAI for Gemini integration
try:
    from openai import OpenAI
    import os
    OPENAI_AVAILABLE = os.environ.get('OPENAI_API_KEY') is not None
except:
    OPENAI_AVAILABLE = False

# =============================================================================
# AI CLIENT
# =============================================================================

def get_ai_client():
    """Get OpenAI client for Gemini API"""
    if OPENAI_AVAILABLE:
        return OpenAI()
    return None

def ai_query(prompt: str, system_prompt: str = None) -> str:
    """Send query to AI and get response"""
    client = get_ai_client()
    if client is None:
        return None
    
    try:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=messages,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return None

# =============================================================================
# DATA EXTRACTION
# =============================================================================

class AIDataExtractor:
    """AI-powered data extraction from geological data"""
    
    def __init__(self):
        self.extracted_params = {}
        self.missing_params = []
        self.warnings = []
        self.suggestions = []
        
    def analyze_data(self, df: pd.DataFrame, file_type: str = 'unknown') -> Dict:
        """
        Analyze data and extract key parameters
        
        Returns:
            Dictionary with extracted parameters and analysis results
        """
        self.extracted_params = {}
        self.missing_params = []
        self.warnings = []
        self.suggestions = []
        
        # Detect column types
        columns = df.columns.tolist()
        column_analysis = self._analyze_columns(df)
        
        # Extract commodity type
        commodity = self._detect_commodity(df, columns)
        if commodity:
            self.extracted_params['commodity'] = commodity
        else:
            self.missing_params.append('commodity')
        
        # Extract density/SG
        density = self._extract_density(df, columns)
        if density:
            self.extracted_params['density'] = density
        else:
            self.missing_params.append('density')
            self.suggestions.append({
                'param': 'density',
                'message': 'Bulk density not found. Please provide specific gravity.',
                'default': self._suggest_density(commodity)
            })
        
        # Extract drill spacing
        spacing = self._calculate_drill_spacing(df, columns)
        if spacing:
            self.extracted_params['drill_spacing'] = spacing
            self.extracted_params['confidence_category'] = self._classify_confidence(spacing)
        
        # Extract cutoff grade
        cutoff = self._detect_cutoff(df, columns)
        if cutoff:
            self.extracted_params['cutoff_grade'] = cutoff
        
        # Detect estimation method
        method = self._suggest_estimation_method(df, columns)
        self.extracted_params['suggested_method'] = method
        
        # Run validation checks
        self._validate_data(df, columns)
        
        return {
            'extracted': self.extracted_params,
            'missing': self.missing_params,
            'warnings': self.warnings,
            'suggestions': self.suggestions,
            'column_analysis': column_analysis
        }
    
    def _analyze_columns(self, df: pd.DataFrame) -> Dict:
        """Analyze column types and contents"""
        analysis = {}
        
        for col in df.columns:
            col_upper = col.upper()
            dtype = str(df[col].dtype)
            
            # Detect column purpose
            purpose = 'unknown'
            if any(x in col_upper for x in ['X', 'EAST', 'LONG']):
                purpose = 'x_coordinate'
            elif any(x in col_upper for x in ['Y', 'NORTH', 'LAT']):
                purpose = 'y_coordinate'
            elif any(x in col_upper for x in ['Z', 'ELEV', 'RL', 'ALT']):
                purpose = 'z_coordinate'
            elif any(x in col_upper for x in ['HOLE', 'BHID', 'ID']):
                purpose = 'hole_id'
            elif any(x in col_upper for x in ['FROM', 'START', 'TOP']):
                purpose = 'from_depth'
            elif any(x in col_upper for x in ['TO', 'END', 'BOTTOM']):
                purpose = 'to_depth'
            elif any(x in col_upper for x in ['THICK', 'WIDTH', 'LENGTH']):
                purpose = 'thickness'
            elif any(x in col_upper for x in ['LITH', 'ROCK', 'UNIT', 'SEAM']):
                purpose = 'lithology'
            elif any(x in col_upper for x in ['GRADE', 'ASSAY', 'FE', 'CR', 'MN', 'COAL', 'CV', 'ASH']):
                purpose = 'grade'
            elif any(x in col_upper for x in ['SG', 'DENS', 'RD']):
                purpose = 'density'
            elif any(x in col_upper for x in ['AZI', 'BEARING', 'DIR']):
                purpose = 'azimuth'
            elif any(x in col_upper for x in ['DIP', 'INCL', 'PLUNGE']):
                purpose = 'dip'
            
            analysis[col] = {
                'dtype': dtype,
                'purpose': purpose,
                'null_count': int(df[col].isnull().sum()),
                'unique_count': int(df[col].nunique()),
                'sample_values': df[col].dropna().head(3).tolist()
            }
        
        return analysis
    
    def _detect_commodity(self, df: pd.DataFrame, columns: List[str]) -> Optional[str]:
        """Detect commodity type from data"""
        col_str = ' '.join(columns).upper()
        
        # Check for specific commodity indicators
        if any(x in col_str for x in ['COAL', 'SEAM', 'CV', 'ASH', 'VOLATILE']):
            return 'Coal'
        elif any(x in col_str for x in ['FE', 'IRON', 'HEMATITE', 'MAGNETITE']):
            return 'Iron Ore'
        elif any(x in col_str for x in ['CR', 'CHROME', 'CHROMITE']):
            return 'Chrome'
        elif any(x in col_str for x in ['MN', 'MANGANESE']):
            return 'Manganese'
        elif any(x in col_str for x in ['BAUXITE', 'AL2O3', 'ALUMINA']):
            return 'Bauxite'
        elif any(x in col_str for x in ['PHOS', 'P2O5']):
            return 'Phosphate'
        
        # Check data values for lithology
        for col in columns:
            if df[col].dtype == 'object':
                values = df[col].dropna().str.upper().unique()
                for val in values:
                    if 'COAL' in str(val):
                        return 'Coal'
                    elif 'IRON' in str(val) or 'FE' in str(val):
                        return 'Iron Ore'
                    elif 'CHROME' in str(val) or 'CR' in str(val):
                        return 'Chrome'
        
        return None
    
    def _extract_density(self, df: pd.DataFrame, columns: List[str]) -> Optional[float]:
        """Extract density/SG from data"""
        for col in columns:
            col_upper = col.upper()
            if any(x in col_upper for x in ['SG', 'DENS', 'RD', 'SPECIFIC']):
                values = df[col].dropna()
                if len(values) > 0 and pd.api.types.is_numeric_dtype(values):
                    return float(values.mean())
        return None
    
    def _suggest_density(self, commodity: Optional[str]) -> float:
        """Suggest default density based on commodity"""
        defaults = {
            'Coal': 1.35,
            'Iron Ore': 3.5,
            'Chrome': 4.0,
            'Manganese': 4.5,
            'Bauxite': 2.5,
            'Phosphate': 2.8,
            'Limestone': 2.7,
            'Potash': 2.1
        }
        return defaults.get(commodity, 2.5)
    
    def _calculate_drill_spacing(self, df: pd.DataFrame, columns: List[str]) -> Optional[float]:
        """Calculate average drill spacing"""
        x_col = next((c for c in columns if c.upper() in ['X', 'EASTING']), None)
        y_col = next((c for c in columns if c.upper() in ['Y', 'NORTHING']), None)
        hole_col = next((c for c in columns if 'HOLE' in c.upper() or 'ID' in c.upper()), None)
        
        if not all([x_col, y_col]):
            return None
        
        # Get unique hole locations
        if hole_col:
            hole_locs = df.groupby(hole_col)[[x_col, y_col]].first().values
        else:
            hole_locs = df[[x_col, y_col]].drop_duplicates().values
        
        if len(hole_locs) < 2:
            return None
        
        # Calculate pairwise distances
        from scipy.spatial.distance import pdist
        distances = pdist(hole_locs)
        
        # Return average of nearest neighbor distances
        from scipy.spatial import cKDTree
        tree = cKDTree(hole_locs)
        nn_distances, _ = tree.query(hole_locs, k=2)
        avg_spacing = np.mean(nn_distances[:, 1])
        
        return float(avg_spacing)
    
    def _classify_confidence(self, spacing: float) -> str:
        """Classify confidence based on drill spacing"""
        if spacing < 250:
            return 'Measured'
        elif spacing < 500:
            return 'Indicated'
        else:
            return 'Inferred'
    
    def _detect_cutoff(self, df: pd.DataFrame, columns: List[str]) -> Optional[Dict]:
        """Detect potential cutoff grade"""
        grade_cols = [c for c in columns if any(x in c.upper() for x in ['GRADE', 'FE', 'CR', 'MN', 'CV'])]
        
        if not grade_cols:
            return None
        
        cutoffs = {}
        for col in grade_cols:
            values = df[col].dropna()
            if len(values) > 0 and pd.api.types.is_numeric_dtype(values):
                # Suggest cutoff at 10th percentile
                cutoffs[col] = float(values.quantile(0.1))
        
        return cutoffs if cutoffs else None
    
    def _suggest_estimation_method(self, df: pd.DataFrame, columns: List[str]) -> str:
        """Suggest estimation method based on data characteristics"""
        # Count data points
        n_points = len(df)
        
        if n_points < 50:
            return 'Polygonal'
        elif n_points < 200:
            return 'Inverse Distance Weighting (IDW)'
        else:
            return 'Ordinary Kriging'
    
    def _validate_data(self, df: pd.DataFrame, columns: List[str]) -> None:
        """Run validation checks and generate warnings"""
        
        # Check for negative values in thickness
        for col in columns:
            if 'THICK' in col.upper():
                neg_count = (df[col] < 0).sum()
                if neg_count > 0:
                    self.warnings.append({
                        'type': 'error',
                        'message': f'{neg_count} negative thickness values found in {col}',
                        'fix': f"df['{col}'] = df['{col}'].abs()",
                        'severity': 'high'
                    })
        
        # Check for From > To
        from_col = next((c for c in columns if c.upper() in ['FROM', 'START']), None)
        to_col = next((c for c in columns if c.upper() in ['TO', 'END']), None)
        
        if from_col and to_col:
            invalid = (df[from_col] > df[to_col]).sum()
            if invalid > 0:
                self.warnings.append({
                    'type': 'error',
                    'message': f'{invalid} intervals where FROM > TO',
                    'fix': 'Swap FROM and TO values',
                    'severity': 'high'
                })
        
        # Check for duplicate hole IDs
        hole_col = next((c for c in columns if 'HOLE' in c.upper() or 'ID' in c.upper()), None)
        if hole_col:
            # This is expected for interval data, so only warn if it seems wrong
            pass
        
        # Check for outliers
        for col in columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                outliers = ((df[col] < q1 - 3*iqr) | (df[col] > q3 + 3*iqr)).sum()
                if outliers > 0:
                    self.warnings.append({
                        'type': 'warning',
                        'message': f'{outliers} potential outliers in {col}',
                        'fix': 'Review extreme values',
                        'severity': 'medium'
                    })
        
        # Check for missing coordinates
        coord_cols = [c for c in columns if c.upper() in ['X', 'Y', 'Z', 'EASTING', 'NORTHING', 'ELEVATION']]
        for col in coord_cols:
            missing = df[col].isnull().sum()
            if missing > 0:
                self.warnings.append({
                    'type': 'error',
                    'message': f'{missing} missing values in coordinate column {col}',
                    'fix': 'Fill or remove rows with missing coordinates',
                    'severity': 'high'
                })

# =============================================================================
# SMART WARNINGS UI
# =============================================================================

def render_smart_warnings(warnings: List[Dict]) -> None:
    """Render smart warnings with one-click fixes"""
    
    if not warnings:
        st.success("✅ No issues detected in your data")
        return
    
    # Group by severity
    high = [w for w in warnings if w.get('severity') == 'high']
    medium = [w for w in warnings if w.get('severity') == 'medium']
    low = [w for w in warnings if w.get('severity') == 'low']
    
    if high:
        st.markdown("""
        <div style="background: rgba(255,87,34,0.1); border: 1px solid rgba(255,87,34,0.5);
                    border-radius: 8px; padding: 12px; margin-bottom: 12px;">
            <span style="color: #ff5722; font-weight: bold;">🚨 Critical Issues</span>
        </div>
        """, unsafe_allow_html=True)
        
        for i, w in enumerate(high):
            render_warning_card(w, f"high_{i}")
    
    if medium:
        st.markdown("""
        <div style="background: rgba(255,193,7,0.1); border: 1px solid rgba(255,193,7,0.5);
                    border-radius: 8px; padding: 12px; margin-bottom: 12px;">
            <span style="color: #ffc107; font-weight: bold;">⚠️ Warnings</span>
        </div>
        """, unsafe_allow_html=True)
        
        for i, w in enumerate(medium):
            render_warning_card(w, f"medium_{i}")

def render_warning_card(warning: Dict, key: str) -> None:
    """Render individual warning card with fix button"""
    
    severity_colors = {
        'high': '#ff5722',
        'medium': '#ffc107',
        'low': '#00bcd4'
    }
    
    color = severity_colors.get(warning.get('severity', 'medium'), '#ffc107')
    
    col1, col2 = st.columns([4, 1])
    
    with col1:
        st.markdown(f"""
        <div style="background: rgba(30,30,30,0.8); border-left: 3px solid {color};
                    padding: 10px 15px; margin: 5px 0; border-radius: 0 8px 8px 0;">
            <div style="color: white;">{warning['message']}</div>
            <div style="color: rgba(255,255,255,0.5); font-size: 12px; margin-top: 4px;">
                💡 {warning.get('fix', 'Manual review required')}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        if warning.get('fix') and 'df[' in warning.get('fix', ''):
            if st.button("🔧 Fix", key=f"fix_{key}"):
                st.session_state[f'apply_fix_{key}'] = warning['fix']
                st.rerun()

def render_ai_suggestions(suggestions: List[Dict]) -> None:
    """Render AI suggestions for missing parameters"""
    
    if not suggestions:
        return
    
    st.markdown("""
    <div style="background: rgba(0,188,212,0.1); border: 1px solid rgba(0,188,212,0.3);
                border-radius: 8px; padding: 12px; margin-bottom: 12px;">
        <span style="color: #00bcd4; font-weight: bold;">💡 AI Suggestions</span>
    </div>
    """, unsafe_allow_html=True)
    
    for suggestion in suggestions:
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            st.markdown(f"**{suggestion['param']}**: {suggestion['message']}")
        
        with col2:
            default = suggestion.get('default')
            if default:
                st.markdown(f"Suggested: **{default}**")
        
        with col3:
            if st.button("✅ Accept", key=f"accept_{suggestion['param']}"):
                st.session_state[f"param_{suggestion['param']}"] = suggestion.get('default')

def render_extracted_params(params: Dict) -> None:
    """Render extracted parameters in a nice format"""
    
    if not params:
        return
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(0,200,83,0.1) 0%, rgba(0,150,60,0.1) 100%);
                border: 1px solid rgba(0,200,83,0.3); border-radius: 12px; padding: 16px;">
        <h4 style="color: #00c853; margin: 0 0 12px 0;">🤖 AI Extracted Parameters</h4>
    </div>
    """, unsafe_allow_html=True)
    
    cols = st.columns(3)
    
    param_icons = {
        'commodity': '🪨',
        'density': '⚖️',
        'drill_spacing': '📏',
        'confidence_category': '📊',
        'cutoff_grade': '✂️',
        'suggested_method': '🔬'
    }
    
    for i, (key, value) in enumerate(params.items()):
        with cols[i % 3]:
            icon = param_icons.get(key, '📌')
            display_key = key.replace('_', ' ').title()
            
            if isinstance(value, float):
                display_value = f"{value:.2f}"
            elif isinstance(value, dict):
                display_value = ', '.join([f"{k}: {v:.2f}" for k, v in value.items()])
            else:
                display_value = str(value)
            
            st.markdown(f"""
            <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                        border-radius: 8px; padding: 10px; margin: 5px 0; text-align: center;">
                <div style="font-size: 20px;">{icon}</div>
                <div style="color: rgba(255,255,255,0.6); font-size: 11px;">{display_key}</div>
                <div style="color: #c8ff00; font-weight: bold;">{display_value}</div>
            </div>
            """, unsafe_allow_html=True)

# =============================================================================
# AI CHAT ASSISTANT
# =============================================================================

class AIAssistant:
    """AI-powered chat assistant for geological queries"""
    
    def __init__(self):
        self.conversation_history = []
        self.context = {}
        
    def set_context(self, df: pd.DataFrame = None, params: Dict = None):
        """Set context for the assistant"""
        if df is not None:
            self.context['data_summary'] = {
                'columns': df.columns.tolist(),
                'shape': df.shape,
                'dtypes': df.dtypes.astype(str).to_dict()
            }
        if params:
            self.context['params'] = params
    
    def process_query(self, query: str) -> str:
        """Process user query and return response"""
        
        # Add to history
        self.conversation_history.append({'role': 'user', 'content': query})
        
        # Try AI response first
        ai_response = self._get_ai_response(query)
        if ai_response:
            self.conversation_history.append({'role': 'assistant', 'content': ai_response})
            return ai_response
        
        # Fallback to rule-based response
        response = self._rule_based_response(query)
        self.conversation_history.append({'role': 'assistant', 'content': response})
        return response
    
    def _get_ai_response(self, query: str) -> Optional[str]:
        """Get AI-powered response"""
        system_prompt = """You are StratAI, an expert geological assistant specializing in mineral resource estimation.
        You help geologists with:
        - Data validation and quality control
        - Geostatistical analysis
        - Resource classification (JORC, SAMREC, NI 43-101)
        - 3D geological modeling
        - Variogram analysis and kriging
        
        Be concise, professional, and provide actionable advice.
        If you're unsure, say so and suggest consulting a Competent Person."""
        
        context_str = json.dumps(self.context, indent=2) if self.context else "No data loaded"
        full_prompt = f"Context:\n{context_str}\n\nUser Query: {query}"
        
        return ai_query(full_prompt, system_prompt)
    
    def _rule_based_response(self, query: str) -> str:
        """Rule-based fallback responses"""
        query_lower = query.lower()
        
        if 'density' in query_lower or 'sg' in query_lower:
            return "Bulk density (SG) is critical for tonnage calculations. Typical values:\n- Coal: 1.3-1.5 t/m³\n- Iron Ore: 3.0-4.0 t/m³\n- Chrome: 3.5-4.5 t/m³"
        
        elif 'spacing' in query_lower or 'classification' in query_lower:
            return "Resource classification based on drill spacing:\n- Measured: <250m\n- Indicated: 250-500m\n- Inferred: >500m\n\nThese are guidelines; actual classification depends on geological complexity."
        
        elif 'variogram' in query_lower:
            return "Variogram modeling steps:\n1. Calculate experimental variogram\n2. Fit theoretical model (Spherical, Exponential, Gaussian)\n3. Validate with cross-validation\n4. Use parameters in kriging estimation"
        
        elif 'cutoff' in query_lower:
            return "Cutoff grade selection depends on:\n- Mining costs\n- Processing costs\n- Metal prices\n- Recovery rates\n\nTypically set where marginal revenue equals marginal cost."
        
        else:
            return "I can help with resource estimation, data validation, variogram analysis, and more. What specific aspect would you like to explore?"

def render_ai_chat(assistant: AIAssistant) -> None:
    """Render AI chat interface"""
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.95) 0%, rgba(20,20,20,0.98) 100%);
                backdrop-filter: blur(15px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 16px; padding: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 12px 0;">💬 StratAI Assistant</h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Chat history
    chat_container = st.container()
    with chat_container:
        for msg in assistant.conversation_history[-10:]:  # Show last 10 messages
            if msg['role'] == 'user':
                st.markdown(f"""
                <div style="background: rgba(200,255,0,0.1); border-radius: 12px; padding: 10px; margin: 5px 0; margin-left: 20%;">
                    <span style="color: #c8ff00;">👤 You:</span>
                    <span style="color: white;"> {msg['content']}</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background: rgba(30,30,30,0.8); border-radius: 12px; padding: 10px; margin: 5px 0; margin-right: 20%;">
                    <span style="color: #00bcd4;">🤖 StratAI:</span>
                    <span style="color: white;"> {msg['content']}</span>
                </div>
                """, unsafe_allow_html=True)
    
    # Input
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("Ask StratAI...", key="ai_chat_input", label_visibility="collapsed")
    with col2:
        send_clicked = st.button("Send", key="ai_send")
    
    if send_clicked and user_input:
        response = assistant.process_query(user_input)
        st.rerun()
