"""
StratAI AI Copilot Module
=========================
This module provides AI-powered features for the StratAI application including:
- Google Gemini integration for natural language processing
- Geologist Agent for data queries
- Auto-Stratigraphy for implicit 3D modeling
- Competent Person Auditor for quality control

Author: StratAI Development Team
Version: 2.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import griddata, Rbf
from scipy.spatial import distance, Delaunay, ConvexHull
import plotly.graph_objects as go
import re
from typing import Tuple, Dict, List, Optional, Any
from datetime import datetime
import os

# =============================================================================
# GEMINI AI INTEGRATION
# =============================================================================

def initialize_gemini():
    """
    Initialize Google Gemini AI client using OpenAI-compatible API.
    Returns the client if successful, None otherwise.
    """
    try:
        from openai import OpenAI
        client = OpenAI()  # Uses pre-configured API key and base URL
        return client
    except Exception as e:
        st.warning(f"AI features limited: {str(e)}")
        return None


def query_gemini(client, prompt: str, context: str = "") -> str:
    """
    Query Gemini AI with a prompt and optional context.
    Falls back to regex-based parsing if API is unavailable.
    """
    if client is None:
        return None
    
    try:
        system_prompt = """You are StratAI Assistant, an expert geological AI copilot specializing in mineral resource estimation for Coal, Iron Ore, and Chrome deposits.

Your capabilities:
1. Parse natural language queries about drillhole data
2. Suggest geological interpretations
3. Explain resource estimation concepts
4. Help with data quality checks

When parsing filter commands, respond with JSON in this exact format:
{"action": "filter", "column": "COLUMN_NAME", "operator": "OPERATOR", "value": VALUE}

Operators can be: >, <, >=, <=, ==, !=, contains

For reset commands, respond with:
{"action": "reset"}

For highlight commands, respond with:
{"action": "highlight", "seam": "SEAM_NAME"}

For questions, provide helpful geological explanations.

Context about current data:
""" + context

        response = client.chat.completions.create(
            model="gemini-2.5-flash",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return None


# =============================================================================
# WORKFLOW STAGES
# =============================================================================

class WorkflowStage:
    """Represents a stage in the resource estimation workflow."""
    DATA_MANAGEMENT = 1
    GEOLOGICAL_MODELLING = 2
    RESOURCE_ESTIMATION = 3
    REPORT_GENERATION = 4
    
    STAGE_NAMES = {
        1: "Data Management",
        2: "Geological Modelling",
        3: "Resource Estimation",
        4: "Report Generation"
    }
    
    STAGE_ICONS = {
        1: "📁",
        2: "🌐",
        3: "📊",
        4: "📄"
    }
    
    STAGE_DESCRIPTIONS = {
        1: "Import, validate, and manage drillhole data",
        2: "Create 3D geological models and interpret stratigraphy",
        3: "Calculate volumes, tonnages, and classify resources",
        4: "Generate JORC/SAMREC compliant reports"
    }


def render_workflow_progress(current_stage: int):
    """
    Render a visual workflow progress indicator showing all stages using native Streamlit.
    """
    # Use Streamlit columns for the workflow
    cols = st.columns(4)
    
    for stage_num, col in zip(range(1, 5), cols):
        with col:
            # Determine status
            if stage_num < current_stage:
                status_emoji = "✅"
                status_text = "Completed"
            elif stage_num == current_stage:
                status_emoji = "🔄"
                status_text = "In Progress"
            else:
                status_emoji = "⏳"
                status_text = "Pending"
            
            # Use container with metric-like display
            st.markdown(f"**{WorkflowStage.STAGE_ICONS[stage_num]} Stage {stage_num}**")
            st.caption(WorkflowStage.STAGE_NAMES[stage_num])
            st.markdown(f"{status_emoji} *{status_text}*")


def determine_current_stage(df: Optional[pd.DataFrame], has_model: bool = False, 
                           has_estimation: bool = False) -> int:
    """
    Determine the current workflow stage based on application state.
    """
    if df is None:
        return WorkflowStage.DATA_MANAGEMENT
    elif not has_model:
        return WorkflowStage.GEOLOGICAL_MODELLING
    elif not has_estimation:
        return WorkflowStage.RESOURCE_ESTIMATION
    else:
        return WorkflowStage.REPORT_GENERATION


# =============================================================================
# GEOLOGIST AGENT - Natural Language Processing
# =============================================================================

class GeologistAgent:
    """
    AI-powered agent for natural language interaction with geological data.
    """
    
    def __init__(self, gemini_client=None):
        self.client = gemini_client
        self.command_history = []
        
    def parse_command(self, command: str, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Parse a natural language command and return an action dictionary.
        Uses Gemini AI if available, falls back to regex patterns.
        """
        command_lower = command.lower().strip()
        
        # Try Gemini first if available
        if self.client:
            context = f"Available columns: {list(df.columns)}\nLithologies: {df['Lithology'].unique().tolist() if 'Lithology' in df.columns else 'N/A'}"
            response = query_gemini(self.client, command, context)
            if response:
                try:
                    import json
                    # Try to extract JSON from response
                    json_match = re.search(r'\{[^}]+\}', response)
                    if json_match:
                        action = json.loads(json_match.group())
                        action['ai_response'] = response
                        return action
                except:
                    pass
        
        # Fallback to regex-based parsing
        return self._regex_parse(command_lower, df)
    
    def _regex_parse(self, command: str, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Parse command using regex patterns when AI is unavailable.
        """
        # Reset filters
        if any(word in command for word in ['reset', 'clear', 'show all', 'remove filter']):
            return {"action": "reset", "message": "All filters have been reset."}
        
        # Filter by column > value
        filter_pattern = r'(?:filter|show|find|get)\s+(?:by\s+)?(?:holes?\s+)?(?:with\s+)?(\w+)\s*(>|<|>=|<=|==|=|!=)\s*(\d+\.?\d*)'
        match = re.search(filter_pattern, command)
        if match:
            column = match.group(1).upper()
            operator = match.group(2)
            if operator == '=':
                operator = '=='
            value = float(match.group(3))
            
            # Map common column names
            column_map = {
                'THICKNESS': 'Thickness',
                'DEPTH': 'From',
                'FROM': 'From',
                'TO': 'To',
                'X': 'X',
                'Y': 'Y',
                'Z': 'Z',
                'ELEVATION': 'Z'
            }
            column = column_map.get(column, column)
            
            return {
                "action": "filter",
                "column": column,
                "operator": operator,
                "value": value,
                "message": f"Filtering {column} {operator} {value}"
            }
        
        # Highlight seam
        highlight_pattern = r'(?:highlight|select|focus|show)\s+(?:on\s+)?(?:seam\s+)?([A-Z_0-9]+)'
        match = re.search(highlight_pattern, command.upper())
        if match:
            seam = match.group(1)
            return {
                "action": "highlight",
                "seam": seam,
                "message": f"Highlighting {seam}"
            }
        
        # Statistics query
        if any(word in command for word in ['average', 'mean', 'max', 'min', 'statistics', 'stats']):
            return {
                "action": "statistics",
                "message": "Calculating statistics..."
            }
        
        # Help
        if 'help' in command:
            return {
                "action": "help",
                "message": """**Available Commands:**
- "Filter by [Column] > [Value]" - Filter data
- "Show holes with Thickness > 5m" - Filter by thickness
- "Reset all filters" - Clear all filters
- "Highlight [Seam Name]" - Focus on a seam
- "Show statistics" - Display data statistics
- "Help" - Show this help message"""
            }
        
        # Default - treat as question
        return {
            "action": "question",
            "query": command,
            "message": "I'll try to help with that question."
        }
    
    def execute_action(self, action: Dict[str, Any], df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
        """
        Execute the parsed action and return filtered dataframe and message.
        """
        action_type = action.get("action", "unknown")
        
        if action_type == "reset":
            return df, "✅ All filters have been reset. Showing all data."
        
        elif action_type == "filter":
            column = action.get("column")
            operator = action.get("operator")
            value = action.get("value")
            
            if column not in df.columns:
                # Try to calculate thickness if needed
                if column == "Thickness" and 'From' in df.columns and 'To' in df.columns:
                    df = df.copy()
                    df['Thickness'] = df['To'] - df['From']
                else:
                    return df, f"❌ Column '{column}' not found in data."
            
            try:
                if operator == '>':
                    filtered_df = df[df[column] > value]
                elif operator == '<':
                    filtered_df = df[df[column] < value]
                elif operator == '>=':
                    filtered_df = df[df[column] >= value]
                elif operator == '<=':
                    filtered_df = df[df[column] <= value]
                elif operator == '==':
                    filtered_df = df[df[column] == value]
                elif operator == '!=':
                    filtered_df = df[df[column] != value]
                else:
                    return df, f"❌ Unknown operator: {operator}"
                
                return filtered_df, f"✅ Found {len(filtered_df)} records where {column} {operator} {value}"
            except Exception as e:
                return df, f"❌ Error applying filter: {str(e)}"
        
        elif action_type == "highlight":
            seam = action.get("seam")
            if 'Lithology' in df.columns:
                # Find matching seam (case-insensitive partial match)
                matches = df[df['Lithology'].str.upper().str.contains(seam.upper())]
                if len(matches) > 0:
                    return matches, f"✅ Highlighting {len(matches)} records for seam matching '{seam}'"
                else:
                    return df, f"❌ No seam found matching '{seam}'"
            return df, "❌ No Lithology column found in data."
        
        elif action_type == "statistics":
            stats = df.describe().round(2)
            return df, f"📊 **Data Statistics:**\n```\n{stats.to_string()}\n```"
        
        elif action_type == "help":
            return df, action.get("message", "")
        
        else:
            return df, action.get("message", "I'm not sure how to help with that. Try 'help' for available commands.")


# =============================================================================
# AUTO-STRATIGRAPHY - Implicit 3D Modeling
# =============================================================================

def create_implicit_surface(x: np.ndarray, y: np.ndarray, z: np.ndarray, 
                           grid_resolution: int = 40, 
                           method: str = 'rbf') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create an implicit surface using Radial Basis Function interpolation.
    This provides smoother surfaces than linear interpolation for geological modeling.
    
    Parameters:
    -----------
    x, y, z : array-like
        Coordinates of known points
    grid_resolution : int
        Number of grid points in each direction
    method : str
        Interpolation method ('rbf' for Radial Basis Function, 'cubic' for cubic)
    
    Returns:
    --------
    xi, yi, zi : numpy arrays
        Grid coordinates and interpolated surface
    """
    # Create grid
    xi = np.linspace(x.min() - 50, x.max() + 50, grid_resolution)
    yi = np.linspace(y.min() - 50, y.max() + 50, grid_resolution)
    xi, yi = np.meshgrid(xi, yi)
    
    if method == 'rbf' and len(x) >= 4:
        try:
            # Use RBF for smoother interpolation
            rbf = Rbf(x, y, z, function='multiquadric', smooth=0.5)
            zi = rbf(xi, yi)
        except:
            # Fallback to griddata
            zi = griddata((x, y), z, (xi, yi), method='cubic')
            zi_linear = griddata((x, y), z, (xi, yi), method='linear')
            zi = np.where(np.isnan(zi), zi_linear, zi)
    else:
        zi = griddata((x, y), z, (xi, yi), method='cubic')
        zi_linear = griddata((x, y), z, (xi, yi), method='linear')
        zi = np.where(np.isnan(zi), zi_linear, zi)
    
    return xi, yi, zi


def create_enhanced_3d_model(df: pd.DataFrame, seam_df: pd.DataFrame, 
                             seam_name: str, show_implicit: bool = True) -> go.Figure:
    """
    Create an enhanced 3D visualization with implicit surface modeling.
    
    Features:
    - Drillhole traces with collar markers
    - Implicit roof and floor surfaces
    - Seam thickness visualization
    - Interactive hover information
    """
    fig = go.Figure()
    
    # Get unique drillholes
    unique_holes = df.groupby('HoleID').first().reset_index()
    
    # 1. Add drillhole collars
    fig.add_trace(go.Scatter3d(
        x=unique_holes['X'],
        y=unique_holes['Y'],
        z=unique_holes['Z'],
        mode='markers+text',
        marker=dict(
            size=8,
            color='#e74c3c',
            symbol='diamond',
            line=dict(color='white', width=1)
        ),
        text=unique_holes['HoleID'],
        textposition='top center',
        textfont=dict(size=8, color='white'),
        name='Drillhole Collars',
        hovertemplate='<b>%{text}</b><br>X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<extra></extra>'
    ))
    
    # 2. Add drillhole traces
    for _, hole in unique_holes.iterrows():
        hole_data = df[df['HoleID'] == hole['HoleID']]
        max_depth = hole_data['To'].max()
        
        fig.add_trace(go.Scatter3d(
            x=[hole['X'], hole['X']],
            y=[hole['Y'], hole['Y']],
            z=[hole['Z'], hole['Z'] - max_depth],
            mode='lines',
            line=dict(color='#95a5a6', width=3),
            name=f"Trace {hole['HoleID']}",
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # 3. Add seam intersections
    seam_df = seam_df.copy()
    seam_df['Roof_Elevation'] = seam_df['Z'] - seam_df['From']
    seam_df['Floor_Elevation'] = seam_df['Z'] - seam_df['To']
    seam_df['Thickness'] = seam_df['To'] - seam_df['From']
    
    # Seam intersection points
    fig.add_trace(go.Scatter3d(
        x=seam_df['X'],
        y=seam_df['Y'],
        z=(seam_df['Roof_Elevation'] + seam_df['Floor_Elevation']) / 2,
        mode='markers',
        marker=dict(
            size=6,
            color=seam_df['Thickness'],
            colorscale='Viridis',
            colorbar=dict(
                title='Thickness (m)',
                x=1.02,
                len=0.5
            ),
            line=dict(color='white', width=1)
        ),
        name=f'{seam_name} Intersections',
        hovertemplate='<b>%{text}</b><br>Thickness: %{marker.color:.2f}m<extra></extra>',
        text=seam_df['HoleID']
    ))
    
    # 4. Add implicit surfaces if enabled
    if show_implicit and len(seam_df) >= 4:
        x = seam_df['X'].values
        y = seam_df['Y'].values
        
        # Roof surface
        roof_z = seam_df['Roof_Elevation'].values
        xi_roof, yi_roof, zi_roof = create_implicit_surface(x, y, roof_z)
        
        fig.add_trace(go.Surface(
            x=xi_roof,
            y=yi_roof,
            z=zi_roof,
            colorscale=[[0, 'rgba(52, 73, 94, 0.7)'], [1, 'rgba(127, 140, 141, 0.7)']],
            showscale=False,
            name=f'{seam_name} Roof',
            hovertemplate='Roof Elevation: %{z:.1f}m<extra></extra>',
            opacity=0.7
        ))
        
        # Floor surface
        floor_z = seam_df['Floor_Elevation'].values
        xi_floor, yi_floor, zi_floor = create_implicit_surface(x, y, floor_z)
        
        fig.add_trace(go.Surface(
            x=xi_floor,
            y=yi_floor,
            z=zi_floor,
            colorscale=[[0, 'rgba(139, 90, 43, 0.7)'], [1, 'rgba(160, 120, 80, 0.7)']],
            showscale=False,
            name=f'{seam_name} Floor',
            hovertemplate='Floor Elevation: %{z:.1f}m<extra></extra>',
            opacity=0.7
        ))
    
    # Layout
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)', backgroundcolor='#1e3a5f', gridcolor='#2d5a87'),
            yaxis=dict(title='Northing (m)', backgroundcolor='#1e3a5f', gridcolor='#2d5a87'),
            zaxis=dict(title='Elevation (m)', backgroundcolor='#1e3a5f', gridcolor='#2d5a87'),
            bgcolor='#0e1117',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            )
        ),
        paper_bgcolor='#0e1117',
        font=dict(color='white'),
        legend=dict(
            bgcolor='rgba(30, 58, 95, 0.8)',
            bordercolor='#2d5a87',
            borderwidth=1
        ),
        height=600,
        margin=dict(l=0, r=0, t=30, b=0),
        title=dict(
            text=f'3D Implicit Model: {seam_name}',
            font=dict(size=16)
        )
    )
    
    return fig


# =============================================================================
# COMPETENT PERSON AUDITOR
# =============================================================================

class CPAuditor:
    """
    Automated quality control and resource classification auditor.
    Implements JORC/SAMREC compliant checks.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.audit_results = {}
        
    def run_full_audit(self) -> Dict[str, Any]:
        """
        Run a complete audit of the drillhole data.
        """
        self.audit_results = {
            'timestamp': datetime.now().isoformat(),
            'drill_spacing': self._audit_drill_spacing(),
            'data_quality': self._audit_data_quality(),
            'coverage': self._audit_coverage(),
            'classification': None,
            'confidence_score': 0,
            'issues': [],
            'recommendations': []
        }
        
        # Calculate overall classification
        spacing = self.audit_results['drill_spacing']['average_spacing']
        self.audit_results['classification'] = self._classify_by_spacing(spacing)
        
        # Calculate confidence score (0-100)
        self.audit_results['confidence_score'] = self._calculate_confidence_score()
        
        return self.audit_results
    
    def _audit_drill_spacing(self) -> Dict[str, Any]:
        """
        Analyze drillhole spacing for resource classification.
        """
        # Get unique collar positions
        collars = self.df.groupby('HoleID')[['X', 'Y']].first()
        
        if len(collars) < 2:
            return {
                'average_spacing': float('inf'),
                'min_spacing': float('inf'),
                'max_spacing': float('inf'),
                'spacing_std': 0,
                'num_holes': len(collars)
            }
        
        # Calculate pairwise distances
        coords = collars.values
        distances = distance.pdist(coords)
        dist_matrix = distance.squareform(distances)
        np.fill_diagonal(dist_matrix, np.inf)
        
        # Nearest neighbor distances
        nearest_distances = np.min(dist_matrix, axis=1)
        
        return {
            'average_spacing': float(np.mean(nearest_distances)),
            'min_spacing': float(np.min(nearest_distances)),
            'max_spacing': float(np.max(nearest_distances)),
            'spacing_std': float(np.std(nearest_distances)),
            'num_holes': len(collars)
        }
    
    def _audit_data_quality(self) -> Dict[str, Any]:
        """
        Check for data quality issues.
        """
        issues = []
        
        # Check for negative thickness (From > To)
        if 'From' in self.df.columns and 'To' in self.df.columns:
            negative_thickness = self.df[self.df['From'] > self.df['To']]
            if len(negative_thickness) > 0:
                issues.append({
                    'type': 'NEGATIVE_THICKNESS',
                    'severity': 'ERROR',
                    'count': len(negative_thickness),
                    'holes': negative_thickness['HoleID'].unique().tolist()[:5],
                    'message': f'{len(negative_thickness)} intervals have From > To (negative thickness)'
                })
        
        # Check for missing values
        for col in ['HoleID', 'X', 'Y', 'Z', 'From', 'To']:
            if col in self.df.columns:
                null_count = self.df[col].isnull().sum()
                if null_count > 0:
                    issues.append({
                        'type': 'MISSING_VALUES',
                        'severity': 'WARNING',
                        'column': col,
                        'count': null_count,
                        'message': f'{null_count} missing values in {col}'
                    })
        
        # Check for duplicate intervals
        if all(col in self.df.columns for col in ['HoleID', 'From', 'To']):
            duplicates = self.df.duplicated(subset=['HoleID', 'From', 'To'], keep=False)
            dup_count = duplicates.sum()
            if dup_count > 0:
                issues.append({
                    'type': 'DUPLICATE_INTERVALS',
                    'severity': 'WARNING',
                    'count': dup_count,
                    'message': f'{dup_count} duplicate intervals detected'
                })
        
        # Check for overlapping intervals within same hole
        overlap_count = 0
        for hole_id in self.df['HoleID'].unique():
            hole_data = self.df[self.df['HoleID'] == hole_id].sort_values('From')
            for i in range(len(hole_data) - 1):
                if hole_data.iloc[i]['To'] > hole_data.iloc[i+1]['From']:
                    overlap_count += 1
        
        if overlap_count > 0:
            issues.append({
                'type': 'OVERLAPPING_INTERVALS',
                'severity': 'ERROR',
                'count': overlap_count,
                'message': f'{overlap_count} overlapping intervals detected'
            })
        
        return {
            'issues': issues,
            'error_count': sum(1 for i in issues if i['severity'] == 'ERROR'),
            'warning_count': sum(1 for i in issues if i['severity'] == 'WARNING'),
            'is_valid': all(i['severity'] != 'ERROR' for i in issues)
        }
    
    def _audit_coverage(self) -> Dict[str, Any]:
        """
        Analyze spatial coverage of drilling.
        """
        if 'X' not in self.df.columns or 'Y' not in self.df.columns:
            return {'area_km2': 0, 'density': 0}
        
        collars = self.df.groupby('HoleID')[['X', 'Y']].first()
        
        try:
            hull = ConvexHull(collars.values)
            area = hull.volume  # In 2D, volume gives area
        except:
            area = (collars['X'].max() - collars['X'].min()) * \
                   (collars['Y'].max() - collars['Y'].min())
        
        return {
            'area_km2': area / 1e6,
            'density': len(collars) / (area / 1e6) if area > 0 else 0,
            'x_range': [float(collars['X'].min()), float(collars['X'].max())],
            'y_range': [float(collars['Y'].min()), float(collars['Y'].max())]
        }
    
    def _classify_by_spacing(self, avg_spacing: float) -> Dict[str, Any]:
        """
        Classify resource based on drillhole spacing.
        """
        if avg_spacing < 250:
            return {
                'category': 'MEASURED',
                'color': '#28a745',
                'confidence': 'High',
                'description': 'Sufficient data for detailed mine planning'
            }
        elif avg_spacing <= 500:
            return {
                'category': 'INDICATED',
                'color': '#ffc107',
                'confidence': 'Reasonable',
                'description': 'Suitable for pre-feasibility studies'
            }
        else:
            return {
                'category': 'INFERRED',
                'color': '#dc3545',
                'confidence': 'Low',
                'description': 'Requires additional drilling'
            }
    
    def _calculate_confidence_score(self) -> int:
        """
        Calculate an overall confidence score (0-100).
        """
        score = 100
        
        # Deduct for spacing
        spacing = self.audit_results['drill_spacing']['average_spacing']
        if spacing > 500:
            score -= 30
        elif spacing > 250:
            score -= 15
        
        # Deduct for data quality issues
        quality = self.audit_results['data_quality']
        score -= quality['error_count'] * 10
        score -= quality['warning_count'] * 5
        
        # Deduct for low hole count
        num_holes = self.audit_results['drill_spacing']['num_holes']
        if num_holes < 10:
            score -= 20
        elif num_holes < 20:
            score -= 10
        
        return max(0, min(100, score))


def render_confidence_scorecard(audit_results: Dict[str, Any]):
    """
    Render a visual confidence scorecard in the Streamlit sidebar.
    """
    st.markdown("""
    <style>
    .scorecard {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .score-circle {
        width: 80px;
        height: 80px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 0 auto 15px;
        font-size: 24px;
        font-weight: bold;
        color: white;
    }
    .score-high { background: linear-gradient(135deg, #28a745, #20c997); }
    .score-medium { background: linear-gradient(135deg, #ffc107, #fd7e14); }
    .score-low { background: linear-gradient(135deg, #dc3545, #c82333); }
    .metric-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    .metric-label { color: #8bb8e8; font-size: 12px; }
    .metric-value { color: white; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)
    
    score = audit_results['confidence_score']
    classification = audit_results['classification']
    
    # Determine score class
    if score >= 70:
        score_class = 'score-high'
    elif score >= 40:
        score_class = 'score-medium'
    else:
        score_class = 'score-low'
    
    st.markdown(f"""
    <div class="scorecard">
        <h4 style="text-align: center; color: white; margin-bottom: 15px;">
            🎯 Confidence Scorecard
        </h4>
        <div class="score-circle {score_class}">
            {score}%
        </div>
        <div style="text-align: center; margin-bottom: 15px;">
            <span style="background: {classification['color']}; color: {'black' if classification['category'] == 'INDICATED' else 'white'}; 
                        padding: 5px 15px; border-radius: 20px; font-weight: bold;">
                {classification['category']}
            </span>
        </div>
        <div class="metric-row">
            <span class="metric-label">Avg Spacing</span>
            <span class="metric-value">{audit_results['drill_spacing']['average_spacing']:.0f}m</span>
        </div>
        <div class="metric-row">
            <span class="metric-label">Drillholes</span>
            <span class="metric-value">{audit_results['drill_spacing']['num_holes']}</span>
        </div>
        <div class="metric-row">
            <span class="metric-label">Data Errors</span>
            <span class="metric-value" style="color: {'#dc3545' if audit_results['data_quality']['error_count'] > 0 else '#28a745'}">
                {audit_results['data_quality']['error_count']}
            </span>
        </div>
        <div class="metric-row">
            <span class="metric-label">Warnings</span>
            <span class="metric-value" style="color: {'#ffc107' if audit_results['data_quality']['warning_count'] > 0 else '#28a745'}">
                {audit_results['data_quality']['warning_count']}
            </span>
        </div>
        <div class="metric-row" style="border-bottom: none;">
            <span class="metric-label">Coverage</span>
            <span class="metric-value">{audit_results['coverage']['area_km2']:.2f} km²</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Show issues if any
    if audit_results['data_quality']['issues']:
        with st.expander("⚠️ Data Quality Issues"):
            for issue in audit_results['data_quality']['issues']:
                icon = "🔴" if issue['severity'] == 'ERROR' else "🟡"
                st.markdown(f"{icon} **{issue['type']}**: {issue['message']}")


# =============================================================================
# CHAT INTERFACE
# =============================================================================

def render_chat_interface(agent: GeologistAgent, df: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
    """
    Render the StratAI Assistant chat interface.
    Returns the (potentially filtered) dataframe and whether it was modified.
    """
    st.markdown("""
    <style>
    .chat-container {
        background: linear-gradient(135deg, #1e3a5f 0%, #0e1117 100%);
        border-radius: 15px;
        padding: 15px;
        margin: 10px 0;
        max-height: 400px;
        overflow-y: auto;
    }
    .chat-message {
        padding: 10px 15px;
        border-radius: 10px;
        margin: 8px 0;
        max-width: 90%;
    }
    .user-message {
        background: #2d5a87;
        margin-left: auto;
        text-align: right;
    }
    .assistant-message {
        background: #1e3a5f;
        border-left: 3px solid #28a745;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'filtered_df' not in st.session_state:
        st.session_state.filtered_df = None
    
    st.markdown("### 🤖 StratAI Assistant")
    st.markdown("*Ask questions about your data or use commands like 'Filter by Thickness > 5'*")
    
    # Chat input
    user_input = st.text_input(
        "Type your command or question...",
        key="chat_input",
        placeholder="e.g., Show holes with Thickness > 5m"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        send_btn = st.button("Send", use_container_width=True)
    with col2:
        clear_btn = st.button("Clear Chat", use_container_width=True)
    
    if clear_btn:
        st.session_state.chat_history = []
        st.session_state.filtered_df = None
        st.rerun()
    
    modified = False
    result_df = df
    
    if send_btn and user_input:
        # Add user message to history
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_input
        })
        
        # Parse and execute command
        action = agent.parse_command(user_input, df)
        result_df, response = agent.execute_action(action, df)
        
        # Add assistant response to history
        st.session_state.chat_history.append({
            'role': 'assistant',
            'content': response
        })
        
        # Update filtered dataframe
        if action.get('action') in ['filter', 'highlight']:
            st.session_state.filtered_df = result_df
            modified = True
        elif action.get('action') == 'reset':
            st.session_state.filtered_df = None
            modified = True
    
    # Display chat history
    if st.session_state.chat_history:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history[-10:]:  # Show last 10 messages
            msg_class = 'user-message' if msg['role'] == 'user' else 'assistant-message'
            icon = '👤' if msg['role'] == 'user' else '🤖'
            chat_html += f'<div class="chat-message {msg_class}">{icon} {msg["content"]}</div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)
    
    # Quick action buttons
    st.markdown("**Quick Actions:**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("📊 Stats", use_container_width=True):
            action = {'action': 'statistics'}
            _, response = agent.execute_action(action, df)
            st.session_state.chat_history.append({'role': 'assistant', 'content': response})
            st.rerun()
    with col2:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.filtered_df = None
            st.session_state.chat_history.append({'role': 'assistant', 'content': '✅ All filters reset.'})
            st.rerun()
    with col3:
        if st.button("❓ Help", use_container_width=True):
            action = {'action': 'help', 'message': agent._regex_parse('help', df)['message']}
            st.session_state.chat_history.append({'role': 'assistant', 'content': action['message']})
            st.rerun()
    with col4:
        if st.button("🎯 Thick>3m", use_container_width=True):
            action = {'action': 'filter', 'column': 'Thickness', 'operator': '>', 'value': 3}
            df_temp = df.copy()
            if 'Thickness' not in df_temp.columns:
                df_temp['Thickness'] = df_temp['To'] - df_temp['From']
            result_df, response = agent.execute_action(action, df_temp)
            st.session_state.filtered_df = result_df
            st.session_state.chat_history.append({'role': 'assistant', 'content': response})
            st.rerun()
    
    # Return the appropriate dataframe
    if st.session_state.filtered_df is not None:
        return st.session_state.filtered_df, True
    return df, False
