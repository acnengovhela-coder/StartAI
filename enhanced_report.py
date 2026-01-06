"""
StratAI v4.0 - Enhanced Report Generator
Per-seam reporting, grade-tonnage curves, string uploads for boundaries
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import io

# =============================================================================
# GRADE-TONNAGE CURVES
# =============================================================================

def calculate_grade_tonnage_curve(
    df: pd.DataFrame,
    grade_col: str,
    tonnage_col: str = None,
    volume_col: str = None,
    density: float = 1.5,
    n_points: int = 50
) -> pd.DataFrame:
    """Calculate grade-tonnage curve data"""
    if grade_col not in df.columns:
        return pd.DataFrame()
    
    grades = df[grade_col].dropna()
    if len(grades) == 0:
        return pd.DataFrame()
    
    min_grade = grades.min()
    max_grade = grades.max()
    cutoffs = np.linspace(min_grade, max_grade * 0.95, n_points)
    
    results = []
    for cutoff in cutoffs:
        mask = df[grade_col] >= cutoff
        above_cutoff = df[mask]
        
        if len(above_cutoff) == 0:
            continue
        
        if tonnage_col and tonnage_col in df.columns:
            tonnage = above_cutoff[tonnage_col].sum()
        elif volume_col and volume_col in df.columns:
            tonnage = above_cutoff[volume_col].sum() * density
        else:
            tonnage = len(above_cutoff) * density * 1000
        
        avg_grade = above_cutoff[grade_col].mean()
        contained_metal = avg_grade * tonnage / 100
        
        results.append({
            'cutoff': cutoff,
            'tonnage': tonnage,
            'avg_grade': avg_grade,
            'contained_metal': contained_metal,
            'blocks': len(above_cutoff)
        })
    
    return pd.DataFrame(results)

def create_grade_tonnage_figure(gt_data: pd.DataFrame, commodity: str = "Resource") -> go.Figure:
    """Create interactive grade-tonnage curve figure"""
    if gt_data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(
            x=gt_data['cutoff'],
            y=gt_data['tonnage'] / 1e6,
            name='Tonnage (Mt)',
            line=dict(color='#c8ff00', width=3),
            fill='tozeroy',
            fillcolor='rgba(200, 255, 0, 0.1)'
        ),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(
            x=gt_data['cutoff'],
            y=gt_data['avg_grade'],
            name='Avg Grade (%)',
            line=dict(color='#00bcd4', width=3, dash='dash')
        ),
        secondary_y=True
    )
    
    fig.update_layout(
        title=dict(text=f'{commodity} Grade-Tonnage Curve', font=dict(color='#c8ff00', size=16)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,20,0.8)',
        font=dict(color='white'),
        legend=dict(x=0.7, y=0.95, bgcolor='rgba(30,30,30,0.8)', bordercolor='rgba(200,255,0,0.3)'),
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text='Cutoff Grade (%)', gridcolor='rgba(255,255,255,0.1)')
    fig.update_yaxes(title_text='Tonnage (Mt)', gridcolor='rgba(255,255,255,0.1)', secondary_y=False)
    fig.update_yaxes(title_text='Average Grade (%)', gridcolor='rgba(255,255,255,0.1)', secondary_y=True)
    
    return fig

# =============================================================================
# PER-SEAM REPORTING
# =============================================================================

class SeamReport:
    """Per-seam resource data"""
    
    def __init__(self, seam_name: str):
        self.seam_name = seam_name
        self.measured = {'tonnage': 0, 'volume': 0, 'avg_thickness': 0, 'avg_grade': 0, 'area': 0}
        self.indicated = {'tonnage': 0, 'volume': 0, 'avg_thickness': 0, 'avg_grade': 0, 'area': 0}
        self.inferred = {'tonnage': 0, 'volume': 0, 'avg_thickness': 0, 'avg_grade': 0, 'area': 0}
        self.total = {'tonnage': 0, 'volume': 0, 'avg_thickness': 0, 'avg_grade': 0, 'area': 0}
        
    def calculate_totals(self):
        for key in ['tonnage', 'volume', 'area']:
            self.total[key] = self.measured[key] + self.indicated[key] + self.inferred[key]
        
        total_tonnage = self.total['tonnage']
        if total_tonnage > 0:
            self.total['avg_thickness'] = (
                self.measured['avg_thickness'] * self.measured['tonnage'] +
                self.indicated['avg_thickness'] * self.indicated['tonnage'] +
                self.inferred['avg_thickness'] * self.inferred['tonnage']
            ) / total_tonnage

def calculate_per_seam_resources(
    df: pd.DataFrame,
    seam_col: str,
    classification_col: str = None,
    thickness_col: str = 'Thickness',
    density: float = 1.5,
    block_area: float = 2500
) -> Dict[str, SeamReport]:
    """Calculate resources per seam"""
    reports = {}
    
    if seam_col not in df.columns:
        return reports
    
    for seam in df[seam_col].unique():
        seam_data = df[df[seam_col] == seam]
        report = SeamReport(str(seam))
        
        if classification_col and classification_col in df.columns:
            for class_name, class_attr in [('Measured', 'measured'), ('Indicated', 'indicated'), ('Inferred', 'inferred')]:
                class_data = seam_data[seam_data[classification_col] == class_name]
                
                if len(class_data) > 0:
                    area = len(class_data) * block_area
                    avg_thickness = class_data[thickness_col].mean() if thickness_col in class_data.columns else 0
                    volume = area * avg_thickness
                    tonnage = volume * density
                    
                    getattr(report, class_attr)['tonnage'] = tonnage
                    getattr(report, class_attr)['volume'] = volume
                    getattr(report, class_attr)['area'] = area
                    getattr(report, class_attr)['avg_thickness'] = avg_thickness
        else:
            area = len(seam_data) * block_area
            avg_thickness = seam_data[thickness_col].mean() if thickness_col in seam_data.columns else 0
            volume = area * avg_thickness
            tonnage = volume * density
            
            report.indicated['tonnage'] = tonnage
            report.indicated['volume'] = volume
            report.indicated['area'] = area
            report.indicated['avg_thickness'] = avg_thickness
        
        report.calculate_totals()
        reports[str(seam)] = report
    
    return reports

def create_seam_summary_table(reports: Dict[str, SeamReport]) -> pd.DataFrame:
    """Create summary table for all seams"""
    rows = []
    
    for seam_name, report in reports.items():
        rows.append({
            'Seam': seam_name,
            'Measured (Mt)': report.measured['tonnage'] / 1e6,
            'Indicated (Mt)': report.indicated['tonnage'] / 1e6,
            'Inferred (Mt)': report.inferred['tonnage'] / 1e6,
            'Total (Mt)': report.total['tonnage'] / 1e6,
            'Avg Thickness (m)': report.total['avg_thickness'],
            'Area (km2)': report.total['area'] / 1e6
        })
    
    if rows:
        total_row = {
            'Seam': 'TOTAL',
            'Measured (Mt)': sum(r['Measured (Mt)'] for r in rows),
            'Indicated (Mt)': sum(r['Indicated (Mt)'] for r in rows),
            'Inferred (Mt)': sum(r['Inferred (Mt)'] for r in rows),
            'Total (Mt)': sum(r['Total (Mt)'] for r in rows),
            'Avg Thickness (m)': np.mean([r['Avg Thickness (m)'] for r in rows if r['Avg Thickness (m)'] > 0]),
            'Area (km2)': sum(r['Area (km2)'] for r in rows)
        }
        rows.append(total_row)
    
    return pd.DataFrame(rows)

# =============================================================================
# UI COMPONENTS
# =============================================================================

def render_seam_report_table(reports: Dict[str, SeamReport]) -> None:
    """Render per-seam resource table"""
    if not reports:
        st.info("No seam data available")
        return
    
    st.markdown("""
    <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-bottom: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 16px 0;">📊 Resource Summary by Seam</h4>
    </div>
    """, unsafe_allow_html=True)
    
    summary_df = create_seam_summary_table(reports)
    st.dataframe(summary_df.style.format({
        'Measured (Mt)': '{:.2f}',
        'Indicated (Mt)': '{:.2f}',
        'Inferred (Mt)': '{:.2f}',
        'Total (Mt)': '{:.2f}',
        'Avg Thickness (m)': '{:.2f}',
        'Area (km2)': '{:.3f}'
    }), use_container_width=True)

def render_grade_tonnage_section(df: pd.DataFrame, grade_col: str, commodity: str = "Resource") -> None:
    """Render grade-tonnage curve section"""
    st.markdown("""
    <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-bottom: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 16px 0;">📈 Grade-Tonnage Curve</h4>
    </div>
    """, unsafe_allow_html=True)
    
    gt_data = calculate_grade_tonnage_curve(df, grade_col)
    
    if gt_data.empty:
        st.info("No grade data available for grade-tonnage analysis")
        return
    
    fig = create_grade_tonnage_figure(gt_data, commodity)
    st.plotly_chart(fig, use_container_width=True)
    
    with st.expander("📋 View Grade-Tonnage Data"):
        st.dataframe(gt_data.style.format({
            'cutoff': '{:.2f}',
            'tonnage': '{:,.0f}',
            'avg_grade': '{:.2f}',
            'contained_metal': '{:,.0f}'
        }), use_container_width=True)

def render_string_upload() -> Optional[pd.DataFrame]:
    """Render string upload for reporting boundaries"""
    st.markdown("""
    <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-bottom: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 8px 0;">📏 Reporting Boundaries</h4>
        <p style="color: rgba(255,255,255,0.6); margin: 0; font-size: 13px;">
            Upload boundary strings (CSV) to constrain resource reporting
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload boundary file", type=['csv'], key="boundary_upload")
    
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"Loaded {len(df)} boundary points")
            return df
        except Exception as e:
            st.error(f"Error loading file: {e}")
    
    return None
