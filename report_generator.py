"""
StratAI Report Generation Module
Generates compliance-formatted reports (SAMREC, JORC, NI 43-101)
Supports Word and PDF export with editing capabilities
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from io import BytesIO
from fpdf import FPDF
import json

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

from compliance_module import ComplianceStandard, get_compliance_config, get_terminology


class ReportData:
    """Container for all report data"""
    
    def __init__(self):
        self.project_name: str = ""
        self.project_location: str = ""
        self.report_date: str = datetime.now().strftime("%Y-%m-%d")
        self.effective_date: str = datetime.now().strftime("%Y-%m-%d")
        self.competent_person: str = ""
        self.cp_qualifications: str = ""
        self.cp_organization: str = ""
        self.commodity: str = ""
        self.compliance_standard: ComplianceStandard = ComplianceStandard.SAMREC
        
        # Data summary
        self.total_drillholes: int = 0
        self.total_meters_drilled: float = 0
        self.data_date_range: str = ""
        
        # Resource estimates
        self.resource_estimates: List[Dict] = []
        self.total_tonnage: float = 0
        self.total_volume: float = 0
        self.avg_thickness: float = 0
        self.avg_spacing: float = 0
        self.classification: str = ""
        
        # Quality parameters
        self.quality_parameters: Dict = {}
        
        # Figures (base64 encoded or file paths)
        self.figures: List[Dict] = []
        
        # Custom sections (editable by user)
        self.custom_sections: Dict[str, str] = {}


class ReportGenerator:
    """Generates compliance reports in Word and PDF formats"""
    
    def __init__(self, standard: ComplianceStandard):
        self.standard = standard
        self.config = get_compliance_config(standard)
        self.report_data = ReportData()
    
    def set_report_data(self, data: ReportData):
        """Set the report data"""
        self.report_data = data
        self.report_data.compliance_standard = self.standard
    
    def generate_word_report(self) -> BytesIO:
        """Generate Word document report"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx is required for Word export")
        
        doc = Document()
        
        # Set document properties
        core_properties = doc.core_properties
        core_properties.author = self.report_data.competent_person
        core_properties.title = f"{self.report_data.project_name} - Resource Estimation Report"
        
        # Title page
        self._add_title_page(doc)
        
        # Table of contents placeholder
        doc.add_page_break()
        doc.add_heading('Table of Contents', level=1)
        doc.add_paragraph('[Table of Contents - Update field after editing]')
        
        # Executive Summary
        doc.add_page_break()
        self._add_executive_summary(doc)
        
        # Main sections based on compliance standard
        for section in self.config.report_sections[:15]:  # First 15 sections
            doc.add_page_break()
            self._add_section(doc, section)
        
        # Resource Estimate Tables
        doc.add_page_break()
        self._add_resource_tables(doc)
        
        # Figures
        if self.report_data.figures:
            doc.add_page_break()
            self._add_figures_section(doc)
        
        # Disclaimers and CP Statement
        doc.add_page_break()
        self._add_disclaimers(doc)
        
        # Save to BytesIO
        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        return buffer
    
    def _add_title_page(self, doc):
        """Add title page to Word document"""
        # Add spacing
        for _ in range(5):
            doc.add_paragraph()
        
        # Title
        title = doc.add_heading(self.report_data.project_name, level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        # Subtitle
        subtitle = doc.add_paragraph()
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = subtitle.add_run(f"\n{get_terminology(self.standard, 'resource')} Estimation Report")
        run.font.size = Pt(18)
        
        # Compliance standard
        standard_para = doc.add_paragraph()
        standard_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = standard_para.add_run(f"\nPrepared in accordance with the {self.config.full_name}")
        run.font.size = Pt(12)
        run.italic = True
        
        # Add spacing
        for _ in range(5):
            doc.add_paragraph()
        
        # Project details
        details = doc.add_paragraph()
        details.alignment = WD_ALIGN_PARAGRAPH.CENTER
        details.add_run(f"Location: {self.report_data.project_location}\n\n")
        details.add_run(f"Commodity: {self.report_data.commodity}\n\n")
        details.add_run(f"Effective Date: {self.report_data.effective_date}\n\n")
        details.add_run(f"Report Date: {self.report_data.report_date}\n\n")
        
        # Competent Person
        cp_para = doc.add_paragraph()
        cp_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp_para.add_run(f"\n\nPrepared by:\n")
        run = cp_para.add_run(f"{self.report_data.competent_person}\n")
        run.bold = True
        cp_para.add_run(f"{self.report_data.cp_qualifications}\n")
        cp_para.add_run(f"{self.report_data.cp_organization}")
    
    def _add_executive_summary(self, doc):
        """Add executive summary section"""
        doc.add_heading('Executive Summary', level=1)
        
        # Introduction
        intro = self.report_data.custom_sections.get('executive_summary_intro', 
            f"This report presents the {get_terminology(self.standard, 'resource')} estimation for the "
            f"{self.report_data.project_name} project, located at {self.report_data.project_location}. "
            f"The estimation has been prepared in accordance with the {self.config.name} Code."
        )
        doc.add_paragraph(intro)
        
        # Key Results
        doc.add_heading('Key Results', level=2)
        
        # Create summary table
        table = doc.add_table(rows=6, cols=2)
        table.style = 'Table Grid'
        
        data = [
            ('Total Drillholes', str(self.report_data.total_drillholes)),
            ('Average Drillhole Spacing', f'{self.report_data.avg_spacing:.0f} m'),
            ('Resource Classification', self.report_data.classification),
            ('Total Tonnage', f'{self.report_data.total_tonnage:,.0f} tonnes'),
            ('Total Volume', f'{self.report_data.total_volume:,.0f} m³'),
            ('Average Thickness', f'{self.report_data.avg_thickness:.2f} m')
        ]
        
        for i, (label, value) in enumerate(data):
            table.rows[i].cells[0].text = label
            table.rows[i].cells[1].text = value
        
        # Resource Statement
        doc.add_heading('Resource Statement', level=2)
        
        if self.report_data.resource_estimates:
            # Create resource table
            headers = ['Classification', 'Seam', 'Tonnage (t)', 'Volume (m³)', 'Avg Thickness (m)']
            table = doc.add_table(rows=len(self.report_data.resource_estimates) + 1, cols=len(headers))
            table.style = 'Table Grid'
            
            # Headers
            for j, header in enumerate(headers):
                table.rows[0].cells[j].text = header
                table.rows[0].cells[j].paragraphs[0].runs[0].bold = True
            
            # Data
            for i, estimate in enumerate(self.report_data.resource_estimates):
                table.rows[i+1].cells[0].text = estimate.get('classification', '')
                table.rows[i+1].cells[1].text = estimate.get('seam', '')
                table.rows[i+1].cells[2].text = f"{estimate.get('tonnage', 0):,.0f}"
                table.rows[i+1].cells[3].text = f"{estimate.get('volume', 0):,.0f}"
                table.rows[i+1].cells[4].text = f"{estimate.get('thickness', 0):.2f}"
    
    def _add_section(self, doc, section_name: str):
        """Add a standard section"""
        doc.add_heading(section_name, level=1)
        
        # Check for custom content
        section_key = section_name.lower().replace(' ', '_')
        if section_key in self.report_data.custom_sections:
            doc.add_paragraph(self.report_data.custom_sections[section_key])
        else:
            # Add placeholder text
            doc.add_paragraph(f"[Content for {section_name} to be added]")
    
    def _add_resource_tables(self, doc):
        """Add detailed resource estimation tables"""
        doc.add_heading(f'{get_terminology(self.standard, "resource")} Estimates', level=1)
        
        # Methodology
        doc.add_heading('Estimation Methodology', level=2)
        methodology = self.report_data.custom_sections.get('methodology',
            "The resource estimation was conducted using industry-standard methods including:\n"
            "- Drillhole data validation and quality control\n"
            "- Geological interpretation and domain modeling\n"
            "- Geostatistical analysis and variography\n"
            "- Block model construction and grade interpolation\n"
            "- Resource classification based on data density and geological confidence"
        )
        doc.add_paragraph(methodology)
        
        # Classification criteria
        doc.add_heading('Classification Criteria', level=2)
        criteria = self.config.classification_criteria
        doc.add_paragraph(
            f"Resources have been classified according to {self.config.name} guidelines:\n"
            f"- Measured: Drillhole spacing ≤ {criteria.measured_max_spacing}m\n"
            f"- Indicated: Drillhole spacing ≤ {criteria.indicated_max_spacing}m\n"
            f"- Inferred: Drillhole spacing > {criteria.indicated_max_spacing}m"
        )
    
    def _add_figures_section(self, doc):
        """Add figures section"""
        doc.add_heading('Figures', level=1)
        
        for i, figure in enumerate(self.report_data.figures):
            doc.add_heading(figure.get('title', f'Figure {i+1}'), level=2)
            if 'path' in figure:
                try:
                    doc.add_picture(figure['path'], width=Inches(6))
                except:
                    doc.add_paragraph(f"[Figure: {figure.get('title', 'Untitled')}]")
            doc.add_paragraph(figure.get('caption', ''))
    
    def _add_disclaimers(self, doc):
        """Add disclaimers and CP statement"""
        doc.add_heading(f'{self.config.competent_person_title} Statement', level=1)
        
        for disclaimer in self.config.required_disclaimers:
            doc.add_paragraph(disclaimer)
        
        # Signature block
        doc.add_paragraph()
        doc.add_paragraph()
        sig = doc.add_paragraph()
        sig.add_run("_" * 40 + "\n")
        sig.add_run(f"{self.report_data.competent_person}\n")
        sig.add_run(f"{self.config.competent_person_title}\n")
        sig.add_run(f"{self.report_data.cp_qualifications}\n")
        sig.add_run(f"Date: {self.report_data.report_date}")
    
    def generate_pdf_report(self) -> BytesIO:
        """Generate PDF report"""
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Title page
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 24)
        pdf.cell(0, 60, '', ln=True)
        pdf.cell(0, 10, self.report_data.project_name, ln=True, align='C')
        
        pdf.set_font('Helvetica', '', 16)
        pdf.cell(0, 10, f'{get_terminology(self.standard, "resource")} Estimation Report', ln=True, align='C')
        
        pdf.set_font('Helvetica', 'I', 12)
        pdf.cell(0, 10, f'Prepared in accordance with {self.config.name}', ln=True, align='C')
        
        pdf.cell(0, 20, '', ln=True)
        pdf.set_font('Helvetica', '', 12)
        pdf.cell(0, 8, f'Location: {self.report_data.project_location}', ln=True, align='C')
        pdf.cell(0, 8, f'Commodity: {self.report_data.commodity}', ln=True, align='C')
        pdf.cell(0, 8, f'Effective Date: {self.report_data.effective_date}', ln=True, align='C')
        
        pdf.cell(0, 20, '', ln=True)
        pdf.set_font('Helvetica', 'B', 12)
        pdf.cell(0, 8, f'Prepared by: {self.report_data.competent_person}', ln=True, align='C')
        pdf.set_font('Helvetica', '', 10)
        pdf.cell(0, 6, self.report_data.cp_qualifications, ln=True, align='C')
        
        # Executive Summary
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 16)
        pdf.cell(0, 10, 'Executive Summary', ln=True)
        
        pdf.set_font('Helvetica', '', 11)
        summary_text = (
            f"This report presents the {get_terminology(self.standard, 'resource')} estimation for the "
            f"{self.report_data.project_name} project. The estimation has been prepared in accordance "
            f"with the {self.config.name} Code."
        )
        pdf.multi_cell(0, 6, summary_text)
        
        # Key Results Table
        pdf.cell(0, 10, '', ln=True)
        pdf.set_font('Helvetica', 'B', 12)
        pdf.cell(0, 8, 'Key Results', ln=True)
        
        pdf.set_font('Helvetica', '', 10)
        results = [
            ('Total Drillholes', str(self.report_data.total_drillholes)),
            ('Average Spacing', f'{self.report_data.avg_spacing:.0f} m'),
            ('Classification', self.report_data.classification),
            ('Total Tonnage', f'{self.report_data.total_tonnage:,.0f} t'),
            ('Average Thickness', f'{self.report_data.avg_thickness:.2f} m')
        ]
        
        for label, value in results:
            pdf.cell(80, 7, label, border=1)
            pdf.cell(80, 7, value, border=1, ln=True)
        
        # Resource Statement
        if self.report_data.resource_estimates:
            pdf.cell(0, 10, '', ln=True)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 8, 'Resource Statement', ln=True)
            
            pdf.set_font('Helvetica', 'B', 9)
            pdf.cell(35, 7, 'Classification', border=1)
            pdf.cell(35, 7, 'Seam', border=1)
            pdf.cell(40, 7, 'Tonnage (t)', border=1)
            pdf.cell(40, 7, 'Volume (m3)', border=1)
            pdf.cell(30, 7, 'Thickness (m)', border=1, ln=True)
            
            pdf.set_font('Helvetica', '', 9)
            for est in self.report_data.resource_estimates:
                pdf.cell(35, 6, est.get('classification', ''), border=1)
                pdf.cell(35, 6, est.get('seam', ''), border=1)
                pdf.cell(40, 6, f"{est.get('tonnage', 0):,.0f}", border=1)
                pdf.cell(40, 6, f"{est.get('volume', 0):,.0f}", border=1)
                pdf.cell(30, 6, f"{est.get('thickness', 0):.2f}", border=1, ln=True)
        
        # Disclaimers
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, f'{self.config.competent_person_title} Statement', ln=True)
        
        pdf.set_font('Helvetica', '', 10)
        for disclaimer in self.config.required_disclaimers:
            pdf.multi_cell(0, 6, disclaimer)
            pdf.cell(0, 4, '', ln=True)
        
        # Signature
        pdf.cell(0, 20, '', ln=True)
        pdf.cell(0, 6, '_' * 50, ln=True)
        pdf.cell(0, 6, self.report_data.competent_person, ln=True)
        pdf.cell(0, 6, f'{self.config.competent_person_title}', ln=True)
        pdf.cell(0, 6, f'Date: {self.report_data.report_date}', ln=True)
        
        # Save to BytesIO
        buffer = BytesIO()
        pdf.output(buffer)
        buffer.seek(0)
        return buffer


def render_report_editor(report_data: ReportData, standard: ComplianceStandard):
    """Render the report editing interface"""
    
    config = get_compliance_config(standard)
    
    st.markdown("### 📝 Report Editor")
    st.markdown(f"*Preparing report according to {config.full_name}*")
    
    # Project Information
    with st.expander("📋 Project Information", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            report_data.project_name = st.text_input(
                "Project Name",
                value=report_data.project_name,
                key="rpt_project_name"
            )
            report_data.project_location = st.text_input(
                "Project Location",
                value=report_data.project_location,
                key="rpt_location"
            )
            report_data.commodity = st.text_input(
                "Commodity",
                value=report_data.commodity,
                key="rpt_commodity"
            )
        with col2:
            report_data.effective_date = st.date_input(
                "Effective Date",
                value=datetime.strptime(report_data.effective_date, "%Y-%m-%d") if report_data.effective_date else datetime.now(),
                key="rpt_eff_date"
            ).strftime("%Y-%m-%d")
            report_data.report_date = st.date_input(
                "Report Date",
                value=datetime.now(),
                key="rpt_date"
            ).strftime("%Y-%m-%d")
    
    # Competent Person Information
    with st.expander(f"👤 {config.competent_person_title} Information", expanded=True):
        report_data.competent_person = st.text_input(
            f"{config.competent_person_title} Name",
            value=report_data.competent_person,
            key="rpt_cp_name"
        )
        report_data.cp_qualifications = st.text_input(
            "Qualifications",
            value=report_data.cp_qualifications,
            placeholder="e.g., BSc Geology, MSc Mining Engineering, Pr.Sci.Nat.",
            key="rpt_cp_qual"
        )
        report_data.cp_organization = st.text_input(
            "Professional Organization",
            value=report_data.cp_organization,
            placeholder="e.g., SACNASP, AusIMM, PGO",
            key="rpt_cp_org"
        )
    
    # Custom Sections
    with st.expander("📄 Edit Report Sections", expanded=False):
        st.markdown("Edit the content of key report sections:")
        
        # Executive Summary
        report_data.custom_sections['executive_summary_intro'] = st.text_area(
            "Executive Summary Introduction",
            value=report_data.custom_sections.get('executive_summary_intro', ''),
            height=150,
            key="rpt_exec_summary"
        )
        
        # Methodology
        report_data.custom_sections['methodology'] = st.text_area(
            "Estimation Methodology",
            value=report_data.custom_sections.get('methodology', ''),
            height=150,
            key="rpt_methodology"
        )
        
        # Geological Setting
        report_data.custom_sections['geological_setting'] = st.text_area(
            "Geological Setting",
            value=report_data.custom_sections.get('geological_setting', ''),
            height=150,
            key="rpt_geology"
        )
    
    return report_data


def render_report_preview(report_data: ReportData, standard: ComplianceStandard):
    """Render a preview of the report"""
    
    config = get_compliance_config(standard)
    
    st.markdown("### 📖 Report Preview")
    
    # Title
    st.markdown(f"""
    <div style="text-align: center; padding: 20px; background: #1a1a1a; border-radius: 8px; margin-bottom: 20px;">
        <h1 style="color: #c8ff00;">{report_data.project_name}</h1>
        <h3>{get_terminology(standard, 'resource')} Estimation Report</h3>
        <p style="color: #888;"><em>Prepared in accordance with {config.name}</em></p>
        <p>Effective Date: {report_data.effective_date}</p>
        <p><strong>{config.competent_person_title}:</strong> {report_data.competent_person}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key Results
    st.markdown("#### Key Results")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Classification", report_data.classification)
    with col2:
        st.metric("Total Tonnage", f"{report_data.total_tonnage:,.0f} t")
    with col3:
        st.metric("Avg Thickness", f"{report_data.avg_thickness:.2f} m")
    
    # Resource Table
    if report_data.resource_estimates:
        st.markdown("#### Resource Statement")
        df = pd.DataFrame(report_data.resource_estimates)
        st.dataframe(df, use_container_width=True)
    
    # Disclaimers
    st.markdown("#### Disclaimers")
    for disclaimer in config.required_disclaimers[:2]:
        st.markdown(f"> {disclaimer}")


def render_export_options(report_data: ReportData, standard: ComplianceStandard):
    """Render export options for the report"""
    
    st.markdown("### 📤 Export Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📄 Export as Word (.docx)", use_container_width=True, type="primary"):
            if DOCX_AVAILABLE:
                try:
                    generator = ReportGenerator(standard)
                    generator.set_report_data(report_data)
                    docx_buffer = generator.generate_word_report()
                    
                    st.download_button(
                        label="⬇️ Download Word Report",
                        data=docx_buffer,
                        file_name=f"{report_data.project_name.replace(' ', '_')}_Report.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )
                except Exception as e:
                    st.error(f"Error generating Word report: {str(e)}")
            else:
                st.warning("python-docx is required for Word export. Install with: pip install python-docx")
    
    with col2:
        if st.button("📑 Export as PDF", use_container_width=True):
            try:
                generator = ReportGenerator(standard)
                generator.set_report_data(report_data)
                pdf_buffer = generator.generate_pdf_report()
                
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_buffer,
                    file_name=f"{report_data.project_name.replace(' ', '_')}_Report.pdf",
                    mime="application/pdf"
                )
            except Exception as e:
                st.error(f"Error generating PDF report: {str(e)}")
