"""
StratAI Compliance Standards Module
Supports SAMREC, JORC, and NI 43-101 reporting standards
"""

import streamlit as st
from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum

class ComplianceStandard(Enum):
    SAMREC = "SAMREC"
    JORC = "JORC"
    NI_43_101 = "NI 43-101"

@dataclass
class ClassificationCriteria:
    """Drillhole spacing criteria for resource classification"""
    measured_max_spacing: float  # meters
    indicated_max_spacing: float  # meters
    inferred_max_spacing: float  # meters
    description: str

@dataclass
class ComplianceConfig:
    """Configuration for each compliance standard"""
    name: str
    full_name: str
    jurisdiction: str
    competent_person_title: str
    resource_categories: List[str]
    reserve_categories: List[str]
    classification_criteria: ClassificationCriteria
    report_sections: List[str]
    required_disclaimers: List[str]
    terminology: Dict[str, str]

# SAMREC Configuration (South African)
SAMREC_CONFIG = ComplianceConfig(
    name="SAMREC",
    full_name="South African Code for Reporting of Exploration Results, Mineral Resources and Mineral Reserves",
    jurisdiction="South Africa",
    competent_person_title="Competent Person",
    resource_categories=["Inferred", "Indicated", "Measured"],
    reserve_categories=["Probable", "Proved"],
    classification_criteria=ClassificationCriteria(
        measured_max_spacing=250,
        indicated_max_spacing=500,
        inferred_max_spacing=1000,
        description="Based on SAMREC 2016 guidelines for stratiform deposits"
    ),
    report_sections=[
        "Executive Summary",
        "Introduction and Terms of Reference",
        "Reliance on Other Experts",
        "Property Description and Location",
        "Accessibility, Climate, Local Resources, Infrastructure and Physiography",
        "History",
        "Geological Setting and Mineralisation",
        "Deposit Type",
        "Exploration",
        "Drilling",
        "Sample Preparation, Analyses and Security",
        "Data Verification",
        "Mineral Processing and Metallurgical Testing",
        "Mineral Resource Estimates",
        "Mineral Reserve Estimates",
        "Mining Methods",
        "Recovery Methods",
        "Project Infrastructure",
        "Market Studies and Contracts",
        "Environmental Studies, Permitting and Social or Community Impact",
        "Capital and Operating Costs",
        "Economic Analysis",
        "Adjacent Properties",
        "Other Relevant Data and Information",
        "Interpretation and Conclusions",
        "Recommendations",
        "References",
        "Competent Person's Certificate"
    ],
    required_disclaimers=[
        "This report has been prepared in accordance with the SAMREC Code (2016 Edition).",
        "The Competent Person has sufficient experience relevant to the style of mineralisation and type of deposit under consideration.",
        "The Competent Person consents to the inclusion of the matters based on their information in the form and context in which it appears."
    ],
    terminology={
        "resource": "Mineral Resource",
        "reserve": "Mineral Reserve",
        "competent_person": "Competent Person",
        "grade": "Grade/Quality",
        "tonnage": "Tonnage",
        "coal_resource": "Coal Resource",
        "coal_reserve": "Coal Reserve",
        "mtis": "Mineable Tonnes In Situ (MTIS)",
        "rom": "Run of Mine (ROM)",
        "saleable": "Saleable Product"
    }
)

# JORC Configuration (Australasian)
JORC_CONFIG = ComplianceConfig(
    name="JORC",
    full_name="Australasian Code for Reporting of Exploration Targets, Exploration Results, Mineral Resources, and Ore Reserves",
    jurisdiction="Australia/New Zealand",
    competent_person_title="Competent Person",
    resource_categories=["Inferred", "Indicated", "Measured"],
    reserve_categories=["Probable", "Proved"],
    classification_criteria=ClassificationCriteria(
        measured_max_spacing=250,
        indicated_max_spacing=500,
        inferred_max_spacing=1000,
        description="Based on JORC Code 2024 guidelines aligned with CRIRSCO"
    ),
    report_sections=[
        "Executive Summary",
        "Introduction",
        "Reliance on Other Experts",
        "Property Description and Location",
        "Accessibility, Climate, Local Resources, Infrastructure, Physiography",
        "History",
        "Geological Setting and Mineralisation",
        "Deposit Type",
        "Exploration",
        "Drilling",
        "Sample Preparation, Analyses, Security",
        "Data Verification",
        "Mineral Processing and Metallurgical Testing",
        "Mineral Resource Estimates",
        "Ore Reserve Estimates",
        "Mining Methods",
        "Recovery Methods",
        "Project Infrastructure",
        "Market Studies and Contracts",
        "Environmental Studies, Permitting, Social/Community Impact",
        "Capital and Operating Costs",
        "Economic Analysis",
        "Adjacent Properties",
        "Other Relevant Data and Information",
        "Interpretation and Conclusions",
        "Recommendations",
        "References",
        "Table 1 Checklist",
        "Competent Person's Consent Form"
    ],
    required_disclaimers=[
        "This report has been prepared in accordance with the JORC Code (2024 Edition).",
        "The information in this report that relates to Mineral Resources is based on information compiled by a Competent Person.",
        "The Competent Person has sufficient experience relevant to the style of mineralisation and type of deposit under consideration.",
        "The Competent Person consents to the inclusion of the matters based on their information in the form and context in which it appears."
    ],
    terminology={
        "resource": "Mineral Resource",
        "reserve": "Ore Reserve",
        "competent_person": "Competent Person",
        "grade": "Grade",
        "tonnage": "Tonnes",
        "coal_resource": "Coal Resource",
        "coal_reserve": "Coal Reserve",
        "exploration_target": "Exploration Target",
        "exploration_results": "Exploration Results"
    }
)

# NI 43-101 Configuration (Canadian)
NI_43_101_CONFIG = ComplianceConfig(
    name="NI 43-101",
    full_name="National Instrument 43-101 - Standards of Disclosure for Mineral Projects",
    jurisdiction="Canada",
    competent_person_title="Qualified Person",
    resource_categories=["Inferred", "Indicated", "Measured"],
    reserve_categories=["Probable", "Proven"],
    classification_criteria=ClassificationCriteria(
        measured_max_spacing=250,
        indicated_max_spacing=500,
        inferred_max_spacing=1000,
        description="Based on NI 43-101 guidelines aligned with CIM Definition Standards"
    ),
    report_sections=[
        "Title Page",
        "Table of Contents",
        "Summary",
        "Introduction",
        "Reliance on Other Experts",
        "Property Description and Location",
        "Accessibility, Climate, Local Resources, Infrastructure and Physiography",
        "History",
        "Geological Setting and Mineralization",
        "Deposit Type",
        "Exploration",
        "Drilling",
        "Sample Preparation, Analyses and Security",
        "Data Verification",
        "Mineral Processing and Metallurgical Testing",
        "Mineral Resource Estimates",
        "Mineral Reserve Estimates",
        "Mining Methods",
        "Recovery Methods",
        "Project Infrastructure",
        "Market Studies and Contracts",
        "Environmental Studies, Permitting and Social or Community Impact",
        "Capital and Operating Costs",
        "Economic Analysis",
        "Adjacent Properties",
        "Other Relevant Data and Information",
        "Interpretation and Conclusions",
        "Recommendations",
        "References",
        "Certificate of Qualified Person"
    ],
    required_disclaimers=[
        "This Technical Report has been prepared in accordance with National Instrument 43-101.",
        "The Qualified Person has verified the data disclosed, including sampling, analytical and test data underlying the information.",
        "The Qualified Person is independent of the issuer as defined in NI 43-101.",
        "The effective date of this Technical Report is as stated herein."
    ],
    terminology={
        "resource": "Mineral Resource",
        "reserve": "Mineral Reserve",
        "competent_person": "Qualified Person",
        "grade": "Grade",
        "tonnage": "Tonnes",
        "technical_report": "Technical Report",
        "preliminary_economic_assessment": "Preliminary Economic Assessment (PEA)",
        "pre_feasibility": "Pre-Feasibility Study (PFS)",
        "feasibility": "Feasibility Study (FS)"
    }
)

# Map of all configurations
COMPLIANCE_CONFIGS = {
    ComplianceStandard.SAMREC: SAMREC_CONFIG,
    ComplianceStandard.JORC: JORC_CONFIG,
    ComplianceStandard.NI_43_101: NI_43_101_CONFIG
}

def get_compliance_config(standard: ComplianceStandard) -> ComplianceConfig:
    """Get the configuration for a specific compliance standard"""
    return COMPLIANCE_CONFIGS[standard]

def classify_resource(spacing: float, standard: ComplianceStandard) -> str:
    """Classify resource based on drillhole spacing and compliance standard"""
    config = get_compliance_config(standard)
    criteria = config.classification_criteria
    
    if spacing <= criteria.measured_max_spacing:
        return "Measured"
    elif spacing <= criteria.indicated_max_spacing:
        return "Indicated"
    else:
        return "Inferred"

def get_terminology(standard: ComplianceStandard, term: str) -> str:
    """Get the correct terminology for a compliance standard"""
    config = get_compliance_config(standard)
    return config.terminology.get(term, term)

def render_compliance_selection():
    """Render the compliance standard selection UI"""
    st.markdown("""
    <style>
    .compliance-card {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        border: 2px solid #333;
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    .compliance-card:hover {
        border-color: #c8ff00;
        transform: translateY(-4px);
        box-shadow: 0 8px 32px rgba(200, 255, 0, 0.2);
    }
    .compliance-card.selected {
        border-color: #c8ff00;
        background: linear-gradient(135deg, #1a2a1a 0%, #2d3d2d 100%);
    }
    .compliance-title {
        color: #c8ff00;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .compliance-jurisdiction {
        color: #888;
        font-size: 0.9rem;
        margin-bottom: 12px;
    }
    .compliance-description {
        color: #ccc;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .compliance-features {
        margin-top: 16px;
        padding-top: 16px;
        border-top: 1px solid #444;
    }
    .compliance-feature {
        color: #aaa;
        font-size: 0.85rem;
        padding: 4px 0;
    }
    .compliance-feature::before {
        content: "✓ ";
        color: #c8ff00;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("## 📋 Select Reporting Standard")
    st.markdown("Choose the compliance standard for your resource estimation report. This will determine terminology, report structure, and classification criteria.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        samrec_selected = st.button(
            "🇿🇦 SAMREC",
            key="select_samrec",
            use_container_width=True,
            help="South African Code for Reporting"
        )
        st.markdown("""
        **South African Code**
        - Competent Person certification
        - MTIS and ROM reporting for coal
        - SSC Committee recognized
        """)
        if samrec_selected:
            return ComplianceStandard.SAMREC
    
    with col2:
        jorc_selected = st.button(
            "🇦🇺 JORC",
            key="select_jorc",
            use_container_width=True,
            help="Australasian Code for Reporting"
        )
        st.markdown("""
        **Australasian Code**
        - CRIRSCO aligned (2024)
        - Table 1 checklist required
        - AusIMM/AIG recognized
        """)
        if jorc_selected:
            return ComplianceStandard.JORC
    
    with col3:
        ni_selected = st.button(
            "🇨🇦 NI 43-101",
            key="select_ni43101",
            use_container_width=True,
            help="Canadian National Instrument"
        )
        st.markdown("""
        **Canadian Standard**
        - Qualified Person certification
        - CIM Definition Standards
        - TSX/TSXV compliant
        """)
        if ni_selected:
            return ComplianceStandard.NI_43_101
    
    return None

def get_report_template(standard: ComplianceStandard, commodity: str) -> Dict:
    """Get the report template structure for a compliance standard"""
    config = get_compliance_config(standard)
    
    template = {
        "title": f"{commodity} Resource Estimation Report",
        "standard": config.name,
        "full_standard_name": config.full_name,
        "jurisdiction": config.jurisdiction,
        "sections": config.report_sections,
        "disclaimers": config.required_disclaimers,
        "competent_person_title": config.competent_person_title,
        "terminology": config.terminology
    }
    
    return template

# Commodity types for stratiform deposits
STRATIFORM_COMMODITIES = [
    "Coal",
    "Iron Ore (BIF)",
    "Chrome",
    "Manganese",
    "Phosphate",
    "Potash",
    "Bauxite",
    "Uranium (Sandstone)",
    "Copper (Sediment-hosted)",
    "Lead-Zinc (SEDEX)",
    "Other Stratiform"
]

def get_default_sg(commodity: str) -> float:
    """Get default specific gravity for a commodity"""
    sg_defaults = {
        "Coal": 1.35,
        "Iron Ore (BIF)": 3.50,
        "Chrome": 4.50,
        "Manganese": 4.80,
        "Phosphate": 2.80,
        "Potash": 2.10,
        "Bauxite": 2.55,
        "Uranium (Sandstone)": 2.40,
        "Copper (Sediment-hosted)": 2.70,
        "Lead-Zinc (SEDEX)": 3.80,
        "Other Stratiform": 2.65
    }
    return sg_defaults.get(commodity, 2.65)
