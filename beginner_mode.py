"""
StratAI Beginner Mode Module
============================
This module provides comprehensive guidance and educational content for users
who are learning mineral resource estimation. It includes:
- Step-by-step explanations
- Contextual tooltips
- Educational content for each workflow stage
- Interactive guidance through the AI Assistant

Author: StratAI Development Team
Version: 2.1.0
"""

import streamlit as st
from typing import Dict, List, Optional

# =============================================================================
# USER MODE CONFIGURATION
# =============================================================================

class UserMode:
    """User experience modes for the application."""
    BEGINNER = "beginner"
    EXPERT = "expert"
    
    MODE_DESCRIPTIONS = {
        BEGINNER: "🎓 Learning mode with step-by-step guidance, explanations, and educational content",
        EXPERT: "⚡ Streamlined interface for experienced geologists"
    }


def initialize_user_mode():
    """Initialize user mode in session state."""
    if 'user_mode' not in st.session_state:
        st.session_state.user_mode = None  # Force selection on first visit
    if 'show_mode_selector' not in st.session_state:
        st.session_state.show_mode_selector = True


def render_mode_selector():
    """Render the mode selection screen for first-time users."""
    st.markdown("""
    <style>
    .mode-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        border-radius: 15px;
        padding: 25px;
        margin: 10px 0;
        border: 2px solid transparent;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    .mode-card:hover {
        border-color: #28a745;
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(40, 167, 69, 0.3);
    }
    .mode-title {
        font-size: 24px;
        font-weight: bold;
        color: #ffffff;
        margin-bottom: 10px;
    }
    .mode-description {
        color: #8bb8e8;
        font-size: 14px;
        line-height: 1.6;
    }
    .welcome-header {
        text-align: center;
        padding: 30px 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="welcome-header">
        <h1>⛏️ Welcome to StratAI</h1>
        <p style="color: #8bb8e8; font-size: 18px;">AI-Powered Mineral Resource Estimation</p>
        <p style="color: #ffffff; font-size: 16px; margin-top: 20px;">Please select your experience level to customize your experience:</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎓 Beginner Mode
        **Perfect for learning resource estimation**
        
        This mode includes:
        - ✅ Step-by-step guidance through each stage
        - ✅ Explanations of WHY each step is important
        - ✅ Educational tooltips and definitions
        - ✅ AI Assistant ready to answer questions
        - ✅ Visual cues and progress tracking
        - ✅ Best practice recommendations
        """)
        if st.button("🎓 Start as Beginner", key="beginner_btn", use_container_width=True):
            st.session_state.user_mode = UserMode.BEGINNER
            st.session_state.show_mode_selector = False
            st.rerun()
    
    with col2:
        st.markdown("""
        ### ⚡ Expert Mode
        **Streamlined for experienced geologists**
        
        This mode includes:
        - ✅ Clean, minimal interface
        - ✅ Quick access to all features
        - ✅ Advanced configuration options
        - ✅ AI Assistant for complex queries
        - ✅ No tutorial interruptions
        - ✅ Full control over workflow
        """)
        if st.button("⚡ Start as Expert", key="expert_btn", use_container_width=True):
            st.session_state.user_mode = UserMode.EXPERT
            st.session_state.show_mode_selector = False
            st.rerun()


def is_beginner_mode() -> bool:
    """Check if the application is in beginner mode."""
    return st.session_state.get('user_mode') == UserMode.BEGINNER


def is_expert_mode() -> bool:
    """Check if the application is in expert mode."""
    return st.session_state.get('user_mode') == UserMode.EXPERT


# =============================================================================
# EDUCATIONAL CONTENT - WORKFLOW STAGES
# =============================================================================

STAGE_GUIDANCE = {
    1: {  # Data Management
        "title": "📁 Stage 1: Data Management",
        "why_important": """
**Why is Data Management Important?**

Data management is the foundation of any resource estimation. Poor data quality leads to unreliable estimates, 
which can result in:
- 💰 Financial losses from over/under-estimation
- ⚠️ Safety risks from incorrect mine planning
- 📉 Loss of investor confidence
- 🚫 Regulatory non-compliance

**What you'll learn in this stage:**
1. How to prepare drillhole data for analysis
2. Required data formats and columns
3. Data validation and quality checks
        """,
        "what_to_do": """
**What to do now:**

1. **Upload your drillhole data** (CSV format) or use the demo data to explore
2. **Required columns:** HoleID, X, Y, Z, From, To, Lithology
3. **Optional columns:** Quality, Density, Grade values

The system will automatically validate your data and flag any issues.
        """,
        "tips": [
            "💡 Always backup your original data before processing",
            "💡 Ensure coordinates are in a consistent projection system",
            "💡 Check that From/To depths are in the correct order (From < To)",
            "💡 Verify that HoleID values are unique for each drillhole"
        ],
        "common_mistakes": [
            "❌ Missing or inconsistent coordinate systems",
            "❌ Negative thickness values (From > To)",
            "❌ Duplicate HoleID entries",
            "❌ Missing lithology codes for key intervals"
        ]
    },
    2: {  # Geological Modelling
        "title": "🌐 Stage 2: Geological Modelling",
        "why_important": """
**Why is Geological Modelling Important?**

Geological modelling creates a 3D representation of the deposit, which is essential for:
- 📊 Understanding the spatial distribution of mineralization
- 🎯 Identifying areas of high/low grade
- 📐 Calculating accurate volumes
- 🗺️ Planning optimal mining sequences

**What you'll learn in this stage:**
1. How 3D surfaces are created from drillhole data
2. Understanding interpolation methods (RBF, Kriging)
3. Interpreting geological continuity
        """,
        "what_to_do": """
**What to do now:**

1. **Select your target seam/lithology** from the dropdown
2. **View the 3D model** - rotate, zoom, and pan to explore
3. **Check the implicit surfaces** - these show the roof and floor of your deposit
4. **Review cross-sections** to understand vertical continuity

The AI uses Radial Basis Function (RBF) interpolation to create smooth, geologically realistic surfaces.
        """,
        "tips": [
            "💡 Rotate the 3D model to view from different angles",
            "💡 Check if the surfaces honor the drillhole intersections",
            "💡 Look for areas with sparse data - these have higher uncertainty",
            "💡 Use cross-sections to validate the model against geological knowledge"
        ],
        "common_mistakes": [
            "❌ Extrapolating too far beyond drillhole coverage",
            "❌ Ignoring structural controls (faults, folds)",
            "❌ Over-smoothing surfaces in complex geology",
            "❌ Not validating the model against known geology"
        ]
    },
    3: {  # Resource Estimation
        "title": "📊 Stage 3: Resource Estimation",
        "why_important": """
**Why is Resource Estimation Important?**

Resource estimation quantifies the mineral inventory and classifies it based on confidence levels:
- 💎 **MEASURED** - Highest confidence, suitable for mine planning
- 🔷 **INDICATED** - Reasonable confidence, suitable for feasibility studies
- 🔶 **INFERRED** - Lower confidence, requires more drilling

**What you'll learn in this stage:**
1. How tonnage and volume are calculated
2. Understanding resource classification (JORC/SAMREC)
3. The role of drillhole spacing in classification
        """,
        "what_to_do": """
**What to do now:**

1. **Review the resource metrics** - tonnage, volume, average thickness
2. **Check the classification** - based on drillhole spacing
3. **Run the AI Audit** to get a confidence scorecard
4. **Understand the spacing guidelines:**
   - < 250m spacing = MEASURED
   - 250-500m spacing = INDICATED
   - > 500m spacing = INFERRED
        """,
        "tips": [
            "💡 Classification is based on geological confidence, not just spacing",
            "💡 Consider geological complexity when interpreting classification",
            "💡 Higher density drilling improves confidence but increases cost",
            "💡 Always document assumptions used in the estimation"
        ],
        "common_mistakes": [
            "❌ Applying blanket classification without considering geology",
            "❌ Using inappropriate density values",
            "❌ Not accounting for mining losses and dilution",
            "❌ Ignoring data quality issues"
        ]
    },
    4: {  # Report Generation
        "title": "📄 Stage 4: Report Generation",
        "why_important": """
**Why is Report Generation Important?**

A well-documented report is essential for:
- 📋 Regulatory compliance (JORC, SAMREC, NI 43-101)
- 💼 Investor communication and due diligence
- 📚 Historical record keeping
- ✅ Competent Person sign-off

**What you'll learn in this stage:**
1. Components of a compliant resource report
2. The role of the Competent Person (CP)
3. Required disclaimers and statements
        """,
        "what_to_do": """
**What to do now:**

1. **Review all metrics** before generating the report
2. **Run the AI Audit** if you haven't already
3. **Download the PDF Report** - includes:
   - Resource summary table
   - Classification methodology
   - Quality assessment (if audit completed)
   - Competent Person disclaimer

⚠️ **Important:** The generated report is a template. A qualified Competent Person must review and sign off before public disclosure.
        """,
        "tips": [
            "💡 Always have a CP review the report before publication",
            "💡 Document all assumptions and limitations",
            "💡 Include data quality assessments",
            "💡 Reference the applicable reporting code (JORC/SAMREC)"
        ],
        "common_mistakes": [
            "❌ Publishing without CP sign-off",
            "❌ Omitting material assumptions",
            "❌ Not disclosing data limitations",
            "❌ Using outdated or incorrect reporting standards"
        ]
    }
}


# =============================================================================
# GLOSSARY AND DEFINITIONS
# =============================================================================

GLOSSARY = {
    "Drillhole": "A hole drilled into the ground to obtain geological samples and information about subsurface conditions.",
    "Lithology": "The physical characteristics of a rock unit, including mineral composition, grain size, and texture.",
    "Seam": "A layer or stratum of coal or other mineral deposit.",
    "From/To": "The depth interval (in meters) representing the start and end of a geological unit in a drillhole.",
    "Collar": "The surface location where a drillhole begins, defined by X, Y coordinates and elevation (Z).",
    "Thickness": "The vertical or true thickness of a geological unit, calculated as To - From.",
    "Interpolation": "A mathematical method to estimate values between known data points.",
    "RBF": "Radial Basis Function - an interpolation method that creates smooth surfaces through data points.",
    "Kriging": "A geostatistical interpolation method that provides both estimates and uncertainty measures.",
    "JORC": "Joint Ore Reserves Committee - Australian code for reporting mineral resources and reserves.",
    "SAMREC": "South African Code for Reporting of Exploration Results, Mineral Resources and Mineral Reserves.",
    "Competent Person": "A qualified professional responsible for the technical content of a resource report.",
    "Measured Resource": "Highest confidence category - sufficient data for detailed mine planning.",
    "Indicated Resource": "Moderate confidence - suitable for pre-feasibility and feasibility studies.",
    "Inferred Resource": "Lower confidence - requires additional drilling to upgrade.",
    "Specific Gravity": "The density of a material relative to water (g/cm³ or t/m³).",
    "Tonnage": "The total mass of mineral material, calculated as Volume × Density.",
    "Cut-off Grade": "The minimum grade at which material is considered economically viable to mine."
}


def render_glossary_tooltip(term: str) -> str:
    """Return a tooltip-style explanation for a geological term."""
    if term in GLOSSARY:
        return f"ℹ️ **{term}:** {GLOSSARY[term]}"
    return ""


def render_glossary_sidebar():
    """Render a glossary section in the sidebar for beginner mode."""
    if not is_beginner_mode():
        return
    
    with st.expander("📖 Glossary of Terms", expanded=False):
        st.markdown("*Click on any term to learn more:*")
        for term, definition in sorted(GLOSSARY.items()):
            st.markdown(f"**{term}**")
            st.caption(definition)
            st.markdown("---")


# =============================================================================
# CONTEXTUAL GUIDANCE FUNCTIONS
# =============================================================================

def render_stage_guidance(stage: int):
    """Render educational guidance for the current workflow stage."""
    if not is_beginner_mode():
        return
    
    if stage not in STAGE_GUIDANCE:
        return
    
    guidance = STAGE_GUIDANCE[stage]
    
    with st.expander(f"📚 {guidance['title']} - Learning Guide", expanded=True):
        # Why is this important?
        st.markdown(guidance["why_important"])
        
        st.markdown("---")
        
        # What to do now
        st.markdown(guidance["what_to_do"])
        
        st.markdown("---")
        
        # Tips
        st.markdown("**💡 Pro Tips:**")
        for tip in guidance["tips"]:
            st.markdown(tip)
        
        st.markdown("---")
        
        # Common mistakes
        st.markdown("**⚠️ Common Mistakes to Avoid:**")
        for mistake in guidance["common_mistakes"]:
            st.markdown(mistake)


def render_contextual_help(context: str):
    """Render contextual help based on what the user is doing."""
    if not is_beginner_mode():
        return
    
    help_content = {
        "data_upload": """
        **📤 Uploading Data**
        
        Your CSV file should contain these columns:
        - **HoleID**: Unique identifier for each drillhole
        - **X, Y**: Horizontal coordinates (Easting, Northing)
        - **Z**: Collar elevation (meters above sea level)
        - **From, To**: Depth intervals (meters from collar)
        - **Lithology**: Rock/mineral type code
        
        *Need help? Ask the AI Assistant: "What format should my data be in?"*
        """,
        "seam_selection": """
        **🎯 Selecting a Target Seam**
        
        Choose the lithology unit you want to model and estimate:
        - This filters the data to show only that unit
        - The 3D model will be built for this seam
        - Resource calculations apply to this selection
        
        *Tip: Start with your primary economic unit*
        """,
        "3d_model": """
        **🌐 Understanding the 3D Model**
        
        The model shows:
        - 🔴 **Red diamonds**: Drillhole collar locations
        - 🌈 **Colored points**: Seam intersections (color = thickness)
        - ⬛ **Grey surface**: Seam roof (top)
        - 🟫 **Brown surface**: Seam floor (bottom)
        
        *Navigation: Drag to rotate, scroll to zoom, right-click to pan*
        """,
        "resource_estimate": """
        **📊 Understanding Resource Estimates**
        
        Key metrics explained:
        - **Tonnage**: Total mass = Volume × Specific Gravity
        - **Volume**: 3D space occupied by the deposit
        - **Avg Thickness**: Mean seam thickness across all intersections
        - **Classification**: Confidence level based on data density
        
        *Higher drillhole density = higher confidence classification*
        """,
        "ai_audit": """
        **🔍 AI Audit Explained**
        
        The AI Audit checks:
        1. **Drillhole spacing** → Determines classification
        2. **Data errors** → Identifies From > To issues
        3. **Coverage** → Calculates deposit area
        4. **Confidence score** → Overall data quality rating
        
        *Run this before generating your final report*
        """
    }
    
    if context in help_content:
        st.info(help_content[context])


def render_beginner_welcome():
    """Render a welcome message for beginner mode users."""
    if not is_beginner_mode():
        return
    
    if 'beginner_welcome_shown' not in st.session_state:
        st.session_state.beginner_welcome_shown = True
        st.balloons()
        st.success("""
        🎓 **Welcome to Beginner Mode!**
        
        You'll see helpful guidance throughout your journey. Look for:
        - 📚 **Learning Guides** - Expandable sections with detailed explanations
        - 💡 **Pro Tips** - Best practices from experienced geologists
        - ℹ️ **Info boxes** - Contextual help when you need it
        - 🤖 **AI Assistant** - Ask any question about resource estimation!
        
        *You can switch to Expert Mode anytime from the sidebar.*
        """)


def render_ask_ai_prompt(topic: str):
    """Render a prompt suggesting the user ask the AI about a topic."""
    if not is_beginner_mode():
        return
    
    st.markdown(f"""
    <div style="background: #1e3a5f; padding: 10px 15px; border-radius: 8px; border-left: 4px solid #28a745; margin: 10px 0;">
        <span style="color: #8bb8e8;">🤖 <strong>Need help?</strong> Ask the AI Assistant:</span><br>
        <span style="color: #ffffff; font-style: italic;">"{topic}"</span>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# MODE SWITCHER WIDGET
# =============================================================================

def render_mode_switcher():
    """Render a widget to switch between beginner and expert modes."""
    current_mode = st.session_state.get('user_mode', UserMode.BEGINNER)
    
    st.markdown("---")
    st.markdown("**🔄 Experience Mode**")
    
    mode_options = {
        UserMode.BEGINNER: "🎓 Beginner (with guidance)",
        UserMode.EXPERT: "⚡ Expert (streamlined)"
    }
    
    selected = st.radio(
        "Select mode:",
        options=list(mode_options.keys()),
        format_func=lambda x: mode_options[x],
        index=0 if current_mode == UserMode.BEGINNER else 1,
        key="mode_switcher",
        label_visibility="collapsed"
    )
    
    if selected != current_mode:
        st.session_state.user_mode = selected
        st.rerun()


# =============================================================================
# AI ASSISTANT PROMPTS FOR BEGINNERS
# =============================================================================

BEGINNER_AI_PROMPTS = {
    "getting_started": [
        "What is mineral resource estimation?",
        "How do I prepare my drillhole data?",
        "What columns do I need in my CSV file?",
        "Explain the difference between JORC and SAMREC"
    ],
    "data_management": [
        "What does the From and To columns mean?",
        "How do I check my data quality?",
        "What is a drillhole collar?",
        "Why is coordinate system important?"
    ],
    "geological_modelling": [
        "How does 3D interpolation work?",
        "What is RBF interpolation?",
        "How do I interpret the 3D model?",
        "What are implicit surfaces?"
    ],
    "resource_estimation": [
        "How is tonnage calculated?",
        "What determines resource classification?",
        "What is specific gravity and why does it matter?",
        "Explain Measured vs Indicated vs Inferred"
    ],
    "reporting": [
        "What is a Competent Person?",
        "What should be in a resource report?",
        "What are the JORC reporting requirements?",
        "How do I document my assumptions?"
    ]
}


def render_suggested_questions(stage: int):
    """Render suggested questions for the AI Assistant based on current stage."""
    if not is_beginner_mode():
        return
    
    stage_to_category = {
        1: "data_management",
        2: "geological_modelling",
        3: "resource_estimation",
        4: "reporting"
    }
    
    category = stage_to_category.get(stage, "getting_started")
    questions = BEGINNER_AI_PROMPTS.get(category, BEGINNER_AI_PROMPTS["getting_started"])
    
    st.markdown("**💬 Suggested Questions:**")
    for q in questions[:3]:  # Show top 3 questions
        if st.button(f"❓ {q}", key=f"q_{hash(q)}", use_container_width=True):
            st.session_state.ai_suggested_question = q
            st.rerun()
