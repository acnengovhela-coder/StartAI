"""
StratAI AI Assistant Module
Voice and text-based geological assistant with Gemini AI integration
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
import re
import os
from openai import OpenAI

class AIAssistant:
    """AI-powered geological assistant with voice and text capabilities"""
    
    def __init__(self, is_beginner: bool = True):
        self.is_beginner = is_beginner
        self.conversation_history: List[Dict] = []
        self.client = None
        self._init_client()
        
        # Command patterns for natural language processing
        self.command_patterns = {
            'filter': [
                r'filter\s+(?:by\s+)?(\w+)\s*([<>=!]+)\s*(\d+\.?\d*)',
                r'show\s+(?:me\s+)?(?:holes?\s+)?(?:with\s+)?(\w+)\s*([<>=!]+)\s*(\d+\.?\d*)',
                r'find\s+(?:holes?\s+)?(?:where\s+)?(\w+)\s*([<>=!]+)\s*(\d+\.?\d*)'
            ],
            'reset': [
                r'reset\s+(?:all\s+)?filters?',
                r'clear\s+(?:all\s+)?filters?',
                r'show\s+all\s+(?:data|holes?)?'
            ],
            'highlight': [
                r'highlight\s+(\w+)',
                r'show\s+(\w+)\s+seam',
                r'select\s+(\w+)'
            ],
            'statistics': [
                r'show\s+(?:me\s+)?(?:the\s+)?statistics?',
                r'(?:what\s+are\s+)?(?:the\s+)?stats?',
                r'summarize?\s+(?:the\s+)?data'
            ],
            'help': [
                r'help',
                r'what\s+can\s+(?:you|i)\s+do',
                r'commands?'
            ],
            'explain': [
                r'explain\s+(.+)',
                r'what\s+is\s+(.+)',
                r'why\s+(.+)',
                r'how\s+(?:do\s+(?:i|we)\s+)?(.+)'
            ]
        }
    
    def _init_client(self):
        """Initialize the OpenAI client for Gemini"""
        try:
            self.client = OpenAI()
        except Exception as e:
            st.warning(f"AI client initialization failed: {str(e)}")
            self.client = None
    
    def process_command(self, user_input: str, df: Optional[pd.DataFrame] = None) -> Dict:
        """Process user command and return response with actions"""
        user_input_lower = user_input.lower().strip()
        
        # Check for filter commands
        for pattern in self.command_patterns['filter']:
            match = re.search(pattern, user_input_lower)
            if match:
                column, operator, value = match.groups()
                return self._handle_filter(column, operator, float(value), df)
        
        # Check for reset commands
        for pattern in self.command_patterns['reset']:
            if re.search(pattern, user_input_lower):
                return self._handle_reset()
        
        # Check for highlight commands
        for pattern in self.command_patterns['highlight']:
            match = re.search(pattern, user_input_lower)
            if match:
                target = match.group(1)
                return self._handle_highlight(target, df)
        
        # Check for statistics commands
        for pattern in self.command_patterns['statistics']:
            if re.search(pattern, user_input_lower):
                return self._handle_statistics(df)
        
        # Check for help commands
        for pattern in self.command_patterns['help']:
            if re.search(pattern, user_input_lower):
                return self._handle_help()
        
        # Check for explain commands
        for pattern in self.command_patterns['explain']:
            match = re.search(pattern, user_input_lower)
            if match:
                topic = match.group(1)
                return self._handle_explain(topic)
        
        # Use AI for complex queries
        return self._handle_ai_query(user_input, df)
    
    def _handle_filter(self, column: str, operator: str, value: float, df: Optional[pd.DataFrame]) -> Dict:
        """Handle filter command"""
        if df is None:
            return {
                'action': 'error',
                'message': "No data loaded. Please load your data first.",
                'beginner_explanation': "You need to upload your drillhole data before you can filter it."
            }
        
        # Find matching column (case-insensitive)
        matching_cols = [c for c in df.columns if column.lower() in c.lower()]
        
        if not matching_cols:
            return {
                'action': 'error',
                'message': f"Column '{column}' not found. Available columns: {', '.join(df.columns[:10])}",
                'beginner_explanation': f"I couldn't find a column called '{column}'. Check your data columns and try again."
            }
        
        actual_column = matching_cols[0]
        
        return {
            'action': 'filter',
            'column': actual_column,
            'operator': operator,
            'value': value,
            'message': f"Filtering {actual_column} {operator} {value}",
            'beginner_explanation': f"I'm now showing only the drillholes where {actual_column} is {operator} {value}. This helps you focus on specific parts of your data."
        }
    
    def _handle_reset(self) -> Dict:
        """Handle reset filters command"""
        return {
            'action': 'reset_filters',
            'message': "All filters have been reset.",
            'beginner_explanation': "I've removed all filters so you can see all your data again."
        }
    
    def _handle_highlight(self, target: str, df: Optional[pd.DataFrame]) -> Dict:
        """Handle highlight command"""
        return {
            'action': 'highlight',
            'target': target.upper(),
            'message': f"Highlighting {target.upper()}",
            'beginner_explanation': f"I'm highlighting {target.upper()} in the visualization so you can easily see where it occurs."
        }
    
    def _handle_statistics(self, df: Optional[pd.DataFrame]) -> Dict:
        """Handle statistics command"""
        if df is None:
            return {
                'action': 'error',
                'message': "No data loaded.",
                'beginner_explanation': "Please load your data first to see statistics."
            }
        
        stats = {
            'total_records': len(df),
            'columns': len(df.columns)
        }
        
        if 'HoleID' in df.columns:
            stats['unique_holes'] = df['HoleID'].nunique()
        
        if 'Thickness' in df.columns:
            stats['avg_thickness'] = df['Thickness'].mean()
            stats['max_thickness'] = df['Thickness'].max()
            stats['min_thickness'] = df['Thickness'].min()
        
        if 'Lithology' in df.columns:
            stats['lithologies'] = df['Lithology'].unique().tolist()
        
        return {
            'action': 'show_statistics',
            'statistics': stats,
            'message': "Here are your data statistics:",
            'beginner_explanation': "These statistics give you an overview of your dataset, including how many drillholes you have and the range of values."
        }
    
    def _handle_help(self) -> Dict:
        """Handle help command"""
        commands = """
**Available Commands:**

📊 **Data Filtering:**
- "Filter by Thickness > 5"
- "Show holes with CV > 25"
- "Find where Ash < 15"

🔄 **Reset:**
- "Reset all filters"
- "Clear filters"
- "Show all data"

🎯 **Highlighting:**
- "Highlight COAL_SEAM_1"
- "Show SEAM_2"

📈 **Statistics:**
- "Show statistics"
- "What are the stats?"

❓ **Learning (Beginner Mode):**
- "Explain resource classification"
- "What is JORC?"
- "Why do we need drillhole spacing?"
- "How do I estimate tonnage?"
"""
        return {
            'action': 'show_help',
            'message': commands,
            'beginner_explanation': "These are all the commands I understand. You can type them naturally - I'll figure out what you mean!"
        }
    
    def _handle_explain(self, topic: str) -> Dict:
        """Handle explain command with geological knowledge"""
        explanations = {
            'resource classification': """
**Resource Classification** determines the confidence level of your mineral resource estimate.

| Category | Confidence | Typical Spacing | Can Convert To |
|----------|------------|-----------------|----------------|
| **Measured** | High | <250m | Proved/Probable Reserve |
| **Indicated** | Moderate | 250-500m | Probable Reserve |
| **Inferred** | Low | >500m | Cannot convert directly |

The classification depends on:
1. **Drillhole spacing** - closer spacing = higher confidence
2. **Geological continuity** - how predictable is the deposit?
3. **Data quality** - are your samples reliable?
""",
            'jorc': """
**JORC Code** (Joint Ore Reserves Committee) is the Australasian standard for reporting mineral resources and ore reserves.

Key principles:
- **Transparency**: All material information must be disclosed
- **Materiality**: Report information that could affect decisions
- **Competence**: Reports must be prepared by qualified professionals

The 2024 edition is aligned with CRIRSCO international standards.
""",
            'samrec': """
**SAMREC Code** is the South African standard for reporting exploration results, mineral resources, and mineral reserves.

Key features:
- Requires a **Competent Person** registered with a recognized professional organization
- Specific guidelines for **coal resources** (MTIS, ROM, Saleable)
- Aligned with international CRIRSCO standards
""",
            'drillhole spacing': """
**Drillhole Spacing** is the average distance between drillholes in your project.

Why it matters:
- **Closer spacing** = more data = higher confidence
- **Wider spacing** = less data = lower confidence

Typical guidelines for stratiform deposits:
- **Measured**: <250m spacing
- **Indicated**: 250-500m spacing
- **Inferred**: >500m spacing

The appropriate spacing depends on the geological complexity of your deposit.
""",
            'tonnage': """
**Tonnage Calculation** for stratiform deposits:

**Formula:** Tonnage = Area × Thickness × Density (SG)

Where:
- **Area** = Extent of the deposit (m²)
- **Thickness** = Average seam thickness (m)
- **Density** = Specific Gravity (t/m³)

Example:
- Area: 1,000,000 m²
- Thickness: 3 m
- SG: 1.5 t/m³
- **Tonnage = 1,000,000 × 3 × 1.5 = 4,500,000 tonnes**
""",
            'specific gravity': """
**Specific Gravity (SG)** or **Density** is the mass per unit volume of the material.

Typical values:
| Commodity | SG (t/m³) |
|-----------|-----------|
| Coal | 1.3-1.5 |
| Iron Ore | 3.0-4.0 |
| Chrome | 4.0-4.5 |
| Manganese | 4.5-5.0 |

SG is critical for converting volume to tonnage. Always use measured values when available.
"""
        }
        
        # Find matching explanation
        topic_lower = topic.lower()
        for key, explanation in explanations.items():
            if key in topic_lower or topic_lower in key:
                return {
                    'action': 'explain',
                    'message': explanation,
                    'beginner_explanation': "This is fundamental geological knowledge that will help you understand resource estimation."
                }
        
        # Use AI for unknown topics
        return self._handle_ai_query(f"Explain {topic} in the context of mineral resource estimation", None)
    
    def _handle_ai_query(self, query: str, df: Optional[pd.DataFrame]) -> Dict:
        """Handle complex queries using AI"""
        if self.client is None:
            return {
                'action': 'message',
                'message': "I understand you're asking about: " + query + "\n\nFor complex questions, please try one of the specific commands (type 'help' to see them).",
                'beginner_explanation': "I can help with specific commands. Type 'help' to see what I can do!"
            }
        
        try:
            # Build context
            context = "You are a geological AI assistant helping with mineral resource estimation. "
            if self.is_beginner:
                context += "The user is a beginner, so explain concepts simply and thoroughly. "
            
            if df is not None:
                context += f"The user has loaded data with {len(df)} records and columns: {', '.join(df.columns[:10])}. "
            
            response = self.client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[
                    {"role": "system", "content": context},
                    {"role": "user", "content": query}
                ],
                max_tokens=500
            )
            
            ai_response = response.choices[0].message.content
            
            return {
                'action': 'message',
                'message': ai_response,
                'beginner_explanation': "This answer was generated by AI based on geological knowledge." if self.is_beginner else None
            }
            
        except Exception as e:
            return {
                'action': 'error',
                'message': f"I couldn't process that query. Try a specific command or rephrase your question.",
                'beginner_explanation': f"There was an issue: {str(e)}"
            }
    
    def get_status_message(self, action: str, stage: str, is_beginner: bool = True) -> Dict[str, str]:
        """Get status message for what the tool is doing (and why in beginner mode)"""
        
        status_messages = {
            'loading_data': {
                'what': "Loading and validating your data files...",
                'why': "We need to check that your data is complete and properly formatted before we can use it for modeling."
            },
            'validating_collar': {
                'what': "Validating collar coordinates...",
                'why': "Collar coordinates define where each drillhole starts. Invalid coordinates would place holes in wrong locations."
            },
            'validating_intervals': {
                'what': "Checking interval data (From/To depths)...",
                'why': "Intervals must be valid (From < To) to calculate correct thicknesses and volumes."
            },
            'merging_data': {
                'what': "Merging collar, lithology, survey, and assay data...",
                'why': "Combining all data sources creates a complete picture of each drillhole for modeling."
            },
            'calculating_spacing': {
                'what': "Calculating drillhole spacing...",
                'why': "Drillhole spacing determines resource classification (Measured/Indicated/Inferred)."
            },
            'building_surfaces': {
                'what': "Building roof and floor surfaces using RBF interpolation...",
                'why': "Interpolation estimates values between drillholes to create continuous surfaces."
            },
            'calculating_volumes': {
                'what': "Calculating block volumes...",
                'why': "Volume = Area × Thickness. This is the first step in tonnage calculation."
            },
            'calculating_tonnage': {
                'what': "Converting volumes to tonnage...",
                'why': "Tonnage = Volume × Specific Gravity. This gives us the total resource estimate."
            },
            'classifying_resources': {
                'what': "Classifying resources based on confidence...",
                'why': "Classification (Measured/Indicated/Inferred) reflects how confident we are in the estimate."
            },
            'generating_report': {
                'what': "Generating compliance report...",
                'why': "The report documents your methodology and results according to industry standards."
            },
            'running_audit': {
                'what': "Running quality control audit...",
                'why': "Audits check for errors and ensure your estimate meets professional standards."
            }
        }
        
        msg = status_messages.get(action, {'what': f"Processing {action}...", 'why': "This step is part of the estimation workflow."})
        
        if is_beginner:
            return {'what': msg['what'], 'why': msg['why']}
        else:
            return {'what': msg['what'], 'why': None}


def render_chat_interface(assistant: AIAssistant, df: Optional[pd.DataFrame] = None):
    """Render the always-visible chat interface"""
    
    st.markdown("""
    <style>
    .chat-container {
        background: linear-gradient(135deg, #1a1a1a 0%, #252525 100%);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
    }
    .chat-message {
        padding: 12px;
        margin: 8px 0;
        border-radius: 8px;
    }
    .user-message {
        background: #2a3a2a;
        border-left: 3px solid #c8ff00;
    }
    .assistant-message {
        background: #2a2a3a;
        border-left: 3px solid #00c8ff;
    }
    .chat-input {
        background: #1a1a1a;
        border: 1px solid #444;
        border-radius: 8px;
        padding: 12px;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize chat history in session state
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat header
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown("### 🤖 StratAI Assistant")
    with col2:
        input_mode = st.radio("Input", ["Text", "Voice"], horizontal=True, label_visibility="collapsed")
    with col3:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    # Chat history display
    chat_container = st.container()
    with chat_container:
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
    
    # Input area
    if input_mode == "Text":
        col1, col2 = st.columns([5, 1])
        with col1:
            user_input = st.text_input(
                "Message",
                placeholder="Ask me anything... (e.g., 'Filter by Thickness > 5')",
                key="chat_input",
                label_visibility="collapsed"
            )
        with col2:
            send_clicked = st.button("Send", use_container_width=True, type="primary")
        
        if send_clicked and user_input:
            # Add user message
            st.session_state.chat_history.append({
                'role': 'user',
                'content': user_input
            })
            
            # Process command
            response = assistant.process_command(user_input, df)
            
            # Build response message
            response_text = response.get('message', 'I processed your request.')
            if assistant.is_beginner and response.get('beginner_explanation'):
                response_text += f"\n\n💡 *{response['beginner_explanation']}*"
            
            # Add assistant message
            st.session_state.chat_history.append({
                'role': 'assistant',
                'content': response_text
            })
            
            # Store action for main app to process
            st.session_state.pending_action = response
            
            st.rerun()
    
    else:  # Voice mode
        st.info("🎤 Voice input: Click the microphone and speak your command")
        st.markdown("""
        <p style="color: #888; font-size: 0.9rem;">
        Voice recognition uses your browser's built-in speech-to-text. 
        Speak clearly and wait for the transcription to appear.
        </p>
        """, unsafe_allow_html=True)
        
        # Note: Actual voice input would require JavaScript integration
        # For now, show a placeholder
        if st.button("🎤 Start Listening", use_container_width=True):
            st.warning("Voice input requires browser microphone access. Please use text input for now.")
    
    # Quick commands
    st.markdown("**Quick Commands:**")
    quick_cols = st.columns(4)
    
    quick_commands = [
        ("📊 Stats", "Show statistics"),
        ("🔄 Reset", "Reset all filters"),
        ("❓ Help", "Help"),
        ("📖 Explain", "Explain resource classification")
    ]
    
    for i, (label, command) in enumerate(quick_commands):
        with quick_cols[i]:
            if st.button(label, use_container_width=True, key=f"quick_{i}"):
                st.session_state.chat_history.append({'role': 'user', 'content': command})
                response = assistant.process_command(command, df)
                response_text = response.get('message', '')
                if assistant.is_beginner and response.get('beginner_explanation'):
                    response_text += f"\n\n💡 *{response['beginner_explanation']}*"
                st.session_state.chat_history.append({'role': 'assistant', 'content': response_text})
                st.session_state.pending_action = response
                st.rerun()


def render_status_panel(assistant: AIAssistant, current_action: str, progress: float = 0):
    """Render the status panel showing what the tool is doing"""
    
    status = assistant.get_status_message(current_action, "", assistant.is_beginner)
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1a2a1a 0%, #2a3a2a 100%);
        border: 1px solid #c8ff00;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
    ">
        <div style="color: #c8ff00; font-weight: bold; margin-bottom: 8px;">
            ⚙️ Processing...
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"**{status['what']}**")
    
    if progress > 0:
        st.progress(progress)
    
    if status['why'] and assistant.is_beginner:
        st.markdown(f"""
        <div style="
            background: #2a2a3a;
            border-left: 3px solid #00c8ff;
            padding: 12px;
            margin-top: 8px;
            border-radius: 0 8px 8px 0;
        ">
            <strong>💡 Why?</strong> {status['why']}
        </div>
        """, unsafe_allow_html=True)
