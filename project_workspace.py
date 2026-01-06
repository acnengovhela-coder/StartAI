"""
StratAI v4.0 - Project Workspace Module
Save projects, version scenarios, compare runs, AI diff summary
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
import hashlib
import pickle
from pathlib import Path

# =============================================================================
# PROJECT STORAGE
# =============================================================================

PROJECTS_DIR = Path("/home/ubuntu/stratai/projects")
PROJECTS_DIR.mkdir(exist_ok=True)

class ProjectVersion:
    """Represents a single version/scenario of a project"""
    
    def __init__(self, version_id: str = None):
        self.version_id = version_id or self._generate_id()
        self.created_at = datetime.now().isoformat()
        self.name = f"Version {datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.description = ""
        self.data = {}
        self.parameters = {}
        self.results = {}
        self.model_state = {}
        
    def _generate_id(self) -> str:
        """Generate unique version ID"""
        return hashlib.md5(str(datetime.now().timestamp()).encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict:
        """Serialize version to dictionary"""
        return {
            'version_id': self.version_id,
            'created_at': self.created_at,
            'name': self.name,
            'description': self.description,
            'data': self.data,
            'parameters': self.parameters,
            'results': self.results,
            'model_state': self.model_state
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ProjectVersion':
        """Create version from dictionary"""
        version = cls(data.get('version_id'))
        version.created_at = data.get('created_at', datetime.now().isoformat())
        version.name = data.get('name', 'Unnamed Version')
        version.description = data.get('description', '')
        version.data = data.get('data', {})
        version.parameters = data.get('parameters', {})
        version.results = data.get('results', {})
        version.model_state = data.get('model_state', {})
        return version

class Project:
    """Represents a complete StratAI project"""
    
    def __init__(self, project_id: str = None):
        self.project_id = project_id or self._generate_id()
        self.created_at = datetime.now().isoformat()
        self.modified_at = datetime.now().isoformat()
        self.name = "New Project"
        self.description = ""
        self.commodity = ""
        self.compliance_standard = "SAMREC"
        self.versions: Dict[str, ProjectVersion] = {}
        self.current_version_id = None
        self.tags = []
        self.metadata = {}
        
    def _generate_id(self) -> str:
        """Generate unique project ID"""
        return hashlib.md5(str(datetime.now().timestamp()).encode()).hexdigest()[:16]
    
    def create_version(self, name: str = None, description: str = None) -> ProjectVersion:
        """Create a new version"""
        version = ProjectVersion()
        if name:
            version.name = name
        if description:
            version.description = description
        
        # Copy current state if exists
        if self.current_version_id and self.current_version_id in self.versions:
            current = self.versions[self.current_version_id]
            version.data = current.data.copy()
            version.parameters = current.parameters.copy()
            version.model_state = current.model_state.copy()
        
        self.versions[version.version_id] = version
        self.current_version_id = version.version_id
        self.modified_at = datetime.now().isoformat()
        
        return version
    
    def get_current_version(self) -> Optional[ProjectVersion]:
        """Get current active version"""
        if self.current_version_id:
            return self.versions.get(self.current_version_id)
        return None
    
    def switch_version(self, version_id: str) -> bool:
        """Switch to a different version"""
        if version_id in self.versions:
            self.current_version_id = version_id
            return True
        return False
    
    def delete_version(self, version_id: str) -> bool:
        """Delete a version"""
        if version_id in self.versions and len(self.versions) > 1:
            del self.versions[version_id]
            if self.current_version_id == version_id:
                self.current_version_id = list(self.versions.keys())[0]
            return True
        return False
    
    def to_dict(self) -> Dict:
        """Serialize project to dictionary"""
        return {
            'project_id': self.project_id,
            'created_at': self.created_at,
            'modified_at': self.modified_at,
            'name': self.name,
            'description': self.description,
            'commodity': self.commodity,
            'compliance_standard': self.compliance_standard,
            'versions': {k: v.to_dict() for k, v in self.versions.items()},
            'current_version_id': self.current_version_id,
            'tags': self.tags,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Project':
        """Create project from dictionary"""
        project = cls(data.get('project_id'))
        project.created_at = data.get('created_at', datetime.now().isoformat())
        project.modified_at = data.get('modified_at', datetime.now().isoformat())
        project.name = data.get('name', 'Unnamed Project')
        project.description = data.get('description', '')
        project.commodity = data.get('commodity', '')
        project.compliance_standard = data.get('compliance_standard', 'SAMREC')
        project.versions = {k: ProjectVersion.from_dict(v) for k, v in data.get('versions', {}).items()}
        project.current_version_id = data.get('current_version_id')
        project.tags = data.get('tags', [])
        project.metadata = data.get('metadata', {})
        return project
    
    def save(self) -> str:
        """Save project to disk"""
        self.modified_at = datetime.now().isoformat()
        filepath = PROJECTS_DIR / f"{self.project_id}.json"
        
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        
        return str(filepath)
    
    @classmethod
    def load(cls, project_id: str) -> Optional['Project']:
        """Load project from disk"""
        filepath = PROJECTS_DIR / f"{project_id}.json"
        
        if not filepath.exists():
            return None
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        return cls.from_dict(data)

# =============================================================================
# PROJECT MANAGER
# =============================================================================

class ProjectManager:
    """Manager for handling multiple projects"""
    
    def __init__(self):
        self.projects: Dict[str, Project] = {}
        self.current_project_id = None
        self._load_all_projects()
    
    def _load_all_projects(self):
        """Load all projects from disk"""
        if PROJECTS_DIR.exists():
            for filepath in PROJECTS_DIR.glob("*.json"):
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                    project = Project.from_dict(data)
                    self.projects[project.project_id] = project
                except Exception as e:
                    print(f"Error loading project {filepath}: {e}")
    
    def create_project(self, name: str, commodity: str = "", compliance: str = "SAMREC") -> Project:
        """Create a new project"""
        project = Project()
        project.name = name
        project.commodity = commodity
        project.compliance_standard = compliance
        project.create_version("Initial Version", "Project created")
        
        self.projects[project.project_id] = project
        self.current_project_id = project.project_id
        project.save()
        
        return project
    
    def get_current_project(self) -> Optional[Project]:
        """Get current active project"""
        if self.current_project_id:
            return self.projects.get(self.current_project_id)
        return None
    
    def switch_project(self, project_id: str) -> bool:
        """Switch to a different project"""
        if project_id in self.projects:
            self.current_project_id = project_id
            return True
        return False
    
    def delete_project(self, project_id: str) -> bool:
        """Delete a project"""
        if project_id in self.projects:
            filepath = PROJECTS_DIR / f"{project_id}.json"
            if filepath.exists():
                filepath.unlink()
            del self.projects[project_id]
            if self.current_project_id == project_id:
                self.current_project_id = list(self.projects.keys())[0] if self.projects else None
            return True
        return False
    
    def list_projects(self) -> List[Dict]:
        """List all projects with summary info"""
        return [
            {
                'project_id': p.project_id,
                'name': p.name,
                'commodity': p.commodity,
                'compliance': p.compliance_standard,
                'created_at': p.created_at,
                'modified_at': p.modified_at,
                'version_count': len(p.versions),
                'tags': p.tags
            }
            for p in self.projects.values()
        ]

# =============================================================================
# VERSION COMPARISON
# =============================================================================

def compare_versions(version1: ProjectVersion, version2: ProjectVersion) -> Dict:
    """Compare two versions and return differences"""
    
    diff = {
        'parameters': {},
        'results': {},
        'data_changes': [],
        'summary': []
    }
    
    # Compare parameters
    all_params = set(version1.parameters.keys()) | set(version2.parameters.keys())
    for param in all_params:
        val1 = version1.parameters.get(param)
        val2 = version2.parameters.get(param)
        
        if val1 != val2:
            diff['parameters'][param] = {
                'old': val1,
                'new': val2,
                'change': _calculate_change(val1, val2)
            }
    
    # Compare results
    all_results = set(version1.results.keys()) | set(version2.results.keys())
    for result in all_results:
        val1 = version1.results.get(result)
        val2 = version2.results.get(result)
        
        if val1 != val2:
            diff['results'][result] = {
                'old': val1,
                'new': val2,
                'change': _calculate_change(val1, val2)
            }
    
    # Generate summary
    if diff['parameters']:
        diff['summary'].append(f"{len(diff['parameters'])} parameter(s) changed")
    if diff['results']:
        diff['summary'].append(f"{len(diff['results'])} result(s) changed")
    
    return diff

def _calculate_change(old_val: Any, new_val: Any) -> str:
    """Calculate change description"""
    if old_val is None:
        return "Added"
    if new_val is None:
        return "Removed"
    
    try:
        old_num = float(old_val)
        new_num = float(new_val)
        pct_change = ((new_num - old_num) / old_num) * 100 if old_num != 0 else 0
        return f"{pct_change:+.1f}%"
    except:
        return "Modified"

def generate_ai_diff_summary(diff: Dict, version1_name: str, version2_name: str) -> str:
    """Generate AI-powered diff summary"""
    
    summary_parts = []
    
    # Parameter changes
    if diff['parameters']:
        param_changes = []
        for param, change in diff['parameters'].items():
            param_changes.append(f"- {param}: {change['old']} → {change['new']} ({change['change']})")
        summary_parts.append(f"**Parameter Changes:**\n" + "\n".join(param_changes))
    
    # Result changes
    if diff['results']:
        result_changes = []
        for result, change in diff['results'].items():
            result_changes.append(f"- {result}: {change['old']} → {change['new']} ({change['change']})")
        summary_parts.append(f"**Result Changes:**\n" + "\n".join(result_changes))
    
    # Overall summary
    if not summary_parts:
        return f"No significant changes between {version1_name} and {version2_name}."
    
    return f"**Changes from {version1_name} to {version2_name}:**\n\n" + "\n\n".join(summary_parts)

# =============================================================================
# UI COMPONENTS
# =============================================================================

def render_project_selector(manager: ProjectManager) -> Optional[Project]:
    """Render project selection UI"""
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.95) 0%, rgba(20,20,20,0.98) 100%);
                backdrop-filter: blur(15px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 16px; padding: 20px; margin-bottom: 16px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.3);">
        <h3 style="color: #c8ff00; margin: 0 0 16px 0;">📁 Project Workspace</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Project list
    projects = manager.list_projects()
    
    if not projects:
        st.info("No projects found. Create a new project to get started.")
        
        with st.form("new_project_form"):
            col1, col2 = st.columns(2)
            with col1:
                new_name = st.text_input("Project Name")
                new_commodity = st.selectbox("Commodity", ['Coal', 'Iron Ore', 'Chrome', 'Manganese', 'Other'])
            with col2:
                new_compliance = st.selectbox("Compliance Standard", ['SAMREC', 'JORC', 'NI 43-101'])
            
            if st.form_submit_button("➕ Create Project", type="primary"):
                if new_name:
                    project = manager.create_project(new_name, new_commodity, new_compliance)
                    st.success(f"Project '{new_name}' created!")
                    st.rerun()
        
        return None
    
    # Project selection
    col1, col2 = st.columns([3, 1])
    
    with col1:
        project_options = {p['name']: p['project_id'] for p in projects}
        current_name = next((p['name'] for p in projects if p['project_id'] == manager.current_project_id), None)
        
        selected_name = st.selectbox(
            "Select Project",
            list(project_options.keys()),
            index=list(project_options.keys()).index(current_name) if current_name else 0
        )
        
        if project_options[selected_name] != manager.current_project_id:
            manager.switch_project(project_options[selected_name])
            st.rerun()
    
    with col2:
        if st.button("➕ New Project"):
            st.session_state['show_new_project_form'] = True
    
    # New project form
    if st.session_state.get('show_new_project_form'):
        with st.form("new_project_form"):
            col1, col2 = st.columns(2)
            with col1:
                new_name = st.text_input("Project Name")
                new_commodity = st.selectbox("Commodity", ['Coal', 'Iron Ore', 'Chrome', 'Manganese', 'Other'])
            with col2:
                new_compliance = st.selectbox("Compliance Standard", ['SAMREC', 'JORC', 'NI 43-101'])
            
            col1, col2 = st.columns(2)
            with col1:
                if st.form_submit_button("Create", type="primary"):
                    if new_name:
                        project = manager.create_project(new_name, new_commodity, new_compliance)
                        st.session_state['show_new_project_form'] = False
                        st.success(f"Project '{new_name}' created!")
                        st.rerun()
            with col2:
                if st.form_submit_button("Cancel"):
                    st.session_state['show_new_project_form'] = False
                    st.rerun()
    
    return manager.get_current_project()

def render_version_manager(project: Project) -> None:
    """Render version management UI"""
    
    st.markdown("""
    <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-bottom: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 12px 0;">📋 Version History</h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Version list
    versions = list(project.versions.values())
    versions.sort(key=lambda v: v.created_at, reverse=True)
    
    for version in versions:
        is_current = version.version_id == project.current_version_id
        border_color = '#c8ff00' if is_current else 'rgba(255,255,255,0.2)'
        
        with st.container():
            col1, col2, col3 = st.columns([3, 1, 1])
            
            with col1:
                st.markdown(f"""
                <div style="background: rgba(30,30,30,0.6); border: 2px solid {border_color};
                            border-radius: 8px; padding: 12px;">
                    <div style="color: #c8ff00; font-weight: bold;">
                        {version.name} {'✓ Current' if is_current else ''}
                    </div>
                    <div style="color: rgba(255,255,255,0.6); font-size: 12px;">
                        {version.created_at[:19]}
                    </div>
                    <div style="color: rgba(255,255,255,0.8); font-size: 13px; margin-top: 4px;">
                        {version.description or 'No description'}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                if not is_current:
                    if st.button("🔄 Switch", key=f"switch_{version.version_id}"):
                        project.switch_version(version.version_id)
                        project.save()
                        st.rerun()
            
            with col3:
                if len(project.versions) > 1:
                    if st.button("🗑️", key=f"del_{version.version_id}"):
                        project.delete_version(version.version_id)
                        project.save()
                        st.rerun()
    
    # Create new version
    st.markdown("---")
    
    with st.expander("➕ Create New Version"):
        new_version_name = st.text_input("Version Name", key="new_version_name")
        new_version_desc = st.text_area("Description", key="new_version_desc")
        
        if st.button("Create Version", type="primary"):
            if new_version_name:
                project.create_version(new_version_name, new_version_desc)
                project.save()
                st.success(f"Version '{new_version_name}' created!")
                st.rerun()

def render_version_comparison(project: Project) -> None:
    """Render version comparison UI"""
    
    st.markdown("""
    <div style="background: rgba(30,30,30,0.8); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px; margin-bottom: 16px;">
        <h4 style="color: #c8ff00; margin: 0 0 12px 0;">🔍 Compare Versions</h4>
    </div>
    """, unsafe_allow_html=True)
    
    if len(project.versions) < 2:
        st.info("Need at least 2 versions to compare.")
        return
    
    versions = list(project.versions.values())
    version_options = {v.name: v.version_id for v in versions}
    
    col1, col2 = st.columns(2)
    
    with col1:
        version1_name = st.selectbox("Version 1 (Old)", list(version_options.keys()), key="compare_v1")
    
    with col2:
        version2_name = st.selectbox("Version 2 (New)", list(version_options.keys()), 
                                     index=min(1, len(version_options)-1), key="compare_v2")
    
    if st.button("🔍 Compare", type="primary"):
        v1 = project.versions[version_options[version1_name]]
        v2 = project.versions[version_options[version2_name]]
        
        diff = compare_versions(v1, v2)
        summary = generate_ai_diff_summary(diff, version1_name, version2_name)
        
        st.markdown(f"""
        <div style="background: rgba(0,188,212,0.1); border: 1px solid rgba(0,188,212,0.3);
                    border-radius: 8px; padding: 16px; margin-top: 16px;">
            <h5 style="color: #00bcd4; margin: 0 0 12px 0;">📊 Comparison Results</h5>
            <div style="color: white; white-space: pre-wrap;">{summary}</div>
        </div>
        """, unsafe_allow_html=True)

def render_project_info(project: Project) -> None:
    """Render project information panel"""
    
    current_version = project.get_current_version()
    
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, rgba(30,30,30,0.9) 0%, rgba(20,20,20,0.95) 100%);
                backdrop-filter: blur(10px); border: 1px solid rgba(200,255,0,0.2);
                border-radius: 12px; padding: 16px;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h4 style="color: #c8ff00; margin: 0;">{project.name}</h4>
                <div style="color: rgba(255,255,255,0.6); font-size: 12px;">
                    {project.commodity} | {project.compliance_standard}
                </div>
            </div>
            <div style="text-align: right;">
                <div style="color: rgba(255,255,255,0.6); font-size: 11px;">Current Version</div>
                <div style="color: #c8ff00; font-weight: bold;">{current_version.name if current_version else 'None'}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_quick_save(project: Project) -> None:
    """Render quick save button"""
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        if st.button("💾 Save Project", type="primary"):
            project.save()
            st.success("Project saved!")
    
    with col2:
        st.markdown(f"""
        <div style="color: rgba(255,255,255,0.5); font-size: 12px; padding-top: 8px;">
            Last saved: {project.modified_at[:19]}
        </div>
        """, unsafe_allow_html=True)
