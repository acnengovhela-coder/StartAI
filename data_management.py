"""
StratAI Data Management Module
Handles separate geology files: Collar, Lithology, Survey, Assay, Structure
Supports CSV, Excel, and DXF file formats
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import io
import re

@dataclass
class DataFile:
    """Represents a loaded data file"""
    name: str
    file_type: str
    data: pd.DataFrame
    columns: List[str]
    row_count: int
    validation_status: str
    validation_messages: List[str]

class DataManager:
    """Manages all geological data files"""
    
    REQUIRED_COLLAR_COLUMNS = ['HoleID', 'X', 'Y', 'Z']
    REQUIRED_LITHOLOGY_COLUMNS = ['HoleID', 'From', 'To', 'Lithology']
    REQUIRED_SURVEY_COLUMNS = ['HoleID', 'Depth', 'Dip', 'Azimuth']
    REQUIRED_ASSAY_COLUMNS = ['HoleID', 'From', 'To']
    
    def __init__(self):
        self.collar_data: Optional[pd.DataFrame] = None
        self.lithology_data: Optional[pd.DataFrame] = None
        self.survey_data: Optional[pd.DataFrame] = None
        self.assay_data: Optional[pd.DataFrame] = None
        self.structure_data: Optional[Dict] = None
        self.merged_data: Optional[pd.DataFrame] = None
        self.validation_results: Dict[str, List[str]] = {}
    
    def load_collar_file(self, file) -> Tuple[bool, List[str]]:
        """Load and validate collar file"""
        messages = []
        try:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                return False, ["Unsupported file format. Please use CSV or Excel."]
            
            # Standardize column names
            df.columns = [self._standardize_column_name(col) for col in df.columns]
            
            # Check required columns
            missing = [col for col in self.REQUIRED_COLLAR_COLUMNS if col not in df.columns]
            if missing:
                # Try to find similar columns
                for req_col in missing:
                    found = self._find_similar_column(req_col, df.columns)
                    if found:
                        df = df.rename(columns={found: req_col})
                        messages.append(f"Mapped '{found}' to '{req_col}'")
                
                # Check again
                missing = [col for col in self.REQUIRED_COLLAR_COLUMNS if col not in df.columns]
                if missing:
                    return False, [f"Missing required columns: {', '.join(missing)}"]
            
            # Validate data types
            for col in ['X', 'Y', 'Z']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Check for invalid values
            null_coords = df[['X', 'Y', 'Z']].isnull().any(axis=1).sum()
            if null_coords > 0:
                messages.append(f"Warning: {null_coords} rows have invalid coordinates")
            
            self.collar_data = df
            messages.append(f"Successfully loaded {len(df)} collar records")
            return True, messages
            
        except Exception as e:
            return False, [f"Error loading file: {str(e)}"]
    
    def load_lithology_file(self, file) -> Tuple[bool, List[str]]:
        """Load and validate lithology file"""
        messages = []
        try:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                return False, ["Unsupported file format. Please use CSV or Excel."]
            
            df.columns = [self._standardize_column_name(col) for col in df.columns]
            
            # Check required columns
            missing = [col for col in self.REQUIRED_LITHOLOGY_COLUMNS if col not in df.columns]
            if missing:
                for req_col in missing:
                    found = self._find_similar_column(req_col, df.columns)
                    if found:
                        df = df.rename(columns={found: req_col})
                        messages.append(f"Mapped '{found}' to '{req_col}'")
                
                missing = [col for col in self.REQUIRED_LITHOLOGY_COLUMNS if col not in df.columns]
                if missing:
                    return False, [f"Missing required columns: {', '.join(missing)}"]
            
            # Validate From/To
            df['From'] = pd.to_numeric(df['From'], errors='coerce')
            df['To'] = pd.to_numeric(df['To'], errors='coerce')
            
            # Check for negative thickness
            negative_thickness = (df['From'] > df['To']).sum()
            if negative_thickness > 0:
                messages.append(f"Warning: {negative_thickness} intervals have From > To")
            
            self.lithology_data = df
            messages.append(f"Successfully loaded {len(df)} lithology records")
            return True, messages
            
        except Exception as e:
            return False, [f"Error loading file: {str(e)}"]
    
    def load_survey_file(self, file) -> Tuple[bool, List[str]]:
        """Load and validate survey file"""
        messages = []
        try:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                return False, ["Unsupported file format. Please use CSV or Excel."]
            
            df.columns = [self._standardize_column_name(col) for col in df.columns]
            
            # Check required columns
            missing = [col for col in self.REQUIRED_SURVEY_COLUMNS if col not in df.columns]
            if missing:
                for req_col in missing:
                    found = self._find_similar_column(req_col, df.columns)
                    if found:
                        df = df.rename(columns={found: req_col})
                        messages.append(f"Mapped '{found}' to '{req_col}'")
                
                missing = [col for col in self.REQUIRED_SURVEY_COLUMNS if col not in df.columns]
                if missing:
                    return False, [f"Missing required columns: {', '.join(missing)}"]
            
            # Validate numeric columns
            for col in ['Depth', 'Dip', 'Azimuth']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Validate dip range (-90 to 90)
            if 'Dip' in df.columns:
                invalid_dip = ((df['Dip'] < -90) | (df['Dip'] > 90)).sum()
                if invalid_dip > 0:
                    messages.append(f"Warning: {invalid_dip} records have invalid dip values")
            
            # Validate azimuth range (0 to 360)
            if 'Azimuth' in df.columns:
                invalid_az = ((df['Azimuth'] < 0) | (df['Azimuth'] > 360)).sum()
                if invalid_az > 0:
                    messages.append(f"Warning: {invalid_az} records have invalid azimuth values")
            
            self.survey_data = df
            messages.append(f"Successfully loaded {len(df)} survey records")
            return True, messages
            
        except Exception as e:
            return False, [f"Error loading file: {str(e)}"]
    
    def load_assay_file(self, file) -> Tuple[bool, List[str]]:
        """Load and validate assay file"""
        messages = []
        try:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                return False, ["Unsupported file format. Please use CSV or Excel."]
            
            df.columns = [self._standardize_column_name(col) for col in df.columns]
            
            # Check required columns
            missing = [col for col in self.REQUIRED_ASSAY_COLUMNS if col not in df.columns]
            if missing:
                for req_col in missing:
                    found = self._find_similar_column(req_col, df.columns)
                    if found:
                        df = df.rename(columns={found: req_col})
                        messages.append(f"Mapped '{found}' to '{req_col}'")
                
                missing = [col for col in self.REQUIRED_ASSAY_COLUMNS if col not in df.columns]
                if missing:
                    return False, [f"Missing required columns: {', '.join(missing)}"]
            
            # Validate From/To
            df['From'] = pd.to_numeric(df['From'], errors='coerce')
            df['To'] = pd.to_numeric(df['To'], errors='coerce')
            
            # Identify assay columns (numeric columns that aren't From/To/HoleID)
            assay_cols = [col for col in df.columns 
                         if col not in ['HoleID', 'From', 'To'] 
                         and df[col].dtype in ['float64', 'int64', 'float32', 'int32']]
            
            messages.append(f"Identified assay columns: {', '.join(assay_cols)}")
            
            self.assay_data = df
            messages.append(f"Successfully loaded {len(df)} assay records")
            return True, messages
            
        except Exception as e:
            return False, [f"Error loading file: {str(e)}"]
    
    def load_structure_file(self, file) -> Tuple[bool, List[str]]:
        """Load structure file (DXF, strings, polygons)"""
        messages = []
        try:
            if file.name.endswith('.dxf'):
                # Parse DXF file
                structure = self._parse_dxf(file)
                if structure:
                    self.structure_data = structure
                    messages.append(f"Successfully loaded DXF with {len(structure.get('polylines', []))} polylines")
                    return True, messages
                else:
                    return False, ["Failed to parse DXF file"]
            
            elif file.name.endswith('.csv'):
                # Load as CSV with X, Y, Z, Type columns
                df = pd.read_csv(file)
                df.columns = [self._standardize_column_name(col) for col in df.columns]
                
                self.structure_data = {
                    'type': 'csv',
                    'data': df,
                    'polylines': self._extract_polylines_from_csv(df)
                }
                messages.append(f"Successfully loaded {len(df)} structure points")
                return True, messages
            
            else:
                return False, ["Unsupported file format. Please use DXF or CSV."]
            
        except Exception as e:
            return False, [f"Error loading file: {str(e)}"]
    
    def _parse_dxf(self, file) -> Optional[Dict]:
        """Parse DXF file and extract polylines/polygons"""
        try:
            content = file.read().decode('utf-8', errors='ignore')
            
            polylines = []
            points = []
            current_polyline = []
            in_polyline = False
            in_vertex = False
            current_point = {}
            
            lines = content.split('\n')
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                
                if line == 'POLYLINE' or line == 'LWPOLYLINE':
                    in_polyline = True
                    current_polyline = []
                elif line == 'SEQEND' and in_polyline:
                    if current_polyline:
                        polylines.append(current_polyline)
                    in_polyline = False
                    current_polyline = []
                elif line == 'VERTEX':
                    in_vertex = True
                    current_point = {}
                elif in_vertex:
                    if line == '10':
                        i += 1
                        current_point['x'] = float(lines[i].strip())
                    elif line == '20':
                        i += 1
                        current_point['y'] = float(lines[i].strip())
                    elif line == '30':
                        i += 1
                        current_point['z'] = float(lines[i].strip())
                    elif line == '0':
                        if current_point:
                            current_polyline.append(current_point)
                            points.append(current_point)
                        in_vertex = False
                        current_point = {}
                        continue
                elif line == 'POINT':
                    # Handle standalone points
                    point = {}
                    j = i + 1
                    while j < len(lines) and lines[j].strip() != '0':
                        if lines[j].strip() == '10':
                            j += 1
                            point['x'] = float(lines[j].strip())
                        elif lines[j].strip() == '20':
                            j += 1
                            point['y'] = float(lines[j].strip())
                        elif lines[j].strip() == '30':
                            j += 1
                            point['z'] = float(lines[j].strip())
                        j += 1
                    if point:
                        points.append(point)
                    i = j - 1
                
                i += 1
            
            return {
                'type': 'dxf',
                'polylines': polylines,
                'points': points
            }
            
        except Exception as e:
            st.error(f"DXF parsing error: {str(e)}")
            return None
    
    def _extract_polylines_from_csv(self, df: pd.DataFrame) -> List[List[Dict]]:
        """Extract polylines from CSV structure data"""
        polylines = []
        
        if 'PolylineID' in df.columns or 'StringID' in df.columns:
            group_col = 'PolylineID' if 'PolylineID' in df.columns else 'StringID'
            for group_id in df[group_col].unique():
                group_df = df[df[group_col] == group_id]
                polyline = []
                for _, row in group_df.iterrows():
                    point = {'x': row.get('X', 0), 'y': row.get('Y', 0), 'z': row.get('Z', 0)}
                    polyline.append(point)
                polylines.append(polyline)
        
        return polylines
    
    def _standardize_column_name(self, col: str) -> str:
        """Standardize column names"""
        col = str(col).strip()
        
        # Common mappings
        mappings = {
            'hole_id': 'HoleID',
            'holeid': 'HoleID',
            'hole': 'HoleID',
            'bhid': 'HoleID',
            'drillhole': 'HoleID',
            'easting': 'X',
            'east': 'X',
            'northing': 'Y',
            'north': 'Y',
            'elevation': 'Z',
            'elev': 'Z',
            'rl': 'Z',
            'collar_z': 'Z',
            'from_depth': 'From',
            'from': 'From',
            'to_depth': 'To',
            'to': 'To',
            'lith': 'Lithology',
            'lithcode': 'Lithology',
            'rock_type': 'Lithology',
            'depth': 'Depth',
            'survey_depth': 'Depth',
            'inclination': 'Dip',
            'dip': 'Dip',
            'bearing': 'Azimuth',
            'azimuth': 'Azimuth',
            'azi': 'Azimuth'
        }
        
        col_lower = col.lower().replace(' ', '_')
        return mappings.get(col_lower, col)
    
    def _find_similar_column(self, target: str, columns: List[str]) -> Optional[str]:
        """Find a similar column name"""
        target_lower = target.lower()
        
        for col in columns:
            if target_lower in col.lower() or col.lower() in target_lower:
                return col
        
        return None
    
    def merge_data(self) -> Tuple[bool, List[str]]:
        """Merge all loaded data into a single dataframe"""
        messages = []
        
        if self.collar_data is None:
            return False, ["Collar data is required"]
        
        merged = self.collar_data.copy()
        
        # Merge lithology data
        if self.lithology_data is not None:
            try:
                merged = merged.merge(
                    self.lithology_data,
                    on='HoleID',
                    how='left'
                )
                messages.append("Merged lithology data")
            except Exception as e:
                messages.append(f"Warning: Could not merge lithology data: {str(e)}")
        
        # Merge survey data (take first survey per hole for simplicity)
        if self.survey_data is not None:
            try:
                survey_first = self.survey_data.groupby('HoleID').first().reset_index()
                merged = merged.merge(
                    survey_first[['HoleID', 'Dip', 'Azimuth']],
                    on='HoleID',
                    how='left'
                )
                messages.append("Merged survey data")
            except Exception as e:
                messages.append(f"Warning: Could not merge survey data: {str(e)}")
        
        # Merge assay data
        if self.assay_data is not None:
            try:
                # Get assay columns
                assay_cols = [col for col in self.assay_data.columns 
                             if col not in ['HoleID', 'From', 'To']]
                
                if assay_cols:
                    merged = merged.merge(
                        self.assay_data,
                        on=['HoleID', 'From', 'To'],
                        how='left'
                    )
                    messages.append(f"Merged assay data ({', '.join(assay_cols)})")
            except Exception as e:
                messages.append(f"Warning: Could not merge assay data: {str(e)}")
        
        # Calculate thickness if From and To exist
        if 'From' in merged.columns and 'To' in merged.columns:
            merged['Thickness'] = merged['To'] - merged['From']
        
        # Calculate roof and floor elevations
        if 'Z' in merged.columns and 'From' in merged.columns and 'To' in merged.columns:
            merged['Roof_Elevation'] = merged['Z'] - merged['From']
            merged['Floor_Elevation'] = merged['Z'] - merged['To']
        
        self.merged_data = merged
        messages.append(f"Final merged dataset: {len(merged)} records")
        
        return True, messages
    
    def get_data_summary(self) -> Dict:
        """Get summary statistics of loaded data"""
        summary = {
            'collar': None,
            'lithology': None,
            'survey': None,
            'assay': None,
            'structure': None,
            'merged': None
        }
        
        if self.collar_data is not None:
            summary['collar'] = {
                'records': len(self.collar_data),
                'holes': self.collar_data['HoleID'].nunique(),
                'x_range': (self.collar_data['X'].min(), self.collar_data['X'].max()),
                'y_range': (self.collar_data['Y'].min(), self.collar_data['Y'].max()),
                'z_range': (self.collar_data['Z'].min(), self.collar_data['Z'].max())
            }
        
        if self.lithology_data is not None:
            summary['lithology'] = {
                'records': len(self.lithology_data),
                'holes': self.lithology_data['HoleID'].nunique(),
                'lithologies': self.lithology_data['Lithology'].unique().tolist()
            }
        
        if self.survey_data is not None:
            summary['survey'] = {
                'records': len(self.survey_data),
                'holes': self.survey_data['HoleID'].nunique()
            }
        
        if self.assay_data is not None:
            assay_cols = [col for col in self.assay_data.columns 
                         if col not in ['HoleID', 'From', 'To']]
            summary['assay'] = {
                'records': len(self.assay_data),
                'holes': self.assay_data['HoleID'].nunique(),
                'assay_columns': assay_cols
            }
        
        if self.structure_data is not None:
            summary['structure'] = {
                'type': self.structure_data.get('type', 'unknown'),
                'polylines': len(self.structure_data.get('polylines', [])),
                'points': len(self.structure_data.get('points', []))
            }
        
        if self.merged_data is not None:
            summary['merged'] = {
                'records': len(self.merged_data),
                'columns': self.merged_data.columns.tolist()
            }
        
        return summary
    
    def generate_demo_data(self) -> None:
        """Generate demo data for testing"""
        np.random.seed(42)
        
        # Generate collar data
        n_holes = 25
        x_coords = np.random.uniform(1000, 2000, n_holes)
        y_coords = np.random.uniform(1000, 2000, n_holes)
        z_coords = np.random.uniform(100, 150, n_holes)
        
        self.collar_data = pd.DataFrame({
            'HoleID': [f'BH{i+1:03d}' for i in range(n_holes)],
            'X': x_coords,
            'Y': y_coords,
            'Z': z_coords
        })
        
        # Generate lithology data
        lithology_records = []
        seams = ['COAL_SEAM_1', 'COAL_SEAM_2', 'SHALE', 'SANDSTONE']
        
        for i in range(n_holes):
            hole_id = f'BH{i+1:03d}'
            depth = 0
            while depth < 80:
                lith = np.random.choice(seams, p=[0.3, 0.2, 0.3, 0.2])
                thickness = np.random.uniform(1, 8) if 'COAL' in lith else np.random.uniform(2, 15)
                lithology_records.append({
                    'HoleID': hole_id,
                    'From': depth,
                    'To': depth + thickness,
                    'Lithology': lith
                })
                depth += thickness
        
        self.lithology_data = pd.DataFrame(lithology_records)
        
        # Generate survey data (mostly vertical holes)
        survey_records = []
        for i in range(n_holes):
            hole_id = f'BH{i+1:03d}'
            survey_records.append({
                'HoleID': hole_id,
                'Depth': 0,
                'Dip': -90 + np.random.uniform(-5, 5),
                'Azimuth': np.random.uniform(0, 360)
            })
        
        self.survey_data = pd.DataFrame(survey_records)
        
        # Generate assay data (for coal seams)
        assay_records = []
        coal_lith = self.lithology_data[self.lithology_data['Lithology'].str.contains('COAL')]
        
        for _, row in coal_lith.iterrows():
            assay_records.append({
                'HoleID': row['HoleID'],
                'From': row['From'],
                'To': row['To'],
                'CV': np.random.uniform(20, 28),  # Calorific Value MJ/kg
                'Ash': np.random.uniform(10, 25),  # Ash %
                'VM': np.random.uniform(20, 35),   # Volatile Matter %
                'Moisture': np.random.uniform(2, 8),
                'Sulphur': np.random.uniform(0.3, 1.5)
            })
        
        self.assay_data = pd.DataFrame(assay_records)
        
        # Merge all data
        self.merge_data()


def render_data_upload_ui(data_manager: DataManager, is_beginner: bool = True):
    """Render the data upload interface"""
    
    st.markdown("### 📁 Data Files")
    
    if is_beginner:
        with st.expander("ℹ️ What files do I need?", expanded=False):
            st.markdown("""
            **Geological data is typically organized into separate files:**
            
            | File Type | Purpose | Required Columns |
            |-----------|---------|------------------|
            | **Collar** | Drillhole locations | HoleID, X, Y, Z |
            | **Lithology** | Rock types by depth | HoleID, From, To, Lithology |
            | **Survey** | Hole deviation | HoleID, Depth, Dip, Azimuth |
            | **Assay** | Quality/grade data | HoleID, From, To, + assay columns |
            | **Structure** | Boundaries, faults | DXF polylines or CSV points |
            
            **Why separate files?** This is industry standard practice that allows:
            - Different sampling intervals for different data types
            - Easier data management and updates
            - Quality control at each data level
            """)
    
    # File upload tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📍 Collar", "🪨 Lithology", "📐 Survey", "🧪 Assay", "📏 Structure"
    ])
    
    with tab1:
        st.markdown("**Collar File** - Drillhole collar locations")
        collar_file = st.file_uploader(
            "Upload collar file",
            type=['csv', 'xlsx', 'xls'],
            key='collar_upload',
            help="Required columns: HoleID, X, Y, Z"
        )
        if collar_file:
            success, messages = data_manager.load_collar_file(collar_file)
            for msg in messages:
                if 'Warning' in msg:
                    st.warning(msg)
                elif success:
                    st.success(msg)
                else:
                    st.error(msg)
    
    with tab2:
        st.markdown("**Lithology File** - Rock types and intervals")
        lith_file = st.file_uploader(
            "Upload lithology file",
            type=['csv', 'xlsx', 'xls'],
            key='lith_upload',
            help="Required columns: HoleID, From, To, Lithology"
        )
        if lith_file:
            success, messages = data_manager.load_lithology_file(lith_file)
            for msg in messages:
                if 'Warning' in msg:
                    st.warning(msg)
                elif success:
                    st.success(msg)
                else:
                    st.error(msg)
    
    with tab3:
        st.markdown("**Survey File** - Hole deviation data")
        survey_file = st.file_uploader(
            "Upload survey file",
            type=['csv', 'xlsx', 'xls'],
            key='survey_upload',
            help="Required columns: HoleID, Depth, Dip, Azimuth"
        )
        if survey_file:
            success, messages = data_manager.load_survey_file(survey_file)
            for msg in messages:
                if 'Warning' in msg:
                    st.warning(msg)
                elif success:
                    st.success(msg)
                else:
                    st.error(msg)
    
    with tab4:
        st.markdown("**Assay File** - Quality/grade data")
        assay_file = st.file_uploader(
            "Upload assay file",
            type=['csv', 'xlsx', 'xls'],
            key='assay_upload',
            help="Required columns: HoleID, From, To, + assay columns"
        )
        if assay_file:
            success, messages = data_manager.load_assay_file(assay_file)
            for msg in messages:
                if 'Warning' in msg:
                    st.warning(msg)
                elif success:
                    st.success(msg)
                else:
                    st.error(msg)
    
    with tab5:
        st.markdown("**Structure File** - Boundaries, strings, polygons")
        structure_file = st.file_uploader(
            "Upload structure file",
            type=['dxf', 'csv'],
            key='structure_upload',
            help="DXF file with polylines or CSV with X, Y, Z, PolylineID"
        )
        if structure_file:
            success, messages = data_manager.load_structure_file(structure_file)
            for msg in messages:
                if 'Warning' in msg:
                    st.warning(msg)
                elif success:
                    st.success(msg)
                else:
                    st.error(msg)
    
    # Demo data option
    st.markdown("---")
    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("📊 Load Demo Data", use_container_width=True):
            data_manager.generate_demo_data()
            st.success("Demo data loaded successfully!")
            st.rerun()
    
    with col2:
        if st.button("🔄 Merge All Data", use_container_width=True):
            if data_manager.collar_data is not None:
                success, messages = data_manager.merge_data()
                for msg in messages:
                    st.info(msg)
            else:
                st.warning("Please load at least the collar file first")
    
    # Data summary
    if data_manager.collar_data is not None:
        st.markdown("### 📊 Data Summary")
        summary = data_manager.get_data_summary()
        
        cols = st.columns(5)
        
        with cols[0]:
            if summary['collar']:
                st.metric("Collars", summary['collar']['records'])
            else:
                st.metric("Collars", "—")
        
        with cols[1]:
            if summary['lithology']:
                st.metric("Lithology", summary['lithology']['records'])
            else:
                st.metric("Lithology", "—")
        
        with cols[2]:
            if summary['survey']:
                st.metric("Survey", summary['survey']['records'])
            else:
                st.metric("Survey", "—")
        
        with cols[3]:
            if summary['assay']:
                st.metric("Assay", summary['assay']['records'])
            else:
                st.metric("Assay", "—")
        
        with cols[4]:
            if summary['structure']:
                st.metric("Structure", f"{summary['structure']['polylines']} lines")
            else:
                st.metric("Structure", "—")
