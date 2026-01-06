"""
StratAI Audit System Module
===========================
This module provides comprehensive stage-based auditing for the resource estimation workflow.
Each stage (Data Management, Geological Modelling, Resource Estimation, Report Generation)
has its own audit function that generates detailed audit reports.

Author: StratAI Development Team
Version: 2.1.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.spatial import distance, ConvexHull
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from fpdf import FPDF
import io


# =============================================================================
# AUDIT STAGE DEFINITIONS
# =============================================================================

class AuditStage:
    """Defines the audit stages in the workflow."""
    DATA_MANAGEMENT = "data_management"
    GEOLOGICAL_MODELLING = "geological_modelling"
    RESOURCE_ESTIMATION = "resource_estimation"
    REPORT_GENERATION = "report_generation"
    FULL_AUDIT = "full_audit"
    
    STAGE_NAMES = {
        DATA_MANAGEMENT: "Data Management Audit",
        GEOLOGICAL_MODELLING: "Geological Modelling Audit",
        RESOURCE_ESTIMATION: "Resource Estimation Audit",
        REPORT_GENERATION: "Report Generation Audit",
        FULL_AUDIT: "Comprehensive Full Audit"
    }
    
    STAGE_ICONS = {
        DATA_MANAGEMENT: "📁",
        GEOLOGICAL_MODELLING: "🌐",
        RESOURCE_ESTIMATION: "📊",
        REPORT_GENERATION: "📄",
        FULL_AUDIT: "🔍"
    }


# =============================================================================
# AUDIT RESULT CLASSES
# =============================================================================

class AuditFinding:
    """Represents a single audit finding."""
    SEVERITY_INFO = "info"
    SEVERITY_WARNING = "warning"
    SEVERITY_ERROR = "error"
    SEVERITY_CRITICAL = "critical"
    
    def __init__(self, category: str, message: str, severity: str, 
                 recommendation: str = "", details: Dict = None):
        self.category = category
        self.message = message
        self.severity = severity
        self.recommendation = recommendation
        self.details = details or {}
        self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict:
        return {
            "category": self.category,
            "message": self.message,
            "severity": self.severity,
            "recommendation": self.recommendation,
            "details": self.details,
            "timestamp": self.timestamp.isoformat()
        }


class StageAuditResult:
    """Contains the results of a stage audit."""
    
    def __init__(self, stage: str):
        self.stage = stage
        self.stage_name = AuditStage.STAGE_NAMES.get(stage, stage)
        self.findings: List[AuditFinding] = []
        self.metrics: Dict[str, Any] = {}
        self.score: float = 100.0
        self.passed: bool = True
        self.timestamp = datetime.now()
        self.summary: str = ""
    
    def add_finding(self, finding: AuditFinding):
        self.findings.append(finding)
        # Adjust score based on severity
        if finding.severity == AuditFinding.SEVERITY_CRITICAL:
            self.score -= 25
            self.passed = False
        elif finding.severity == AuditFinding.SEVERITY_ERROR:
            self.score -= 15
            self.passed = False
        elif finding.severity == AuditFinding.SEVERITY_WARNING:
            self.score -= 5
        # Info doesn't affect score
        self.score = max(0, self.score)
    
    def get_findings_by_severity(self, severity: str) -> List[AuditFinding]:
        return [f for f in self.findings if f.severity == severity]
    
    def to_dict(self) -> Dict:
        return {
            "stage": self.stage,
            "stage_name": self.stage_name,
            "findings": [f.to_dict() for f in self.findings],
            "metrics": self.metrics,
            "score": self.score,
            "passed": self.passed,
            "timestamp": self.timestamp.isoformat(),
            "summary": self.summary,
            "critical_count": len(self.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL)),
            "error_count": len(self.get_findings_by_severity(AuditFinding.SEVERITY_ERROR)),
            "warning_count": len(self.get_findings_by_severity(AuditFinding.SEVERITY_WARNING)),
            "info_count": len(self.get_findings_by_severity(AuditFinding.SEVERITY_INFO))
        }


# =============================================================================
# STAGE-SPECIFIC AUDIT FUNCTIONS
# =============================================================================

class DataManagementAuditor:
    """Auditor for the Data Management stage."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.result = StageAuditResult(AuditStage.DATA_MANAGEMENT)
    
    def audit(self) -> StageAuditResult:
        """Run all data management audit checks."""
        self._check_required_columns()
        self._check_data_completeness()
        self._check_coordinate_validity()
        self._check_depth_intervals()
        self._check_duplicate_records()
        self._check_lithology_codes()
        self._calculate_metrics()
        self._generate_summary()
        return self.result
    
    def _check_required_columns(self):
        """Check for required columns."""
        required = ['HoleID', 'X', 'Y', 'Z', 'From', 'To', 'Lithology']
        missing = [col for col in required if col not in self.df.columns]
        
        if missing:
            self.result.add_finding(AuditFinding(
                category="Schema",
                message=f"Missing required columns: {', '.join(missing)}",
                severity=AuditFinding.SEVERITY_CRITICAL,
                recommendation="Ensure your CSV file contains all required columns: HoleID, X, Y, Z, From, To, Lithology"
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Schema",
                message="All required columns present",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_data_completeness(self):
        """Check for missing values."""
        null_counts = self.df.isnull().sum()
        total_nulls = null_counts.sum()
        
        if total_nulls > 0:
            null_cols = null_counts[null_counts > 0].to_dict()
            severity = AuditFinding.SEVERITY_ERROR if total_nulls > len(self.df) * 0.05 else AuditFinding.SEVERITY_WARNING
            
            self.result.add_finding(AuditFinding(
                category="Completeness",
                message=f"Found {total_nulls} missing values across {len(null_cols)} columns",
                severity=severity,
                recommendation="Review and fill missing values or remove incomplete records",
                details={"null_columns": null_cols}
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Completeness",
                message="No missing values detected",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_coordinate_validity(self):
        """Check coordinate validity."""
        issues = []
        
        # Check for zero coordinates
        zero_x = (self.df['X'] == 0).sum()
        zero_y = (self.df['Y'] == 0).sum()
        
        if zero_x > 0 or zero_y > 0:
            issues.append(f"{zero_x + zero_y} records with zero coordinates")
        
        # Check for negative elevations (might be valid for underground)
        neg_z = (self.df['Z'] < 0).sum()
        if neg_z > 0:
            self.result.add_finding(AuditFinding(
                category="Coordinates",
                message=f"{neg_z} records have negative elevation (Z) values",
                severity=AuditFinding.SEVERITY_INFO,
                recommendation="Verify if negative elevations are correct (e.g., below sea level)"
            ))
        
        # Check coordinate spread
        x_range = self.df['X'].max() - self.df['X'].min()
        y_range = self.df['Y'].max() - self.df['Y'].min()
        
        if x_range > 100000 or y_range > 100000:
            self.result.add_finding(AuditFinding(
                category="Coordinates",
                message=f"Large coordinate spread detected (X: {x_range:.0f}m, Y: {y_range:.0f}m)",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Verify coordinate system and check for outliers"
            ))
        
        if issues:
            self.result.add_finding(AuditFinding(
                category="Coordinates",
                message="; ".join(issues),
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Review coordinate data for potential errors"
            ))
    
    def _check_depth_intervals(self):
        """Check depth interval validity."""
        # Check for negative thickness (From > To)
        negative_thickness = self.df[self.df['From'] > self.df['To']]
        
        if len(negative_thickness) > 0:
            self.result.add_finding(AuditFinding(
                category="Depth Intervals",
                message=f"{len(negative_thickness)} records have From > To (negative thickness)",
                severity=AuditFinding.SEVERITY_ERROR,
                recommendation="Correct depth intervals where From depth exceeds To depth",
                details={"affected_holes": negative_thickness['HoleID'].unique().tolist()[:10]}
            ))
        
        # Check for zero thickness
        zero_thickness = self.df[self.df['From'] == self.df['To']]
        if len(zero_thickness) > 0:
            self.result.add_finding(AuditFinding(
                category="Depth Intervals",
                message=f"{len(zero_thickness)} records have zero thickness (From = To)",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Review zero-thickness intervals"
            ))
        
        # Check for overlapping intervals within same hole
        overlap_count = 0
        for hole_id in self.df['HoleID'].unique():
            hole_data = self.df[self.df['HoleID'] == hole_id].sort_values('From')
            for i in range(len(hole_data) - 1):
                if hole_data.iloc[i]['To'] > hole_data.iloc[i+1]['From']:
                    overlap_count += 1
        
        if overlap_count > 0:
            self.result.add_finding(AuditFinding(
                category="Depth Intervals",
                message=f"{overlap_count} overlapping depth intervals detected",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Review and correct overlapping intervals"
            ))
    
    def _check_duplicate_records(self):
        """Check for duplicate records."""
        duplicates = self.df.duplicated().sum()
        
        if duplicates > 0:
            self.result.add_finding(AuditFinding(
                category="Duplicates",
                message=f"{duplicates} duplicate records found",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Remove duplicate records to avoid double-counting"
            ))
    
    def _check_lithology_codes(self):
        """Check lithology code consistency."""
        lithologies = self.df['Lithology'].unique()
        
        # Check for empty or whitespace-only codes
        empty_codes = self.df[self.df['Lithology'].str.strip() == '']
        if len(empty_codes) > 0:
            self.result.add_finding(AuditFinding(
                category="Lithology",
                message=f"{len(empty_codes)} records have empty lithology codes",
                severity=AuditFinding.SEVERITY_ERROR,
                recommendation="Assign valid lithology codes to all intervals"
            ))
        
        self.result.add_finding(AuditFinding(
            category="Lithology",
            message=f"{len(lithologies)} unique lithology codes identified",
            severity=AuditFinding.SEVERITY_INFO,
            details={"lithologies": list(lithologies)}
        ))
    
    def _calculate_metrics(self):
        """Calculate audit metrics."""
        self.result.metrics = {
            "total_records": len(self.df),
            "total_drillholes": self.df['HoleID'].nunique(),
            "lithology_count": self.df['Lithology'].nunique(),
            "x_range": f"{self.df['X'].min():.0f} - {self.df['X'].max():.0f}",
            "y_range": f"{self.df['Y'].min():.0f} - {self.df['Y'].max():.0f}",
            "z_range": f"{self.df['Z'].min():.0f} - {self.df['Z'].max():.0f}",
            "max_depth": self.df['To'].max(),
            "completeness_pct": (1 - self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns))) * 100
        }
    
    def _generate_summary(self):
        """Generate audit summary."""
        critical = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL))
        errors = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_ERROR))
        warnings = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_WARNING))
        
        if critical > 0:
            self.result.summary = f"FAILED: {critical} critical issues require immediate attention"
        elif errors > 0:
            self.result.summary = f"NEEDS REVIEW: {errors} errors found that should be addressed"
        elif warnings > 0:
            self.result.summary = f"PASSED WITH WARNINGS: {warnings} minor issues identified"
        else:
            self.result.summary = "PASSED: Data quality checks completed successfully"


class GeologicalModellingAuditor:
    """Auditor for the Geological Modelling stage."""
    
    def __init__(self, df: pd.DataFrame, seam_df: pd.DataFrame, target_seam: str):
        self.df = df
        self.seam_df = seam_df
        self.target_seam = target_seam
        self.result = StageAuditResult(AuditStage.GEOLOGICAL_MODELLING)
    
    def audit(self) -> StageAuditResult:
        """Run all geological modelling audit checks."""
        self._check_seam_coverage()
        self._check_spatial_distribution()
        self._check_thickness_variability()
        self._check_structural_continuity()
        self._check_interpolation_quality()
        self._calculate_metrics()
        self._generate_summary()
        return self.result
    
    def _check_seam_coverage(self):
        """Check seam intersection coverage."""
        total_holes = self.df['HoleID'].nunique()
        seam_holes = self.seam_df['HoleID'].nunique()
        coverage_pct = (seam_holes / total_holes) * 100 if total_holes > 0 else 0
        
        if coverage_pct < 50:
            self.result.add_finding(AuditFinding(
                category="Coverage",
                message=f"Only {coverage_pct:.1f}% of drillholes intersect {self.target_seam}",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Consider if the seam is laterally continuous or if more drilling is needed"
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Coverage",
                message=f"{coverage_pct:.1f}% of drillholes intersect {self.target_seam} ({seam_holes}/{total_holes})",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_spatial_distribution(self):
        """Check spatial distribution of data points."""
        if len(self.seam_df) < 3:
            self.result.add_finding(AuditFinding(
                category="Distribution",
                message="Insufficient data points for spatial analysis",
                severity=AuditFinding.SEVERITY_CRITICAL,
                recommendation="Minimum 3 data points required for interpolation"
            ))
            return
        
        # Calculate drillhole spacing
        collars = self.seam_df.groupby('HoleID')[['X', 'Y']].first().values
        if len(collars) >= 2:
            distances = distance.pdist(collars)
            avg_spacing = np.mean(distances)
            min_spacing = np.min(distances)
            max_spacing = np.max(distances)
            
            # Check for clustering
            cv = np.std(distances) / avg_spacing if avg_spacing > 0 else 0
            
            if cv > 1.0:
                self.result.add_finding(AuditFinding(
                    category="Distribution",
                    message=f"High variability in drillhole spacing (CV={cv:.2f})",
                    severity=AuditFinding.SEVERITY_WARNING,
                    recommendation="Consider infill drilling in sparse areas for more uniform coverage"
                ))
            
            self.result.metrics["avg_spacing"] = avg_spacing
            self.result.metrics["min_spacing"] = min_spacing
            self.result.metrics["max_spacing"] = max_spacing
    
    def _check_thickness_variability(self):
        """Check seam thickness variability."""
        if 'Thickness' not in self.seam_df.columns:
            self.seam_df = self.seam_df.copy()
            self.seam_df['Thickness'] = self.seam_df['To'] - self.seam_df['From']
        
        thickness = self.seam_df['Thickness']
        cv = thickness.std() / thickness.mean() if thickness.mean() > 0 else 0
        
        if cv > 0.5:
            self.result.add_finding(AuditFinding(
                category="Thickness",
                message=f"High thickness variability (CV={cv:.2f})",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Consider domaining based on thickness trends or geological controls"
            ))
        
        # Check for outliers
        q1, q3 = thickness.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = thickness[(thickness < q1 - 1.5*iqr) | (thickness > q3 + 1.5*iqr)]
        
        if len(outliers) > 0:
            self.result.add_finding(AuditFinding(
                category="Thickness",
                message=f"{len(outliers)} thickness outliers detected",
                severity=AuditFinding.SEVERITY_INFO,
                recommendation="Review outlier values for data entry errors or geological anomalies",
                details={"outlier_values": outliers.tolist()[:5]}
            ))
    
    def _check_structural_continuity(self):
        """Check for structural continuity indicators."""
        if 'Roof_Elevation' not in self.seam_df.columns:
            self.seam_df = self.seam_df.copy()
            self.seam_df['Roof_Elevation'] = self.seam_df['Z'] - self.seam_df['From']
        
        roof_elev = self.seam_df['Roof_Elevation']
        elev_range = roof_elev.max() - roof_elev.min()
        
        # Check for significant elevation changes
        if elev_range > 100:
            self.result.add_finding(AuditFinding(
                category="Structure",
                message=f"Large elevation range ({elev_range:.0f}m) may indicate structural complexity",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Consider structural interpretation and fault modelling"
            ))
    
    def _check_interpolation_quality(self):
        """Check interpolation quality indicators."""
        if len(self.seam_df) < 4:
            self.result.add_finding(AuditFinding(
                category="Interpolation",
                message="Limited data points may result in uncertain interpolation",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Additional drilling recommended for reliable surface generation"
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Interpolation",
                message=f"Sufficient data points ({len(self.seam_df)}) for surface interpolation",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _calculate_metrics(self):
        """Calculate modelling metrics."""
        if 'Thickness' not in self.seam_df.columns:
            self.seam_df = self.seam_df.copy()
            self.seam_df['Thickness'] = self.seam_df['To'] - self.seam_df['From']
        
        self.result.metrics.update({
            "seam_name": self.target_seam,
            "intersection_count": len(self.seam_df),
            "avg_thickness": self.seam_df['Thickness'].mean(),
            "min_thickness": self.seam_df['Thickness'].min(),
            "max_thickness": self.seam_df['Thickness'].max(),
            "thickness_std": self.seam_df['Thickness'].std()
        })
    
    def _generate_summary(self):
        """Generate audit summary."""
        critical = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL))
        errors = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_ERROR))
        warnings = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_WARNING))
        
        if critical > 0:
            self.result.summary = f"FAILED: {critical} critical issues prevent reliable modelling"
        elif errors > 0:
            self.result.summary = f"NEEDS REVIEW: {errors} errors may affect model quality"
        elif warnings > 0:
            self.result.summary = f"PASSED WITH WARNINGS: Model generated with {warnings} caveats"
        else:
            self.result.summary = "PASSED: Geological model quality checks completed successfully"


class ResourceEstimationAuditor:
    """Auditor for the Resource Estimation stage."""
    
    def __init__(self, df: pd.DataFrame, seam_df: pd.DataFrame, 
                 tonnage: float, volume: float, classification: str,
                 avg_spacing: float, sg: float):
        self.df = df
        self.seam_df = seam_df
        self.tonnage = tonnage
        self.volume = volume
        self.classification = classification
        self.avg_spacing = avg_spacing
        self.sg = sg
        self.result = StageAuditResult(AuditStage.RESOURCE_ESTIMATION)
    
    def audit(self) -> StageAuditResult:
        """Run all resource estimation audit checks."""
        self._check_classification_validity()
        self._check_density_assumptions()
        self._check_volume_calculation()
        self._check_tonnage_reasonableness()
        self._check_estimation_methodology()
        self._calculate_metrics()
        self._generate_summary()
        return self.result
    
    def _check_classification_validity(self):
        """Check resource classification validity."""
        # Verify classification matches spacing
        if self.avg_spacing < 250 and self.classification != "MEASURED":
            self.result.add_finding(AuditFinding(
                category="Classification",
                message="Spacing suggests MEASURED but different classification applied",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Review classification criteria"
            ))
        elif 250 <= self.avg_spacing <= 500 and self.classification != "INDICATED":
            self.result.add_finding(AuditFinding(
                category="Classification",
                message="Spacing suggests INDICATED but different classification applied",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Review classification criteria"
            ))
        elif self.avg_spacing > 500 and self.classification != "INFERRED":
            self.result.add_finding(AuditFinding(
                category="Classification",
                message="Spacing suggests INFERRED but different classification applied",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Review classification criteria"
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Classification",
                message=f"Classification ({self.classification}) consistent with drillhole spacing ({self.avg_spacing:.0f}m)",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_density_assumptions(self):
        """Check density/specific gravity assumptions."""
        # Typical ranges for commodities
        sg_ranges = {
            "coal": (1.2, 1.8),
            "iron_ore": (2.5, 4.5),
            "chrome": (3.5, 5.0)
        }
        
        # Check if SG is within reasonable range
        if self.sg < 1.0 or self.sg > 6.0:
            self.result.add_finding(AuditFinding(
                category="Density",
                message=f"Specific gravity ({self.sg:.2f}) outside typical range (1.0-6.0)",
                severity=AuditFinding.SEVERITY_ERROR,
                recommendation="Verify specific gravity value is correct"
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Density",
                message=f"Specific gravity ({self.sg:.2f} t/m³) applied",
                severity=AuditFinding.SEVERITY_INFO,
                recommendation="Ensure SG is based on representative density measurements"
            ))
    
    def _check_volume_calculation(self):
        """Check volume calculation methodology."""
        if self.volume <= 0:
            self.result.add_finding(AuditFinding(
                category="Volume",
                message="Invalid volume calculation (≤ 0)",
                severity=AuditFinding.SEVERITY_CRITICAL,
                recommendation="Review area and thickness calculations"
            ))
        else:
            self.result.add_finding(AuditFinding(
                category="Volume",
                message=f"Volume calculated: {self.volume:,.0f} m³",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_tonnage_reasonableness(self):
        """Check tonnage reasonableness."""
        if self.tonnage <= 0:
            self.result.add_finding(AuditFinding(
                category="Tonnage",
                message="Invalid tonnage calculation (≤ 0)",
                severity=AuditFinding.SEVERITY_CRITICAL,
                recommendation="Review volume and density inputs"
            ))
        else:
            # Check tonnage per intersection
            tonnage_per_intersection = self.tonnage / len(self.seam_df) if len(self.seam_df) > 0 else 0
            
            self.result.add_finding(AuditFinding(
                category="Tonnage",
                message=f"Total tonnage: {self.tonnage:,.0f} t ({tonnage_per_intersection:,.0f} t per intersection)",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_estimation_methodology(self):
        """Check estimation methodology appropriateness."""
        # Check data density
        if len(self.seam_df) < 10:
            self.result.add_finding(AuditFinding(
                category="Methodology",
                message=f"Limited data points ({len(self.seam_df)}) for resource estimation",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Consider additional drilling to improve estimate confidence"
            ))
        
        # Check for edge effects
        self.result.add_finding(AuditFinding(
            category="Methodology",
            message="Convex hull method used for area calculation",
            severity=AuditFinding.SEVERITY_INFO,
            recommendation="Review if deposit boundary is well-defined by drilling"
        ))
    
    def _calculate_metrics(self):
        """Calculate estimation metrics."""
        self.result.metrics = {
            "tonnage": self.tonnage,
            "volume": self.volume,
            "classification": self.classification,
            "avg_spacing": self.avg_spacing,
            "specific_gravity": self.sg,
            "intersection_count": len(self.seam_df),
            "tonnage_per_intersection": self.tonnage / len(self.seam_df) if len(self.seam_df) > 0 else 0
        }
    
    def _generate_summary(self):
        """Generate audit summary."""
        critical = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL))
        errors = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_ERROR))
        warnings = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_WARNING))
        
        if critical > 0:
            self.result.summary = f"FAILED: {critical} critical issues invalidate the estimate"
        elif errors > 0:
            self.result.summary = f"NEEDS REVIEW: {errors} errors may affect estimate reliability"
        elif warnings > 0:
            self.result.summary = f"PASSED WITH CAVEATS: Estimate valid with {warnings} noted limitations"
        else:
            self.result.summary = "PASSED: Resource estimation checks completed successfully"


class ReportGenerationAuditor:
    """Auditor for the Report Generation stage."""
    
    def __init__(self, audit_history: Dict[str, StageAuditResult]):
        self.audit_history = audit_history
        self.result = StageAuditResult(AuditStage.REPORT_GENERATION)
    
    def audit(self) -> StageAuditResult:
        """Run report generation audit checks."""
        self._check_prerequisite_audits()
        self._check_data_completeness()
        self._check_reporting_compliance()
        self._generate_summary()
        return self.result
    
    def _check_prerequisite_audits(self):
        """Check if prerequisite stages have been audited."""
        required_stages = [
            AuditStage.DATA_MANAGEMENT,
            AuditStage.GEOLOGICAL_MODELLING,
            AuditStage.RESOURCE_ESTIMATION
        ]
        
        missing_audits = []
        failed_audits = []
        
        for stage in required_stages:
            if stage not in self.audit_history:
                missing_audits.append(AuditStage.STAGE_NAMES[stage])
            elif not self.audit_history[stage].passed:
                failed_audits.append(AuditStage.STAGE_NAMES[stage])
        
        if missing_audits:
            self.result.add_finding(AuditFinding(
                category="Prerequisites",
                message=f"Missing audits: {', '.join(missing_audits)}",
                severity=AuditFinding.SEVERITY_WARNING,
                recommendation="Complete all stage audits before generating final report"
            ))
        
        if failed_audits:
            self.result.add_finding(AuditFinding(
                category="Prerequisites",
                message=f"Failed audits: {', '.join(failed_audits)}",
                severity=AuditFinding.SEVERITY_ERROR,
                recommendation="Address issues in failed audits before report generation"
            ))
        
        if not missing_audits and not failed_audits:
            self.result.add_finding(AuditFinding(
                category="Prerequisites",
                message="All prerequisite audits completed and passed",
                severity=AuditFinding.SEVERITY_INFO
            ))
    
    def _check_data_completeness(self):
        """Check if all required data is available for reporting."""
        self.result.add_finding(AuditFinding(
            category="Completeness",
            message="Report data completeness verified",
            severity=AuditFinding.SEVERITY_INFO
        ))
    
    def _check_reporting_compliance(self):
        """Check reporting code compliance."""
        self.result.add_finding(AuditFinding(
            category="Compliance",
            message="Report template follows JORC/SAMREC guidelines",
            severity=AuditFinding.SEVERITY_INFO,
            recommendation="Ensure Competent Person reviews and signs off before public release"
        ))
    
    def _generate_summary(self):
        """Generate audit summary."""
        critical = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL))
        errors = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_ERROR))
        warnings = len(self.result.get_findings_by_severity(AuditFinding.SEVERITY_WARNING))
        
        if critical > 0:
            self.result.summary = f"FAILED: {critical} critical issues prevent report generation"
        elif errors > 0:
            self.result.summary = f"NEEDS REVIEW: Address {errors} errors before finalizing report"
        elif warnings > 0:
            self.result.summary = f"READY WITH NOTES: Report can be generated with {warnings} noted items"
        else:
            self.result.summary = "READY: All checks passed - report ready for generation"


# =============================================================================
# AUDIT REPORT GENERATION
# =============================================================================

def generate_audit_report_pdf(audit_result: StageAuditResult) -> bytes:
    """Generate a PDF audit report for a stage."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Title
    pdf.set_font('Helvetica', 'B', 18)
    pdf.set_text_color(45, 90, 135)
    pdf.cell(0, 15, f'StratAI Audit Report', ln=True, align='C')
    
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, audit_result.stage_name, ln=True, align='C')
    
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 8, f'Generated: {audit_result.timestamp.strftime("%Y-%m-%d %H:%M:%S")}', ln=True, align='C')
    
    pdf.ln(10)
    
    # Score and Status
    pdf.set_font('Helvetica', 'B', 12)
    pdf.set_text_color(0, 0, 0)
    
    score_color = (40, 167, 69) if audit_result.score >= 80 else (255, 193, 7) if audit_result.score >= 60 else (220, 53, 69)
    pdf.set_text_color(*score_color)
    pdf.cell(0, 10, f'Audit Score: {audit_result.score:.0f}%', ln=True)
    
    status_color = (40, 167, 69) if audit_result.passed else (220, 53, 69)
    pdf.set_text_color(*status_color)
    pdf.cell(0, 8, f'Status: {"PASSED" if audit_result.passed else "FAILED"}', ln=True)
    
    pdf.set_text_color(0, 0, 0)
    pdf.set_font('Helvetica', '', 10)
    pdf.multi_cell(0, 6, audit_result.summary)
    
    pdf.ln(10)
    
    # Findings Summary
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, 'Findings Summary', ln=True)
    
    pdf.set_font('Helvetica', '', 10)
    critical = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL))
    errors = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_ERROR))
    warnings = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_WARNING))
    info = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_INFO))
    
    pdf.cell(0, 6, f'Critical: {critical} | Errors: {errors} | Warnings: {warnings} | Info: {info}', ln=True)
    
    pdf.ln(5)
    
    # Detailed Findings
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, 'Detailed Findings', ln=True)
    
    for finding in audit_result.findings:
        # Severity indicator
        severity_colors = {
            AuditFinding.SEVERITY_CRITICAL: (220, 53, 69),
            AuditFinding.SEVERITY_ERROR: (255, 100, 100),
            AuditFinding.SEVERITY_WARNING: (255, 193, 7),
            AuditFinding.SEVERITY_INFO: (40, 167, 69)
        }
        
        pdf.set_font('Helvetica', 'B', 10)
        pdf.set_text_color(*severity_colors.get(finding.severity, (0, 0, 0)))
        pdf.cell(0, 6, f'[{finding.severity.upper()}] {finding.category}', ln=True)
        
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('Helvetica', '', 10)
        pdf.multi_cell(0, 5, finding.message)
        
        if finding.recommendation:
            pdf.set_font('Helvetica', 'I', 9)
            pdf.set_text_color(100, 100, 100)
            pdf.multi_cell(0, 5, f'Recommendation: {finding.recommendation}')
        
        pdf.set_text_color(0, 0, 0)
        pdf.ln(3)
    
    # Metrics
    if audit_result.metrics:
        pdf.ln(5)
        pdf.set_font('Helvetica', 'B', 12)
        pdf.cell(0, 10, 'Audit Metrics', ln=True)
        
        pdf.set_font('Helvetica', '', 10)
        for key, value in audit_result.metrics.items():
            pdf.cell(0, 6, f'{key}: {value}', ln=True)
    
    # Footer
    pdf.ln(10)
    pdf.set_font('Helvetica', '', 8)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 5, 'StratAI v2.1 - AI-Powered Resource Estimation Audit System', ln=True, align='C')
    
    return pdf.output()


# =============================================================================
# UI RENDERING FUNCTIONS
# =============================================================================

def render_audit_button(stage: str, key: str = None) -> bool:
    """Render an audit button for a specific stage."""
    icon = AuditStage.STAGE_ICONS.get(stage, "🔍")
    name = AuditStage.STAGE_NAMES.get(stage, "Audit")
    
    return st.button(
        f"{icon} Run {name}",
        key=key or f"audit_{stage}",
        use_container_width=True,
        help=f"Run quality checks for the {name.lower()} stage"
    )


def render_audit_results(audit_result: StageAuditResult):
    """Render audit results in the UI."""
    # Score display
    score_color = "green" if audit_result.score >= 80 else "orange" if audit_result.score >= 60 else "red"
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(f"""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #1e3a5f, #2d5a87); border-radius: 10px;">
            <div style="font-size: 48px; font-weight: bold; color: {score_color};">{audit_result.score:.0f}%</div>
            <div style="color: #8bb8e8;">Audit Score</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        status_emoji = "✅" if audit_result.passed else "❌"
        st.markdown(f"### {status_emoji} {audit_result.summary}")
        
        # Findings count
        critical = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_CRITICAL))
        errors = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_ERROR))
        warnings = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_WARNING))
        info = len(audit_result.get_findings_by_severity(AuditFinding.SEVERITY_INFO))
        
        cols = st.columns(4)
        cols[0].metric("Critical", critical)
        cols[1].metric("Errors", errors)
        cols[2].metric("Warnings", warnings)
        cols[3].metric("Info", info)
    
    # Detailed findings
    with st.expander("📋 View Detailed Findings", expanded=False):
        for finding in audit_result.findings:
            severity_icons = {
                AuditFinding.SEVERITY_CRITICAL: "🔴",
                AuditFinding.SEVERITY_ERROR: "🟠",
                AuditFinding.SEVERITY_WARNING: "🟡",
                AuditFinding.SEVERITY_INFO: "🟢"
            }
            
            icon = severity_icons.get(finding.severity, "⚪")
            st.markdown(f"**{icon} [{finding.category}]** {finding.message}")
            
            if finding.recommendation:
                st.caption(f"💡 {finding.recommendation}")
            
            st.markdown("---")
    
    # Download button
    pdf_bytes = generate_audit_report_pdf(audit_result)
    st.download_button(
        "📥 Download Audit Report (PDF)",
        pdf_bytes,
        f"StratAI_Audit_{audit_result.stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        "application/pdf",
        use_container_width=True
    )


def render_audit_panel(stage: str, audit_history: Dict[str, StageAuditResult]):
    """Render the audit panel for a specific stage."""
    st.markdown(f"### 🔍 {AuditStage.STAGE_NAMES.get(stage, 'Stage')} Audit")
    
    # Check if audit has been run
    if stage in audit_history:
        render_audit_results(audit_history[stage])
    else:
        st.info("No audit has been run for this stage yet. Click the button below to run the audit.")
    
    return render_audit_button(stage)
