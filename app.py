import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import datetime
import hashlib
import json
import base64
from io import BytesIO
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# PDF Generation Imports
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.pdfgen import canvas
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Sarcopenia Risk Index - 3D Clinical Suite",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
st.markdown("""
<style>
    /* Medical theme with 3D effects */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1a2a3a, #2c3e50, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 2rem;
        margin-bottom: 1rem;
        border-bottom: 4px solid #3498db;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.2);
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { text-shadow: 0 0 10px #3498db; }
        to { text-shadow: 0 0 20px #2c3e50; }
    }
    
    .clinical-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 20px 40px rgba(0,0,0,0.2);
        margin-bottom: 1.5rem;
        border-left: 6px solid #3498db;
        transition: transform 0.3s;
    }
    
    .clinical-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 30px 60px rgba(0,0,0,0.3);
    }
    
    .metric-3d {
        background: linear-gradient(145deg, #ffffff, #f0f0f0);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 10px 10px 20px #d9d9d9, -10px -10px 20px #ffffff;
        text-align: center;
        margin: 1rem;
    }
    
    .risk-box {
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-weight: 700;
        font-size: 1.5rem;
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fff3cd, #ffecb3);
        border-left: 6px solid #856404;
        color: #856404;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 5px 5px 15px rgba(0,0,0,0.1);
    }
    
    .info-box {
        background: linear-gradient(135deg, #d1ecf1, #bee5eb);
        border-left: 6px solid #0c5460;
        color: #0c5460;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #3498db, #2c3e50);
        color: white;
        font-weight: 600;
        border: none;
        padding: 1rem;
        border-radius: 12px;
        transition: all 0.3s;
        font-size: 1.1rem;
        box-shadow: 5px 5px 15px rgba(0,0,0,0.2);
    }
    
    .stButton>button:hover {
        transform: translateY(-5px);
        box-shadow: 8px 8px 20px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================
if 'patients' not in st.session_state:
    st.session_state.patients = {}
if 'current_patient' not in st.session_state:
    st.session_state.current_patient = None
if 'assessments' not in st.session_state:
    st.session_state.assessments = []
if 'audit_log' not in st.session_state:
    st.session_state.audit_log = []

# ============================================================================
# REFERENCE DATA FUNCTIONS
# ============================================================================
@st.cache_data
def load_comprehensive_reference_data():
    """Load comprehensive normative data"""
    return {
        'grip_strength': {
            'male': {
                '20-29': {'mean': 46.5, 'sd': 7.2, 'low': 32, 'very_low': 27},
                '30-39': {'mean': 45.8, 'sd': 7.1, 'low': 32, 'very_low': 26},
                '40-49': {'mean': 44.2, 'sd': 7.3, 'low': 31, 'very_low': 25},
                '50-59': {'mean': 42.1, 'sd': 7.4, 'low': 30, 'very_low': 24},
                '60-69': {'mean': 39.5, 'sd': 7.5, 'low': 27, 'very_low': 22},
                '70-79': {'mean': 35.2, 'sd': 7.6, 'low': 24, 'very_low': 19},
                '80-89': {'mean': 31.0, 'sd': 6.8, 'low': 21, 'very_low': 16},
                '90+': {'mean': 26.5, 'sd': 6.2, 'low': 18, 'very_low': 14}
            },
            'female': {
                '20-29': {'mean': 29.2, 'sd': 5.3, 'low': 20, 'very_low': 16},
                '30-39': {'mean': 28.8, 'sd': 5.2, 'low': 19, 'very_low': 15},
                '40-49': {'mean': 27.5, 'sd': 5.4, 'low': 19, 'very_low': 15},
                '50-59': {'mean': 26.2, 'sd': 5.3, 'low': 18, 'very_low': 14},
                '60-69': {'mean': 24.1, 'sd': 5.2, 'low': 17, 'very_low': 13},
                '70-79': {'mean': 22.0, 'sd': 5.1, 'low': 15, 'very_low': 12},
                '80-89': {'mean': 20.1, 'sd': 4.8, 'low': 14, 'very_low': 11},
                '90+': {'mean': 18.2, 'sd': 4.5, 'low': 12, 'very_low': 9}
            }
        },
        'gait_speed': {
            'cutoffs': {
                'normal': 1.0,
                'low': 0.8,
                'very_low': 0.6
            }
        },
        'muscle_mass': {
            'dxa': {
                'male': {'sarcopenia': 7.0, 'severe': 5.5},
                'female': {'sarcopenia': 5.5, 'severe': 4.5}
            }
        },
        'nutritional': {
            'albumin': {'normal': 3.5, 'low': 3.0, 'very_low': 2.5},
            'vitamin_d': {'optimal': 30, 'insufficient': 20, 'deficient': 12}
        }
    }

@st.cache_data
def load_clinical_guidelines():
    """Load clinical guidelines"""
    return {
        'ewgsop2': {
            'name': 'European Working Group on Sarcopenia in Older People 2',
            'year': 2019,
            'cutoffs': {
                'grip_strength': {'male': 27, 'female': 16},
                'gait_speed': 0.8,
                'smi': {'male': 7.0, 'female': 5.5}
            }
        },
        'fnh': {
            'name': 'Foundation for the National Institutes of Health',
            'year': 2014,
            'cutoffs': {
                'grip_strength': {'male': 26, 'female': 16},
                'alm_bmi': {'male': 0.789, 'female': 0.512}
            }
        },
        'awgs': {
            'name': 'Asian Working Group for Sarcopenia',
            'year': 2019,
            'cutoffs': {
                'grip_strength': {'male': 28, 'female': 18},
                'gait_speed': 1.0,
                'smi': {'male': 7.0, 'female': 5.4}
            }
        }
    }

# ============================================================================
# PDF REPORT GENERATOR CLASS
# ============================================================================
class PDFReportGenerator:
    """Generate professional PDF reports with 3D visualizations"""
    
    def __init__(self, patient, results):
        self.patient = patient
        self.results = results
        self.buffer = BytesIO()
        self.doc = SimpleDocTemplate(
            self.buffer,
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72
        )
        self.styles = getSampleStyleSheet()
        self.story = []
        
        # Custom styles
        self.title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=30,
            alignment=1  # Center alignment
        )
        
        self.heading_style = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#3498db'),
            spaceAfter=12,
            spaceBefore=12
        )
        
        self.normal_style = ParagraphStyle(
            'CustomNormal',
            parent=self.styles['Normal'],
            fontSize=10,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=6
        )
    
    def add_header(self):
        """Add report header"""
        header_text = f"""
        <para alignment="center">
            <font size="24" color="#2c3e50"><b>SARCOPENIA RISK INDEX</b></font><br/>
            <font size="14" color="#7f8c8d">Comprehensive Clinical Assessment Report</font>
        </para>
        """
        self.story.append(Paragraph(header_text, self.styles['Normal']))
        self.story.append(Spacer(1, 20))
        
        # Decorative line
        self.story.append(Paragraph(
            '<para alignment="center"><font color="#3498db">_________________________________________________</font></para>',
            self.styles['Normal']
        ))
        self.story.append(Spacer(1, 20))
    
    def add_patient_info(self):
        """Add patient information section"""
        # Create patient info table
        data = [
            ['Patient Information', ''],
            ['Name:', self.patient['name']],
            ['ID:', self.patient['id']],
            ['Date of Birth:', self.patient['dob'].strftime('%B %d, %Y')],
            ['Age:', str(self.patient['age']) + ' years'],
            ['Gender:', self.patient['gender'].capitalize()],
            ['Height:', f"{self.patient['height']} cm"],
            ['Weight:', f"{self.patient['weight']} kg"],
            ['BMI:', f"{self.patient['bmi']} kg/m²"],
            ['Assessment Date:', datetime.datetime.now().strftime('%B %d, %Y at %H:%M')]
        ]
        
        table = Table(data, colWidths=[2*inch, 3*inch])
        table.setStyle(TableStyle([
            ('SPAN', (0, 0), (-1, 0)),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('GRID', (0, 1), (-1, -1), 1, colors.HexColor('#dee2e6')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
        ]))
        
        self.story.append(Paragraph("Patient Information", self.heading_style))
        self.story.append(table)
        self.story.append(Spacer(1, 20))
    
    def add_risk_summary(self):
        """Add risk summary section with color coding"""
        risk_color = self.results['color']
        risk_category = self.results['category']
        sri_score = self.results['total_score']
        
        # Convert hex color to ReportLab color
        if risk_color.startswith('#'):
            r = int(risk_color[1:3], 16) / 255
            g = int(risk_color[3:5], 16) / 255
            b = int(risk_color[5:7], 16) / 255
            rl_color = colors.Color(r, g, b)
        else:
            rl_color = colors.HexColor(risk_color)
        
        # Risk summary box
        data = [
            ['SARCOPENIA RISK ASSESSMENT'],
            [f'SRI Score: {sri_score}/100'],
            [f'Risk Category: {risk_category}']
        ]
        
        table = Table(data, colWidths=[5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), rl_color),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 16),
            ('TOPPADDING', (0, 0), (-1, 0), 20),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 20),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 1), (-1, -1), 14),
            ('TOPPADDING', (0, 1), (-1, -1), 15),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 15),
        ]))
        
        self.story.append(Paragraph("Risk Summary", self.heading_style))
        self.story.append(table)
        self.story.append(Spacer(1, 20))
    
    def add_component_scores(self):
        """Add component scores table"""
        data = [['Component', 'Value', 'Status', 'Risk Contribution']]
        
        grip = self.results['detailed_scores']['grip_strength']
        gait = self.results['detailed_scores']['gait_speed']
        muscle = self.results['detailed_scores']['muscle_mass']
        
        data.append([
            'Grip Strength',
            f"{grip['value']} kg",
            grip['status'],
            f"{self.results['components']['strength']:.1f}/25"
        ])
        
        data.append([
            'Gait Speed',
            f"{gait['value']} m/s",
            gait['status'],
            f"{self.results['components']['performance']:.1f}/25"
        ])
        
        data.append([
            'Muscle Mass',
            f"{muscle['smi']:.1f} kg/m²",
            muscle['status'],
            f"{self.results['components']['muscle_mass']:.1f}/25"
        ])
        
        data.append([
            'Nutrition',
            f"Albumin: {self.results['detailed_scores']['nutritional']['albumin']} g/dL",
            'Abnormal' if self.results['detailed_scores']['nutritional']['findings'] else 'Normal',
            f"{self.results['components']['nutrition']:.1f}/15"
        ])
        
        data.append([
            'Biomarkers',
            'Inflammatory Profile',
            'Elevated' if self.results['components']['biomarkers'] > 3 else 'Normal',
            f"{self.results['components']['biomarkers']:.1f}/10"
        ])
        
        table = Table(data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch, 1.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))
        
        self.story.append(Paragraph("Component Analysis", self.heading_style))
        self.story.append(table)
        self.story.append(Spacer(1, 20))
    
    def add_clinical_recommendations(self):
        """Add clinical recommendations"""
        self.story.append(Paragraph("Clinical Recommendations", self.heading_style))
        
        recommendations = [
            "• Resistance Training: 2-3 sessions per week, focus on compound exercises",
            "• Protein Intake: 1.2-1.5 g/kg/day, distributed evenly across meals",
            "• Vitamin D: 2000-4000 IU daily, target serum level >30 ng/mL",
            "• Balance Training: Daily exercises to prevent falls",
            "• Follow-up: Reassessment in 3-6 months"
        ]
        
        for rec in recommendations:
            self.story.append(Paragraph(rec, self.normal_style))
        
        self.story.append(Spacer(1, 20))
    
    def add_footer(self):
        """Add report footer"""
        self.story.append(Spacer(1, 30))
        footer_text = f"""
        <para alignment="center">
            <font size="8" color="#95a5a6">
                Report generated by Sarcopenia Risk Index Clinical Suite v2.0<br/>
                {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>
                This report is for clinical use only
            </font>
        </para>
        """
        self.story.append(Paragraph(footer_text, self.styles['Normal']))
    
    def generate_pdf(self):
        """Generate the PDF report"""
        self.add_header()
        self.add_patient_info()
        self.add_risk_summary()
        self.add_component_scores()
        self.add_clinical_recommendations()
        self.add_footer()
        
        self.doc.build(self.story)
        pdf = self.buffer.getvalue()
        self.buffer.close()
        return pdf

# ============================================================================
# 3D VISUALIZATION FUNCTIONS
# ============================================================================
def create_3d_risk_profile(patient, results):
    """Create 3D risk profile visualization"""
    
    # Create 3D surface data
    x = np.linspace(-3, 3, 50)
    y = np.linspace(-3, 3, 50)
    X, Y = np.meshgrid(x, y)
    
    # Create risk surface based on patient data
    grip_z = results['detailed_scores']['grip_strength']['z_score']
    gait_z = (results['detailed_scores']['gait_speed']['value'] - 1.0) / 0.2
    muscle_z = (results['detailed_scores']['muscle_mass']['smi'] - 7.0) / 1.0
    
    # Combine into 3D risk surface
    Z = np.exp(-(X**2 + Y**2) / 4) * (1 - grip_z/3) * 100
    
    fig = go.Figure(data=[
        go.Surface(
            x=x, y=y, z=Z,
            colorscale='Viridis',
            opacity=0.9,
            contours={
                "z": {"show": True, "usecolormap": True, "highlightcolor": "limegreen", "project": {"z": True}}
            }
        )
    ])
    
    # Add patient position in 3D space
    fig.add_trace(go.Scatter3d(
        x=[grip_z],
        y=[gait_z],
        z=[results['total_score']],
        mode='markers',
        marker=dict(
            size=15,
            color='red',
            symbol='diamond',
            line=dict(color='white', width=2)
        ),
        name='Patient Position'
    ))
    
    fig.update_layout(
        title='3D Sarcopenia Risk Profile',
        scene=dict(
            xaxis_title='Grip Strength (Z-score)',
            yaxis_title='Gait Speed (Z-score)',
            zaxis_title='SRI Score',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=800,
        height=600,
        showlegend=True
    )
    
    return fig

def create_3d_guideline_comparison(results):
    """Create 3D comparison of different guidelines"""
    
    guidelines = ['EWGSOP2', 'FNIH', 'AWGS']
    x_pos = [0, 1, 2]
    
    # Get guideline results
    y_pos = []
    colors = []
    
    for guideline in guidelines:
        guideline_lower = guideline.lower()
        if guideline_lower in results['criteria_results']:
            result = results['criteria_results'][guideline_lower]
            if 'stage' in result:
                if 'Severe' in result['stage']:
                    y_pos.append(3)
                elif 'Confirmed' in result['stage']:
                    y_pos.append(2)
                elif 'Probable' in result['stage']:
                    y_pos.append(1)
                else:
                    y_pos.append(0)
            elif 'sarcopenia' in result:
                y_pos.append(2 if result['sarcopenia'] else 0)
    
    fig = go.Figure(data=[
        go.Bar(
            x=guidelines[:len(y_pos)],
            y=y_pos,
            marker_color=['#e74c3c' if y > 1 else '#f39c12' if y > 0 else '#27ae60' for y in y_pos],
            text=[f'Score: {y}' for y in y_pos],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='3D Guideline Comparison',
        scene=dict(
            xaxis_title='Guideline',
            yaxis_title='Severity Level',
            zaxis_title='Count'
        ),
        showlegend=False,
        height=500
    )
    
    return fig

def create_3d_trajectory_prediction(patient, results):
    """Create 3D trajectory prediction visualization"""
    
    # Generate time points
    time_points = np.array([0, 3, 6, 12, 24])  # months
    
    # Generate predicted scores (simulated)
    if len(patient.get('assessments', [])) > 1:
        # Use actual data for prediction
        historical_scores = [a['results']['total_score'] for a in patient['assessments']]
        historical_times = np.array(range(len(historical_scores))) * 3  # Assuming 3-month intervals
        
        # Fit curve
        z = np.polyfit(historical_times, historical_scores, 1)
        p = np.poly1d(z)
        predicted_scores = p(time_points)
    else:
        # Use current score for baseline prediction
        base_score = results['total_score']
        predicted_scores = base_score + np.array([0, 2, 3, 5, 8])  # Simulated progression
    
    fig = go.Figure(data=[
        go.Scatter3d(
            x=time_points,
            y=[results['total_score']] * len(time_points),
            z=predicted_scores,
            mode='lines+markers',
            line=dict(color='#3498db', width=4),
            marker=dict(size=8, color='#2c3e50'),
            name='Predicted Trajectory'
        )
    ])
    
    fig.update_layout(
        title='3D Sarcopenia Trajectory Prediction',
        scene=dict(
            xaxis_title='Time (months)',
            yaxis_title='Current SRI',
            zaxis_title='Predicted SRI',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        height=600
    )
    
    return fig

# ============================================================================
# SARCOPENIA CALCULATOR CLASS
# ============================================================================
class ComprehensiveSarcopeniaCalculator:
    """Core sarcopenia calculator"""
    
    def __init__(self, patient_data, assessment_data):
        self.patient = patient_data
        self.assessment = assessment_data
        self.reference = load_comprehensive_reference_data()
        self.guidelines = load_clinical_guidelines()
    
    def calculate_grip_strength_score(self):
        """Calculate grip strength score"""
        grip = self.assessment.get('grip_strength', 0)
        age_group = self.get_age_group()
        gender = self.patient.get('gender', 'male')
        
        norm_data = self.reference['grip_strength'][gender][age_group]
        z_score = (grip - norm_data['mean']) / norm_data['sd']
        percentile = stats.norm.cdf(z_score) * 100
        
        if grip < norm_data['very_low']:
            status = 'Very Low'
        elif grip < norm_data['low']:
            status = 'Low'
        else:
            status = 'Normal'
        
        return {
            'value': grip,
            'z_score': z_score,
            'percentile': percentile,
            'status': status,
            'norm_mean': norm_data['mean']
        }
    
    def calculate_gait_speed_score(self):
        """Calculate gait speed score"""
        speed = self.assessment.get('gait_speed', 1.2)
        
        if speed >= 1.0:
            status = 'Normal'
            risk = 0
        elif speed >= 0.8:
            status = 'Reduced'
            risk = 1
        elif speed >= 0.6:
            status = 'Low'
            risk = 2
        else:
            status = 'Very Low'
            risk = 3
        
        return {
            'value': speed,
            'status': status,
            'risk_score': risk
        }
    
    def calculate_muscle_mass_score(self):
        """Calculate muscle mass score"""
        smi = self.assessment.get('smi_dxa', 
              self.assessment.get('smi_bia', 7.0))
        gender = self.patient.get('gender', 'male')
        
        cutoff = self.reference['muscle_mass']['dxa'][gender]
        
        if smi <= cutoff['severe']:
            status = 'Severe Sarcopenia'
            risk = 3
        elif smi <= cutoff['sarcopenia']:
            status = 'Sarcopenia'
            risk = 2
        else:
            status = 'Normal'
            risk = 0
        
        return {
            'smi': smi,
            'status': status,
            'risk_score': risk
        }
    
    def calculate_nutritional_score(self):
        """Calculate nutritional risk"""
        albumin = self.assessment.get('albumin', 4.0)
        vitamin_d = self.assessment.get('vitamin_d', 30)
        
        nutritional_risk = 0
        findings = []
        
        if albumin < 2.5:
            nutritional_risk += 2
            findings.append('Severe hypoalbuminemia')
        elif albumin < 3.0:
            nutritional_risk += 1.5
            findings.append('Moderate hypoalbuminemia')
        elif albumin < 3.5:
            nutritional_risk += 1
            findings.append('Mild hypoalbuminemia')
        
        if vitamin_d < 12:
            nutritional_risk += 2
            findings.append('Severe vitamin D deficiency')
        elif vitamin_d < 20:
            nutritional_risk += 1.5
            findings.append('Vitamin D deficiency')
        elif vitamin_d < 30:
            nutritional_risk += 1
            findings.append('Vitamin D insufficiency')
        
        return {
            'risk_score': nutritional_risk,
            'findings': findings,
            'albumin': albumin,
            'vitamin_d': vitamin_d
        }
    
    def calculate_biomarker_score(self):
        """Calculate biomarker score"""
        crp = self.assessment.get('crp', 0.3)
        il6 = self.assessment.get('il6', 2.0)
        
        score = 0
        if crp > 10:
            score += 2
        elif crp > 3:
            score += 1
        
        if il6 > 10:
            score += 2
        elif il6 > 4:
            score += 1
        
        return score
    
    def calculate_all_criteria(self):
        """Calculate all guideline criteria"""
        results = {}
        
        # EWGSOP2
        grip = self.assessment.get('grip_strength', 0)
        gait = self.assessment.get('gait_speed', 1.2)
        smi = self.assessment.get('smi_dxa', 7.0)
        gender = self.patient.get('gender', 'male')
        
        cutoffs = self.guidelines['ewgsop2']['cutoffs']
        
        low_strength = grip < cutoffs['grip_strength'][gender]
        low_performance = gait < cutoffs['gait_speed']
        low_mass = smi < cutoffs['smi'][gender]
        
        if low_strength and low_mass and low_performance:
            stage = 'Severe Sarcopenia'
        elif low_strength and low_mass:
            stage = 'Confirmed Sarcopenia'
        elif low_strength:
            stage = 'Probable Sarcopenia'
        else:
            stage = 'No Sarcopenia'
        
        results['ewgsop2'] = {
            'stage': stage,
            'criteria_used': 'EWGSOP2 2019'
        }
        
        # FNIH
        alm = self.assessment.get('appendicular_mass', 20)
        bmi = self.patient.get('bmi', 25)
        
        if gender == 'male':
            weakness = grip < 26
            low_muscle = (alm / bmi) < 0.789
        else:
            weakness = grip < 16
            low_muscle = (alm / bmi) < 0.512
        
        results['fnh'] = {
            'sarcopenia': weakness and low_muscle,
            'criteria_used': 'FNIH 2014'
        }
        
        # AWGS
        low_strength_awgs = grip < self.guidelines['awgs']['cutoffs']['grip_strength'][gender]
        slow_gait_awgs = gait < self.guidelines['awgs']['cutoffs']['gait_speed']
        low_mass_awgs = smi < self.guidelines['awgs']['cutoffs']['smi'][gender]
        
        results['awgs'] = {
            'sarcopenia': low_strength_awgs and (slow_gait_awgs or low_mass_awgs),
            'criteria_used': 'AWGS 2019'
        }
        
        return results
    
    def calculate_comprehensive_risk(self):
        """Calculate comprehensive risk score"""
        
        # Calculate component scores
        grip_score = self.calculate_grip_strength_score()
        gait_score = self.calculate_gait_speed_score()
        muscle_score = self.calculate_muscle_mass_score()
        nutrition_score = self.calculate_nutritional_score()
        biomarker_score = self.calculate_biomarker_score()
        
        # Calculate domain contributions
        strength_domain = (100 - grip_score['percentile']) * 0.25
        performance_domain = gait_score['risk_score'] * 8.33
        muscle_domain = muscle_score['risk_score'] * 8.33
        nutrition_domain = nutrition_score['risk_score'] * 3
        biomarker_domain = biomarker_score * 1.5
        
        total_score = strength_domain + performance_domain + muscle_domain + nutrition_domain + biomarker_domain
        total_score = min(100, max(0, total_score))
        
        # Determine risk category
        if total_score >= 75:
            category = "Severe Sarcopenia"
            color = "#c0392b"
        elif total_score >= 60:
            category = "Confirmed Sarcopenia"
            color = "#e67e22"
        elif total_score >= 45:
            category = "Probable Sarcopenia"
            color = "#f39c12"
        elif total_score >= 30:
            category = "High Risk"
            color = "#e74c3c"
        elif total_score >= 20:
            category = "Moderate Risk"
            color = "#f39c12"
        elif total_score >= 10:
            category = "Mild Risk"
            color = "#3498db"
        else:
            category = "Low Risk"
            color = "#27ae60"
        
        # Get all guideline criteria
        criteria_results = self.calculate_all_criteria()
        
        return {
            'total_score': round(total_score, 1),
            'category': category,
            'color': color,
            'components': {
                'strength': round(strength_domain, 1),
                'performance': round(performance_domain, 1),
                'muscle_mass': round(muscle_domain, 1),
                'nutrition': round(nutrition_domain, 1),
                'biomarkers': round(biomarker_domain, 1)
            },
            'detailed_scores': {
                'grip_strength': grip_score,
                'gait_speed': gait_score,
                'muscle_mass': muscle_score,
                'nutritional': nutrition_score
            },
            'criteria_results': criteria_results
        }
    
    def get_age_group(self):
        """Get age group for reference"""
        age = self.patient.get('age', 65)
        if age < 30:
            return '20-29'
        elif age < 40:
            return '30-39'
        elif age < 50:
            return '40-49'
        elif age < 60:
            return '50-59'
        elif age < 70:
            return '60-69'
        elif age < 80:
            return '70-79'
        elif age < 90:
            return '80-89'
        else:
            return '90+'

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def create_patient_id(name, dob):
    """Create unique patient ID"""
    unique_string = f"{name}{dob}{datetime.datetime.now().timestamp()}"
    return hashlib.sha256(unique_string.encode()).hexdigest()[:12]

def calculate_age(dob):
    """Calculate age from DOB"""
    today = datetime.date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    return age

def calculate_bmi(weight, height):
    """Calculate BMI"""
    height_m = height / 100
    bmi = weight / (height_m ** 2)
    
    if bmi < 18.5:
        classification = 'Underweight'
    elif bmi < 25:
        classification = 'Normal'
    elif bmi < 30:
        classification = 'Overweight'
    else:
        classification = 'Obese'
    
    return round(bmi, 1), classification

# ============================================================================
# UI RENDERING FUNCTIONS
# ============================================================================
def render_patient_registration():
    """Render patient registration form"""
    with st.form("patient_registration"):
        st.markdown("### 📋 Patient Registration")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            first_name = st.text_input("First Name*")
            last_name = st.text_input("Last Name*")
            dob = st.date_input("Date of Birth*", min_value=datetime.date(1900,1,1))
            
        with col2:
            gender = st.selectbox("Gender*", ["male", "female", "other"])
            ethnicity = st.selectbox("Ethnicity", 
                ["Caucasian", "African American", "Hispanic", "Asian", "Other"])
            
        with col3:
            height = st.number_input("Height (cm)*", min_value=100, max_value=250, value=170)
            weight = st.number_input("Weight (kg)*", min_value=30, max_value=200, value=70)
        
        col4, col5 = st.columns(2)
        
        with col4:
            medical_conditions = st.multiselect("Medical Conditions",
                ["Hypertension", "Diabetes", "Heart Disease", "COPD", 
                 "Osteoporosis", "Arthritis", "Cancer", "CKD"])
        
        with col5:
            medications = st.text_area("Current Medications", 
                placeholder="List all medications")
        
        submitted = st.form_submit_button("Register Patient")
        
        if submitted and first_name and last_name and dob:
            full_name = f"{first_name} {last_name}"
            patient_id = create_patient_id(full_name, dob)
            age = calculate_age(dob)
            bmi, bmi_class = calculate_bmi(weight, height)
            
            st.session_state.patients[patient_id] = {
                'id': patient_id,
                'name': full_name,
                'dob': dob,
                'age': age,
                'gender': gender,
                'ethnicity': ethnicity,
                'height': height,
                'weight': weight,
                'bmi': bmi,
                'bmi_classification': bmi_class,
                'medical_conditions': medical_conditions,
                'medications': medications,
                'registration_date': datetime.datetime.now(),
                'assessments': []
            }
            st.session_state.current_patient = patient_id
            st.success(f"Patient registered successfully! ID: {patient_id}")
            return True
    return False

def render_assessment_form(patient):
    """Render clinical assessment form"""
    st.markdown(f"""
    <div class="clinical-card">
        <h3>📊 Clinical Assessment: {patient['name']}</h3>
    </div>
    """, unsafe_allow_html=True)
    
    with st.form("assessment_form"):
        tabs = st.tabs(["💪 Strength", "🏃 Performance", "📊 Muscle Mass", "🥗 Nutrition", "🔬 Biomarkers"])
        
        with tabs[0]:
            col1, col2 = st.columns(2)
            with col1:
                grip_strength = st.number_input("Grip Strength (kg)", 
                    min_value=0.0, max_value=100.0, value=30.0, step=0.1)
            with col2:
                chair_stand = st.number_input("5x Chair Stand (seconds)", 
                    min_value=0.0, max_value=60.0, value=12.0, step=0.1)
        
        with tabs[1]:
            col1, col2 = st.columns(2)
            with col1:
                gait_speed = st.number_input("Gait Speed (m/s)", 
                    min_value=0.0, max_value=3.0, value=1.2, step=0.1)
            with col2:
                sppb = st.slider("SPPB Score", 0, 12, 10)
        
        with tabs[2]:
            col1, col2 = st.columns(2)
            with col1:
                smi = st.number_input("SMI (kg/m²)", 
                    min_value=0.0, max_value=20.0, value=7.5, step=0.1)
            with col2:
                method = st.selectbox("Measurement Method", 
                    ["DXA", "BIA", "Anthropometric"])
        
        with tabs[3]:
            col1, col2 = st.columns(2)
            with col1:
                albumin = st.number_input("Albumin (g/dL)", 
                    min_value=1.0, max_value=5.0, value=4.0, step=0.1)
            with col2:
                vitamin_d = st.number_input("Vitamin D (ng/mL)", 
                    min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        
        with tabs[4]:
            col1, col2 = st.columns(2)
            with col1:
                crp = st.number_input("CRP (mg/L)", 
                    min_value=0.0, max_value=200.0, value=2.0, step=0.1)
            with col2:
                il6 = st.number_input("IL-6 (pg/mL)", 
                    min_value=0.0, max_value=100.0, value=2.0, step=0.1)
        
        submitted = st.form_submit_button("Calculate Sarcopenia Risk")
        
        if submitted:
            assessment_data = {
                'timestamp': datetime.datetime.now(),
                'grip_strength': grip_strength,
                'chair_stand': chair_stand,
                'gait_speed': gait_speed,
                'sppb': sppb,
                'smi_dxa': smi if method == "DXA" else None,
                'smi_bia': smi if method == "BIA" else None,
                'albumin': albumin,
                'vitamin_d': vitamin_d,
                'crp': crp,
                'il6': il6
            }
            return assessment_data
    
    return None

def render_3d_dashboard(patient, results):
    """Render 3D dashboard"""
    st.markdown(f"""
    <div class="clinical-card">
        <h2 style="text-align: center;">3D Sarcopenia Analysis Dashboard</h2>
        <p style="text-align: center;">Patient: {patient['name']} | Age: {patient['age']} | SRI: {results['total_score']}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 3D Risk Profile
    st.markdown("### 🎯 3D Risk Profile")
    fig1 = create_3d_risk_profile(patient, results)
    st.plotly_chart(fig1, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 3D Guideline Comparison")
        fig2 = create_3d_guideline_comparison(results)
        st.plotly_chart(fig2, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 3D Trajectory Prediction")
        fig3 = create_3d_trajectory_prediction(patient, results)
        st.plotly_chart(fig3, use_container_width=True)

def render_clinical_dashboard(patient, results):
    """Render clinical dashboard"""
    
    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-3d">
            <h3>SRI Score</h3>
            <h1>{results['total_score']}</h1>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-3d" style="background: {results['color']}; color: white;">
            <h3>Risk Category</h3>
            <h4>{results['category']}</h4>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        grip = results['detailed_scores']['grip_strength']
        st.markdown(f"""
        <div class="metric-3d">
            <h3>Grip Strength</h3>
            <h2>{grip['value']} kg</h2>
            <p>{grip['status']} ({grip['percentile']:.0f}th %ile)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        gait = results['detailed_scores']['gait_speed']
        st.markdown(f"""
        <div class="metric-3d">
            <h3>Gait Speed</h3>
            <h2>{gait['value']} m/s</h2>
            <p>{gait['status']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Component breakdown
    st.markdown("### 📊 Component Analysis")
    
    components_df = pd.DataFrame({
        'Component': ['Strength', 'Performance', 'Muscle Mass', 'Nutrition', 'Biomarkers'],
        'Score': [
            results['components']['strength'],
            results['components']['performance'],
            results['components']['muscle_mass'],
            results['components']['nutrition'],
            results['components']['biomarkers']
        ],
        'Max': [25, 25, 25, 15, 10]
    })
    
    fig = px.bar(components_df, x='Component', y='Score', color='Score',
                 color_continuous_scale='Viridis',
                 title="Component Contributions to SRI Score")
    st.plotly_chart(fig, use_container_width=True)
    
    # Guideline comparison
    st.markdown("### 📋 Guideline Comparison")
    
    guideline_data = []
    for guideline, result in results['criteria_results'].items():
        if 'stage' in result:
            status = result['stage']
        else:
            status = 'Sarcopenia' if result.get('sarcopenia') else 'No Sarcopenia'
        
        guideline_data.append({
            'Guideline': guideline.upper(),
            'Status': status
        })
    
    guideline_df = pd.DataFrame(guideline_data)
    st.dataframe(guideline_df, use_container_width=True)

def render_pdf_report_section(patient, results):
    """Render PDF report generation section"""
    st.markdown("### 📄 Generate PDF Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        report_type = st.selectbox("Report Type", 
            ["Clinical Summary", "Patient Handout", "Research Report", "Referral Letter"])
        
        include_3d = st.checkbox("Include 3D Visualizations", value=True)
        include_recommendations = st.checkbox("Include Recommendations", value=True)
    
    with col2:
        institution = st.text_input("Institution Name", "Your Medical Center")
        provider = st.text_input("Provider Name", "")
    
    if st.button("Generate PDF Report"):
        with st.spinner("Generating PDF report..."):
            pdf_generator = PDFReportGenerator(patient, results)
            pdf_bytes = pdf_generator.generate_pdf()
            
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_bytes,
                file_name=f"sarcopenia_report_{patient['id']}_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf"
            )
            st.success("PDF Report generated successfully!")

# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    """Main application"""
    
    st.markdown('<h1 class="main-header">💪 Sarcopenia Risk Index 3D Clinical Suite</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x150/2c3e50/ffffff?text=SRI+3D+Clinical+Suite", use_column_width=True)
        
        st.markdown("## Navigation")
        app_mode = st.radio(
            "Select Mode",
            ["🏥 Patient Management", "📊 New Assessment", "📈 3D Dashboard", 
             "📋 Clinical Report", "📄 PDF Generator", "🔬 Research Tools"]
        )
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        st.metric("Total Patients", len(st.session_state.patients))
        
        if st.session_state.patients:
            st.markdown("---")
            st.markdown("### 👤 Patient Selection")
            patient_options = {pid: p['name'] for pid, p in st.session_state.patients.items()}
            selected = st.selectbox(
                "Select Patient",
                options=list(patient_options.keys()),
                format_func=lambda x: patient_options[x],
                key="patient_selector"
            )
            
            if selected and st.button("Load Patient"):
                st.session_state.current_patient = selected
                st.rerun()
    
    # Main content based on mode
    if app_mode == "🏥 Patient Management":
        col1, col2 = st.columns([1, 1])
        
        with col1:
            render_patient_registration()
        
        with col2:
            if st.session_state.patients:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### 📋 Registered Patients")
                
                for pid, patient in st.session_state.patients.items():
                    with st.expander(f"{patient['name']} ({patient['age']}y)"):
                        st.write(f"**ID:** {pid[:8]}...")
                        st.write(f"**BMI:** {patient['bmi']} ({patient['bmi_classification']})")
                        st.write(f"**Assessments:** {len(patient['assessments'])}")
                        
                        if patient['assessments']:
                            latest = patient['assessments'][-1]['results']
                            st.write(f"**Latest SRI:** {latest['total_score']} - {latest['category']}")
                        
                        if st.button(f"Select", key=f"select_{pid}"):
                            st.session_state.current_patient = pid
                            st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    
    elif app_mode == "📊 New Assessment":
        if not st.session_state.current_patient:
            st.warning("⚠️ Please select a patient first")
        else:
            patient = st.session_state.patients[st.session_state.current_patient]
            assessment_data = render_assessment_form(patient)
            
            if assessment_data:
                calculator = ComprehensiveSarcopeniaCalculator(patient, assessment_data)
                results = calculator.calculate_comprehensive_risk()
                
                patient['assessments'].append({
                    'data': assessment_data,
                    'results': results,
                    'timestamp': datetime.datetime.now()
                })
                
                st.session_state.audit_log.append({
                    'timestamp': datetime.datetime.now(),
                    'action': 'Assessment Completed',
                    'patient_id': patient['id'],
                    'sri_score': results['total_score']
                })
                
                st.success("Assessment completed successfully!")
                render_clinical_dashboard(patient, results)
    
    elif app_mode == "📈 3D Dashboard":
        if not st.session_state.current_patient:
            st.warning("⚠️ Please select a patient first")
        else:
            patient = st.session_state.patients[st.session_state.current_patient]
            if patient['assessments']:
                latest = patient['assessments'][-1]['results']
                render_3d_dashboard(patient, latest)
            else:
                st.info("No assessments available for this patient")
    
    elif app_mode == "📋 Clinical Report":
        if not st.session_state.current_patient:
            st.warning("⚠️ Please select a patient first")
        else:
            patient = st.session_state.patients[st.session_state.current_patient]
            if patient['assessments']:
                latest = patient['assessments'][-1]['results']
                render_clinical_dashboard(patient, latest)
            else:
                st.info("No assessments available")
    
    elif app_mode == "📄 PDF Generator":
        if not st.session_state.current_patient:
            st.warning("⚠️ Please select a patient first")
        else:
            patient = st.session_state.patients[st.session_state.current_patient]
            if patient['assessments']:
                latest = patient['assessments'][-1]['results']
                render_pdf_report_section(patient, latest)
            else:
                st.info("No assessments available for PDF generation")
    
    elif app_mode == "🔬 Research Tools":
        st.markdown("### 🔬 Research Tools")
        
        tab1, tab2, tab3 = st.tabs(["📤 Data Export", "📊 Population Analysis", "📋 Audit Log"])
        
        with tab1:
            if st.button("Export All Data (CSV)"):
                data = []
                for pid, patient in st.session_state.patients.items():
                    for assessment in patient['assessments']:
                        row = {
                            'patient_id': pid,
                            'patient_name': patient['name'],
                            'age': patient['age'],
                            'gender': patient['gender'],
                            'bmi': patient['bmi'],
                            'assessment_date': assessment['timestamp'],
                            'sri_score': assessment['results']['total_score'],
                            'risk_category': assessment['results']['category']
                        }
                        data.append(row)
                
                df = pd.DataFrame(data)
                csv = df.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    csv,
                    f"sarcopenia_export_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
                    "text/csv"
                )
        
        with tab2:
            if st.session_state.patients:
                ages = [p['age'] for p in st.session_state.patients.values()]
                bmis = [p['bmi'] for p in st.session_state.patients.values()]
                
                fig = make_subplots(rows=1, cols=2)
                fig.add_trace(go.Histogram(x=ages, nbinsx=20, name='Age'), row=1, col=1)
                fig.add_trace(go.Histogram(x=bmis, nbinsx=20, name='BMI'), row=1, col=2)
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            if st.session_state.audit_log:
                audit_df = pd.DataFrame(st.session_state.audit_log)
                st.dataframe(audit_df, use_container_width=True)

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    main()