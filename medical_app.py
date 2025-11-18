"""
AI Medical Prescription Verification System
Using IBM Granite 3.2 2B Instruct Model from Hugging Face
Streamlit Frontend Application

Features:
- Prescription text analysis using IBM Granite model
- Drug interaction detection
- Dosage validation
- Medical entity extraction
- Risk assessment and scoring
- Prescription history tracking
- PDF/Image prescription upload
- Export verification reports
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import re
import json
from datetime import datetime
import pandas as pd
from io import BytesIO
import base64

# Page Configuration
st.set_page_config(
    page_title="AI Medical Prescription Verification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    div[data-testid="stMarkdownContainer"] h1 {
        color: white;
    }
    .risk-low {
        background-color: #28a745;
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffc107;
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .risk-high {
        background-color: #dc3545;
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 15px;
        margin: 10px 0;
        border-radius: 5px;
    }
    .critical-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 15px;
        margin: 10px 0;
        border-radius: 5px;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #0c5460;
        padding: 15px;
        margin: 10px 0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Drug Knowledge Base
DRUG_INTERACTIONS = {
    "warfarin": ["aspirin", "ibuprofen", "naproxen", "clopidogrel", "heparin"],
    "aspirin": ["warfarin", "methotrexate", "ibuprofen", "naproxen"],
    "metformin": ["alcohol", "contrast dye", "cimetidine"],
    "lisinopril": ["potassium", "spironolactone", "aliskiren"],
    "simvastatin": ["grapefruit", "clarithromycin", "erythromycin", "gemfibrozil"],
    "levothyroxine": ["calcium", "iron", "antacids", "proton pump inhibitors"],
    "methotrexate": ["aspirin", "nsaids", "penicillin", "probenecid"],
    "digoxin": ["amiodarone", "verapamil", "quinidine", "clarithromycin"],
    "clopidogrel": ["omeprazole", "esomeprazole", "warfarin"],
    "amlodipine": ["simvastatin", "clarithromycin", "grapefruit"],
}

DOSAGE_LIMITS = {
    "metformin": {"max_daily": 2550, "min_daily": 500, "unit": "mg"},
    "aspirin": {"max_daily": 4000, "min_daily": 75, "unit": "mg"},
    "ibuprofen": {"max_daily": 3200, "min_daily": 200, "unit": "mg"},
    "lisinopril": {"max_daily": 80, "min_daily": 2.5, "unit": "mg"},
    "simvastatin": {"max_daily": 80, "min_daily": 5, "unit": "mg"},
    "levothyroxine": {"max_daily": 300, "min_daily": 25, "unit": "mcg"},
    "methotrexate": {"max_weekly": 25, "min_weekly": 2.5, "unit": "mg"},
    "digoxin": {"max_daily": 0.25, "min_daily": 0.0625, "unit": "mg"},
    "warfarin": {"max_daily": 10, "min_daily": 1, "unit": "mg"},
    "amlodipine": {"max_daily": 10, "min_daily": 2.5, "unit": "mg"},
}

COMMON_MEDICATIONS = [
    "metformin", "lisinopril", "amlodipine", "simvastatin", "aspirin",
    "levothyroxine", "omeprazole", "metoprolol", "losartan", "atorvastatin",
    "gabapentin", "hydrochlorothiazide", "albuterol", "warfarin", "furosemide"
]

# Initialize session state
if 'verification_history' not in st.session_state:
    st.session_state.verification_history = []

if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None

if 'model' not in st.session_state:
    st.session_state.model = None

@st.cache_resource
def load_ibm_granite_model():
    """Load IBM Granite 3.2 2B Instruct model from Hugging Face"""
    try:
        model_name = "ibm-granite/granite-3.0-2b-instruct"
        
        with st.spinner("Loading IBM Granite 3.2 2B Instruct model... This may take a few minutes."):
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True
            )
            
        return tokenizer, model, True
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, False

def extract_prescription_entities(text):
    """Extract medical entities from prescription text"""
    entities = {
        "medications": [],
        "dosages": [],
        "frequencies": [],
        "durations": [],
        "routes": [],
        "patient_name": None,
        "doctor_name": None,
        "date": None
    }
    
    # Extract medications (common patterns)
    med_patterns = [
        r'\b([A-Z][a-z]+(?:in|pril|statin|mycin|cycline|cillin|olol|sartan|pine|zole|mab))\b',
        r'\b(' + '|'.join(COMMON_MEDICATIONS) + r')\b'
    ]
    for pattern in med_patterns:
        meds = re.findall(pattern, text, re.IGNORECASE)
        entities["medications"].extend([m.lower() for m in meds])
    entities["medications"] = list(set(entities["medications"]))
    
    # Extract dosages
    dosage_pattern = r'(\d+(?:\.\d+)?)\s*(mg|g|ml|mcg|units?|iu|tablets?)'
    entities["dosages"] = re.findall(dosage_pattern, text, re.IGNORECASE)
    
    # Extract frequencies
    freq_patterns = [
        r'\b(\d+\s*times?\s*(?:per|a|/)?\s*(?:day|daily))\b',
        r'\b(once|twice|thrice)\s*(?:daily|a day)\b',
        r'\b(BID|TID|QID|PRN|QD|QOD)\b',
        r'\bevery\s+(\d+)\s+hours?\b'
    ]
    for pattern in freq_patterns:
        freqs = re.findall(pattern, text, re.IGNORECASE)
        entities["frequencies"].extend(freqs)
    
    # Extract durations
    duration_pattern = r'for\s+(\d+)\s+(days?|weeks?|months?)'
    entities["durations"] = re.findall(duration_pattern, text, re.IGNORECASE)
    
    # Extract routes
    route_pattern = r'\b(oral|IV|IM|SC|topical|sublingual|rectal|inhalation)\b'
    entities["routes"] = re.findall(route_pattern, text, re.IGNORECASE)
    
    # Extract patient name
    patient_pattern = r'Patient:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)'
    patient_match = re.search(patient_pattern, text)
    if patient_match:
        entities["patient_name"] = patient_match.group(1)
    
    # Extract doctor name
    doctor_pattern = r'Dr\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)'
    doctor_match = re.search(doctor_pattern, text)
    if doctor_match:
        entities["doctor_name"] = doctor_match.group(1)
    
    # Extract date
    date_pattern = r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b'
    date_match = re.search(date_pattern, text)
    if date_match:
        entities["date"] = date_match.group(1)
    
    return entities

def analyze_with_granite(text, tokenizer, model):
    """Analyze prescription using IBM Granite model"""
    try:
        prompt = f"""You are a medical AI assistant specialized in prescription verification. Analyze the following prescription and provide:
1. Identified medications
2. Potential safety concerns
3. Dosage appropriateness
4. Drug interaction risks
5. Overall assessment

Prescription:
{text}

Provide a structured analysis:"""

        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        
        if torch.cuda.is_available():
            inputs = {k: v.to('cuda') for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        analysis = response.split("Provide a structured analysis:")[-1].strip()
        
        return analysis
    except Exception as e:
        return f"Error during analysis: {str(e)}"

def check_drug_interactions(medications):
    """Check for drug-drug interactions"""
    interactions = []
    meds_lower = [m.lower() for m in medications]
    
    for i, med1 in enumerate(meds_lower):
        if med1 in DRUG_INTERACTIONS:
            for med2 in meds_lower[i+1:]:
                if med2 in DRUG_INTERACTIONS[med1]:
                    interactions.append({
                        "drug1": med1.title(),
                        "drug2": med2.title(),
                        "severity": "HIGH",
                        "warning": f"Potential interaction between {med1.title()} and {med2.title()}"
                    })
    
    return interactions

def validate_dosages(medications, dosages):
    """Validate dosages against known safe limits"""
    warnings = []
    
    for med in medications:
        med_lower = med.lower()
        if med_lower in DOSAGE_LIMITS:
            for dosage_str, unit in dosages:
                try:
                    dosage = float(dosage_str)
                    unit_lower = unit.lower()
                    
                    if unit_lower == DOSAGE_LIMITS[med_lower].get("unit", "").lower():
                        max_limit = DOSAGE_LIMITS[med_lower].get("max_daily") or DOSAGE_LIMITS[med_lower].get("max_weekly")
                        min_limit = DOSAGE_LIMITS[med_lower].get("min_daily") or DOSAGE_LIMITS[med_lower].get("min_weekly")
                        
                        if max_limit and dosage > max_limit:
                            warnings.append({
                                "medication": med.title(),
                                "prescribed_dosage": f"{dosage}{unit}",
                                "max_dosage": f"{max_limit}{unit}",
                                "severity": "CRITICAL",
                                "message": f"Dosage exceeds maximum safe limit"
                            })
                        elif min_limit and dosage < min_limit:
                            warnings.append({
                                "medication": med.title(),
                                "prescribed_dosage": f"{dosage}{unit}",
                                "min_dosage": f"{min_limit}{unit}",
                                "severity": "WARNING",
                                "message": f"Dosage below typical therapeutic range"
                            })
                except ValueError:
                    continue
    
    return warnings

def calculate_risk_score(interactions, dosage_warnings, granite_analysis):
    """Calculate overall risk score (0-100)"""
    score = 0
    
    # Drug interactions (25 points each)
    score += len(interactions) * 25
    
    # Critical dosage warnings (30 points each)
    critical_warnings = [w for w in dosage_warnings if w.get("severity") == "CRITICAL"]
    score += len(critical_warnings) * 30
    
    # Regular warnings (15 points each)
    regular_warnings = [w for w in dosage_warnings if w.get("severity") != "CRITICAL"]
    score += len(regular_warnings) * 15
    
    # AI analysis sentiment (check for negative keywords)
    negative_keywords = ["concern", "risk", "danger", "avoid", "contraindication", "warning"]
    analysis_lower = granite_analysis.lower()
    for keyword in negative_keywords:
        if keyword in analysis_lower:
            score += 5
    
    return min(score, 100)

def generate_recommendations(risk_score, interactions, dosage_warnings, medications):
    """Generate actionable recommendations"""
    recommendations = []
    
    if risk_score < 30:
        recommendations.append("✅ Prescription appears safe with no major concerns detected.")
        recommendations.append("✅ Proceed with dispensing as prescribed.")
    elif risk_score < 60:
        recommendations.append("⚠️ Review identified warnings before dispensing medication.")
        recommendations.append("⚠️ Consider consulting with the prescribing physician for clarification.")
    else:
        recommendations.append("🚨 CRITICAL: High-risk prescription detected!")
        recommendations.append("🚨 DO NOT dispense without consulting the prescribing physician.")
        recommendations.append("🚨 Recommend immediate medical review.")
    
    if interactions:
        recommendations.append(f"⚠️ {len(interactions)} drug interaction(s) detected - review carefully.")
        for interaction in interactions:
            recommendations.append(f"   → {interaction['drug1']} + {interaction['drug2']}: Monitor closely")
    
    if dosage_warnings:
        critical = [w for w in dosage_warnings if w['severity'] == 'CRITICAL']
        if critical:
            recommendations.append(f"🚨 {len(critical)} critical dosage issue(s) found - verify immediately.")
        recommendations.append(f"⚠️ Total of {len(dosage_warnings)} dosage concern(s) identified.")
    
    if not medications:
        recommendations.append("⚠️ No medications clearly identified - review prescription clarity.")
    
    return recommendations

def export_report_pdf(verification_data):
    """Generate PDF report (simulated as text)"""
    report = f"""
═══════════════════════════════════════════════════════════════
    AI MEDICAL PRESCRIPTION VERIFICATION REPORT
═══════════════════════════════════════════════════════════════

Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Verification ID: {verification_data['timestamp'].replace(':', '-').replace(' ', '_')}

RISK ASSESSMENT
───────────────────────────────────────────────────────────────
Risk Score: {verification_data['risk_score']}/100
Risk Level: {verification_data['risk_level']}

PRESCRIPTION DETAILS
───────────────────────────────────────────────────────────────
Patient: {verification_data['entities'].get('patient_name', 'Not specified')}
Doctor: {verification_data['entities'].get('doctor_name', 'Not specified')}
Date: {verification_data['entities'].get('date', 'Not specified')}

MEDICATIONS IDENTIFIED
───────────────────────────────────────────────────────────────
{chr(10).join(f"• {med.title()}" for med in verification_data['entities']['medications']) if verification_data['entities']['medications'] else '• None identified'}

DRUG INTERACTIONS ({len(verification_data['interactions'])})
───────────────────────────────────────────────────────────────
{chr(10).join(f"• {i['warning']}" for i in verification_data['interactions']) if verification_data['interactions'] else '• None detected'}

DOSAGE WARNINGS ({len(verification_data['dosage_warnings'])})
───────────────────────────────────────────────────────────────
{chr(10).join(f"• {w['medication']}: {w['message']}" for w in verification_data['dosage_warnings']) if verification_data['dosage_warnings'] else '• None detected'}

AI ANALYSIS (IBM Granite 3.2 2B)
───────────────────────────────────────────────────────────────
{verification_data['granite_analysis']}

RECOMMENDATIONS
───────────────────────────────────────────────────────────────
{chr(10).join(f"{i+1}. {rec}" for i, rec in enumerate(verification_data['recommendations']))}

═══════════════════════════════════════════════════════════════
This report was generated by AI and should be reviewed by a
licensed healthcare professional before making clinical decisions.
═══════════════════════════════════════════════════════════════
"""
    return report

# Main Application
def main():
    # Header
    st.markdown("<h1 style='text-align: center; color: white;'>🏥 AI Medical Prescription Verification System</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: white;'>Powered by IBM Granite 3.2 2B Instruct Model</h3>", unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/hospital.png", width=80)
        st.title("⚙️ Settings")
        
        # Model loading
        if not st.session_state.model_loaded:
            if st.button("🚀 Load AI Model", type="primary"):
                tokenizer, model, success = load_ibm_granite_model()
                if success:
                    st.session_state.tokenizer = tokenizer
                    st.session_state.model = model
                    st.session_state.model_loaded = True
                    st.success("✅ Model loaded successfully!")
                    st.rerun()
                else:
                    st.error("❌ Failed to load model")
        else:
            st.success("✅ Model loaded and ready")
            if st.button("🔄 Reload Model"):
                st.session_state.model_loaded = False
                st.session_state.tokenizer = None
                st.session_state.model = None
                st.rerun()
        
        st.divider()
        
        # Options
        st.subheader("📋 Options")
        enable_ai_analysis = st.checkbox("Enable AI Analysis", value=True, disabled=not st.session_state.model_loaded)
        show_raw_entities = st.checkbox("Show Extracted Entities", value=True)
        auto_save = st.checkbox("Auto-save to History", value=True)
        
        st.divider()
        
        # Statistics
        st.subheader("📊 Statistics")
        st.metric("Total Verifications", len(st.session_state.verification_history))
        if st.session_state.verification_history:
            avg_risk = sum(v['risk_score'] for v in st.session_state.verification_history) / len(st.session_state.verification_history)
            st.metric("Average Risk Score", f"{avg_risk:.1f}")
        
        st.divider()
        
        # About
        with st.expander("ℹ️ About"):
            st.write("""
            **AI Medical Prescription Verification System**
            
            This application uses IBM Granite 3.2 2B Instruct model to analyze medical prescriptions for:
            - Drug interactions
            - Dosage validation
            - Risk assessment
            - Safety recommendations
            
            **Disclaimer:** This is an AI-assisted tool and should not replace professional medical judgment.
            """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Enter Prescription")
        
        # Tabs for input methods
        tab1, tab2, tab3 = st.tabs(["✍️ Text Input", "📄 Sample Prescriptions", "📁 Upload (Coming Soon)"])
        
        with tab1:
            prescription_text = st.text_area(
                "Paste or type prescription text:",
                height=250,
                placeholder="""Example:

Patient: John Doe
Date: 11/18/2025
Doctor: Dr. Sarah Smith

Rx:
1. Metformin 1000mg - Take twice daily with meals
2. Lisinopril 20mg - Take once daily in the morning  
3. Aspirin 100mg - Take once daily

Refills: 3
Signature: Dr. Sarah Smith
"""
            )
        
        with tab2:
            sample_option = st.selectbox(
                "Choose a sample prescription:",
                [
                    "Select a sample...",
                    "Safe Prescription",
                    "Drug Interaction Warning",
                    "Dosage Issue",
                    "High Risk Prescription"
                ]
            )
            
            samples = {
                "Safe Prescription": """Patient: Jane Smith
Date: 11/18/2025
Doctor: Dr. Emily Johnson

Rx:
1. Levothyroxine 75mcg - Take once daily in the morning on empty stomach
2. Vitamin D3 2000 IU - Take once daily with food

Duration: 90 days
Refills: 2
Signature: Dr. Emily Johnson""",
                
                "Drug Interaction Warning": """Patient: Robert Brown
Date: 11/18/2025
Doctor: Dr. Michael Chen

Rx:
1. Warfarin 5mg - Take once daily
2. Aspirin 325mg - Take once daily
3. Ibuprofen 600mg - Take three times daily with food

Duration: 30 days
Signature: Dr. Michael Chen""",
                
                "Dosage Issue": """Patient: Mary Wilson
Date: 11/18/2025
Doctor: Dr. David Lee

Rx:
1. Metformin 3000mg - Take three times daily with meals
2. Lisinopril 100mg - Take once daily

Duration: 30 days
Signature: Dr. David Lee""",
                
                "High Risk Prescription": """Patient: James Anderson
Date: 11/18/2025
Doctor: Dr. Lisa Martinez

Rx:
1. Warfarin 5mg - Take twice daily
2. Aspirin 325mg - Take three times daily
3. Clopidogrel 75mg - Take once daily
4. Metformin 2000mg - Take three times daily

Duration: 30 days
Signature: Dr. Lisa Martinez"""
            }
            
            if sample_option != "Select a sample...":
                prescription_text = samples[sample_option]
                st.text_area("Sample prescription:", value=prescription_text, height=200, disabled=True)
            else:
                prescription_text = ""
        
        with tab3:
            st.info("📸 PDF and image upload functionality coming soon!")
            st.write("Future features:")
            st.write("- Upload prescription images")
            st.write("- OCR text extraction")
            st.write("- Handwriting recognition")
        
        # Verify button
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
        with col_btn1:
            verify_button = st.button("🔍 Verify Prescription", type="primary", use_container_width=True)
        with col_btn2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
        
        if clear_button:
            st.rerun()
    
    with col2:
        st.subheader("🎯 Quick Actions")
        
        st.button("📊 View History", use_container_width=True, key="view_history")
        st.button("📥 Export Report", use_container_width=True, key="export_report")
        st.button("🔔 Set Alerts", use_container_width=True, key="set_alerts")
        
        st.divider()
        
        st.subheader("🔥 Recent Activity")
        if st.session_state.verification_history:
            for i, item in enumerate(st.session_state.verification_history[-3:]):
                with st.expander(f"Verification {len(st.session_state.verification_history) - i}"):
                    st.write(f"**Time:** {item['timestamp']}")
                    st.write(f"**Risk:** {item['risk_level']} ({item['risk_score']})")
                    st.write(f"**Meds:** {len(item['entities']['medications'])}")
        else:
            st.info("No recent verifications")
    
    # Verification Results
    if verify_button and prescription_text:
        st.divider()
        st.subheader("📋 Verification Results")
        
        with st.spinner("🔍 Analyzing prescription..."):
            # Extract entities
            entities = extract_prescription_entities(prescription_text)
            
            # Check interactions
            interactions = check_drug_interactions(entities["medications"])
            
            # Validate dosages
            dosage_warnings = validate_dosages(entities["medications"], entities["dosages"])
            
            # AI Analysis
            granite_analysis = ""
            if enable_ai_analysis and st.session_state.model_loaded:
                with st.spinner("🤖 Running IBM Granite AI analysis..."):
                    granite_analysis = analyze_with_granite(
                        prescription_text,
                        st.session_state.tokenizer,
                        st.session_state.model
                    )
            else:
                granite_analysis = "AI analysis not enabled or model not loaded."
            
            # Calculate risk score
            risk_score = calculate_risk_score(interactions, dosage_warnings, granite_analysis)
            
            # Determine risk level
            if risk_score < 30:
                risk_level = "LOW"
                risk_class = "risk-low"
            elif risk_score < 60:
                risk_level = "MEDIUM"
                risk_class = "risk-medium"
            else:
                risk_level = "HIGH"
                risk_class = "risk-high"
            
            # Generate recommendations
            recommendations = generate_recommendations(risk_score, interactions, dosage_warnings, entities["medications"])
            
            # Store in history
            verification_data = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "prescription": prescription_text,
                "entities": entities,
                "interactions": interactions,
                "dosage_warnings": dosage_warnings,
                "granite_analysis": granite_analysis,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "recommendations": recommendations
            }
            
            if auto_save:
                st.session_state.verification_history.append(verification_data)
            
            # Display Results
            col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
            
            with col_r2:
                st.markdown(f'<div class="{risk_class}">RISK SCORE: {risk_score}/100<br>{risk_level} RISK</div>', unsafe_allow_html=True)
            
            # Results tabs
            result_tab1, result_tab2, result_tab3, result_tab4, result_tab5 = st.tabs([
                "📊 Overview",
                "💊 Medications",
                "⚠️ Warnings",
                "🤖 AI Analysis",
                "📄 Report"
            ])
            
            with result_tab1:
                col_o1, col_o2 = st.columns(2)
                
                with col_o1:
                    st.markdown("### 👤 Patient Information")
                    st.write(f"**Name:** {entities.get('patient_name') or 'Not specified'}")
                    st.write(f"**Date:** {entities.get('date') or 'Not specified'}")
                    st.write(f"**Doctor:** {entities.get('doctor_name') or 'Not specified'}")
                    
                    st.markdown("### 📊 Statistics")
                    st.metric("Medications Identified", len(entities['medications']))
                    st.metric("Drug Interactions", len(interactions))
                    st.metric("Dosage Warnings", len(dosage_warnings))
                
                with col_o2:
                    st.markdown("### 💡 Recommendations")
                    for rec in recommendations:
                        if "CRITICAL" in rec or "🚨" in rec:
                            st.markdown(f'<div class="critical-box">{rec}</div>', unsafe_allow_html=True)
                        elif "⚠️" in rec:
                            st.markdown(f'<div class="warning-box">{rec}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="info-box">{rec}</div>', unsafe_allow_html=True)
            
            with result_tab2:
                st.markdown("### 💊 Identified Medications")
                if entities['medications']:
                    for me