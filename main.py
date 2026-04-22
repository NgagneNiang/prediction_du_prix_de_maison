import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Configuration de la page
st.set_page_config(
    page_title="Prédiction de Salaire",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CSS personnalisé ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,300;14..32,400;14..32,600;14..32,700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e9edf2 100%);
    }
    
    .main-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(2px);
        border-radius: 28px;
        padding: 2rem;
        box-shadow: 0 20px 35px -10px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.5);
        margin-bottom: 1.5rem;
    }
    
    h1 {
        font-weight: 700 !important;
        background: linear-gradient(120deg, #1E2A5E, #2E4A7A);
        background-clip: text;
        -webkit-background-clip: text;
        color: transparent !important;
        font-size: 2.5rem !important;
        margin-bottom: 0.25rem !important;
    }
    
    .subtitle {
        color: #4A5B6E;
        font-size: 1rem;
        margin-bottom: 2rem;
        border-left: 4px solid #4A90E2;
        padding-left: 1rem;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #1E2A5E, #2E4A7A);
        color: white;
        border: none;
        border-radius: 40px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(30, 42, 94, 0.2);
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(30, 42, 94, 0.3);
        background: linear-gradient(90deg, #2E4A7A, #1E2A5E);
    }
    
    .stSlider > div > div > div {
        background-color: #4A90E2 !important;
    }
    
    .result-card {
        background: linear-gradient(135deg, #1E2A5E, #2E4A7A);
        border-radius: 28px;
        padding: 1.5rem;
        text-align: center;
        color: white;
        box-shadow: 0 15px 30px -10px rgba(0,0,0,0.2);
    }
    .salary-value {
        font-size: 3rem;
        font-weight: 800;
        margin: 0.5rem 0;
        letter-spacing: -0.02em;
    }
    .salary-label {
        font-size: 1rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .footer {
        text-align: center;
        margin-top: 3rem;
        font-size: 0.8rem;
        color: #6C7A8E;
    }
    
    .info-text {
        background: #eef2f7;
        border-radius: 16px;
        padding: 0.5rem 1rem;
        font-size: 0.85rem;
        color: #2c3e66;
    }
    
    @media (max-width: 768px) {
        .salary-value { font-size: 2.2rem; }
        .main-card { padding: 1rem; }
    }
</style>
""", unsafe_allow_html=True)

# --- Chargement du modèle ---
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model.pkl')
        return model, None
    except FileNotFoundError:
        return None, "Fichier 'model.pkl' introuvable. Veuillez placer votre modèle dans le répertoire courant."
    except Exception as e:
        return None, f"Erreur lors du chargement : {str(e)}"

model, error = load_model()

# --- Interface principale ---
st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown('<h1>💰 Prédiction de salaire</h1>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Estimez votre rémunération en fonction de vos années d\'expérience — modèle basé sur des données réelles</div>', unsafe_allow_html=True)

left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    st.markdown("### 📅 Années d'expérience")
    
    # Curseur pour les années d'expérience (ajustez min/max selon vos données)
    experience = st.slider(" ", min_value=0.0, max_value=15.0, value=5.0, step=0.5, label_visibility="collapsed")
    
    st.markdown(f"""
    <div style="background:#f0f2f6; border-radius:20px; padding:0.75rem 1rem; margin-top:-0.5rem; text-align:center;">
        <span style="font-weight:600; font-size:1.2rem;">Expérience : {experience} an(s)</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    predict_button = st.button("✨ Prédire le salaire", width='stretch')
    
    st.markdown("""
    <div class="info-text" style="margin-top:1.5rem;">
        📊 <strong>À propos</strong> : Ce modèle estime le salaire annuel (en euros) 
        en fonction des années d'expérience professionnelle. Les données d'entraînement couvrent de 0 à 15 ans d'expérience.
    </div>
    """, unsafe_allow_html=True)

with right_col:
    if error:
        st.error(error)
        st.stop()
    
    if predict_button or 'last_prediction' not in st.session_state:
        input_exp = np.array([[experience]])
        prediction = model.predict(input_exp)[0]
        st.session_state.last_prediction = prediction
        st.session_state.last_experience = experience
    else:
        prediction = st.session_state.get('last_prediction', 0)
        experience = st.session_state.get('last_experience', 5.0)
    
    st.markdown(f"""
    <div class="result-card">
        <div class="salary-label">Salaire estimé</div>
        <div class="salary-value">{prediction:,.2f} €</div>
        <div style="font-size:0.85rem; opacity:0.8;">par an (brut)</div>
    </div>
    """, unsafe_allow_html=True)
    
    if prediction > 0:
        max_salary = 150000  # à ajuster selon vos données
        percent = min(100, (prediction / max_salary) * 100)
        st.markdown(f"""
        <div style="margin-top: 1rem;">
            <div style="background:#e0e4e8; border-radius:20px; height:8px; width:100%;">
                <div style="background:#4A90E2; width:{percent}%; height:8px; border-radius:20px;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; margin-top:0.3rem; font-size:0.7rem; color:#5a6e82;">
                <span>0</span>
                <span>{max_salary//1000}k €</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# --- Graphique : salaire prédit en fonction des années d'expérience ---
st.markdown('<div class="main-card">', unsafe_allow_html=True)
st.markdown("### 📈 Tendance salariale selon l'expérience")

if model is not None:
    # Génération des prédictions pour des années d'expérience de 0 à 15 (par pas de 0.1)
    exp_range = np.arange(0, 15.1, 0.1).reshape(-1, 1)
    preds_range = model.predict(exp_range)
    
    df = pd.DataFrame({
        'Années d\'expérience': exp_range.flatten(),
        'Salaire estimé (€)': preds_range
    })
    
    fig = px.line(df, x='Années d\'expérience', y='Salaire estimé (€)', 
                  title='Courbe de prédiction du modèle',
                  labels={'Salaire estimé (€)': 'Salaire annuel (€)', 'Années d\'expérience': 'Années d\'expérience'},
                  template='plotly_white',
                  line_shape='spline')
    
    fig.update_traces(line=dict(color='#2E4A7A', width=3), 
                      marker=dict(size=4, color='#4A90E2'))
    fig.update_layout(
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif", size=12),
        title_font=dict(size=16, weight='bold'),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    
    if 'last_experience' in st.session_state:
        current_exp = st.session_state.last_experience
        current_salary = st.session_state.last_prediction
        fig.add_trace(go.Scatter(
            x=[current_exp],
            y=[current_salary],
            mode='markers',
            marker=dict(size=14, color='#FF6B6B', symbol='circle', line=dict(width=2, color='white')),
            name='Votre sélection',
            hovertemplate=f'Expérience: {current_exp} an(s)<br>Salaire: {current_salary:,.0f} €<extra></extra>'
        ))
    
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    
    # Interprétation
    if len(preds_range) > 1:
        delta = preds_range[-1] - preds_range[0]
        st.markdown(f"""
        <div style="background:#f0f4fa; border-radius:16px; padding:0.75rem; margin-top:1rem; text-align:center; font-size:0.9rem;">
        📌 Entre 0 et 15 ans d'expérience, le salaire estimé varie de <strong>{preds_range[0]:,.0f} €</strong> à <strong>{preds_range[-1]:,.0f} €</strong> 
        (soit une évolution de {delta:+,.0f} €).
        </div>
        """, unsafe_allow_html=True)
else:
    st.warning("Modèle non chargé. Impossible d'afficher le graphique.")

st.markdown('</div>', unsafe_allow_html=True)

# --- Footer ---
st.markdown("""
<div class="footer">
    ✨ Application prédictive — modèle entraîné sur des données réelles (YearsExperience → Salary) | Design élégant & responsive
</div>
""", unsafe_allow_html=True)