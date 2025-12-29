import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# Set matplotlib style untuk visualisasi yang lebih baik
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 10

st.set_page_config(
    page_title="TA-13 Lotka–Volterra (COVID-19)", 
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📊",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "Model Lotka-Volterra untuk Analisis COVID-19"
    }
)

# Custom CSS untuk styling modern dan menarik
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main Header dengan animasi gradient */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-size: 200% 200%;
        animation: gradientShift 8s ease infinite;
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        animation: rotate 20s linear infinite;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes rotate {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.8rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        position: relative;
        z-index: 1;
        letter-spacing: -0.5px;
    }
    
    .main-header p {
        color: rgba(255, 255, 255, 0.95);
        margin: 0.8rem 0 0 0;
        font-size: 1.2rem;
        font-weight: 300;
        position: relative;
        z-index: 1;
    }
    
    /* Info Box dengan glassmorphism effect */
    .info-box {
        background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(245,247,250,0.9) 100%);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 15px;
        border-left: 6px solid #667eea;
        margin: 1.5rem 0;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.08);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .info-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.15);
    }
    
    .info-box h3 {
        color: #667eea;
        margin-top: 0;
        font-weight: 600;
        font-size: 1.3rem;
    }
    
    .info-box p {
        margin: 0.8rem 0;
        line-height: 1.8;
        color: #333;
    }
    
    /* Metric Cards dengan efek neumorphism */
    .metric-card {
        background: linear-gradient(145deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 8px 8px 16px rgba(0, 0, 0, 0.08), -8px -8px 16px rgba(255, 255, 255, 0.8);
        margin: 0.8rem 0;
        transition: all 0.3s ease;
        border: 1px solid rgba(102, 126, 234, 0.1);
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 12px 12px 24px rgba(0, 0, 0, 0.12), -12px -12px 24px rgba(255, 255, 255, 0.9);
    }
    
    /* Button dengan efek modern */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2.5rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .stButton>button::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.3);
        transform: translate(-50%, -50%);
        transition: width 0.6s, height 0.6s;
    }
    
    .stButton>button:hover::before {
        width: 300px;
        height: 300px;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px) scale(1.02);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5);
    }
    
    .stButton>button:active {
        transform: translateY(-1px) scale(0.98);
    }
    
    /* Sidebar dengan gradient modern */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f8f9fa 100%);
        box-shadow: 2px 0 10px rgba(0, 0, 0, 0.05);
    }
    
    /* Heading styles */
    h2, h3 {
        color: #667eea;
        font-weight: 600;
        letter-spacing: -0.3px;
    }
    
    h2 {
        font-size: 1.8rem;
        margin-top: 1.5rem;
    }
    
    h3 {
        font-size: 1.4rem;
    }
    
    /* Input fields styling */
    .stSelectbox>div>div>select,
    .stNumberInput>div>div>input,
    .stSlider>div>div>div {
        border-radius: 10px;
        border: 2px solid rgba(102, 126, 234, 0.2);
        transition: all 0.3s ease;
    }
    
    .stSelectbox>div>div>select:focus,
    .stNumberInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Slider styling */
    .stSlider>div>div>div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Metric containers */
    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
        font-weight: 600;
        color: #667eea;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        color: #666;
        font-weight: 500;
    }
    
    /* Success/Error/Info boxes */
    .stSuccess {
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 12px rgba(0, 200, 83, 0.2);
    }
    
    .stError {
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 12px rgba(244, 67, 54, 0.2);
    }
    
    .stInfo {
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 12px rgba(33, 150, 243, 0.2);
        background: linear-gradient(135deg, rgba(33, 150, 243, 0.1) 0%, rgba(33, 150, 243, 0.05) 100%);
    }
    
    /* File uploader styling */
    .stFileUploader>div {
        border-radius: 12px;
        border: 2px dashed rgba(102, 126, 234, 0.3);
        transition: all 0.3s ease;
    }
    
    .stFileUploader>div:hover {
        border-color: #667eea;
        background: rgba(102, 126, 234, 0.05);
    }
    
    /* Caption styling */
    .stCaption {
        color: #888;
        font-size: 0.85rem;
    }
    
    /* Divider styling */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent 0%, #667eea 50%, transparent 100%);
        margin: 2rem 0;
    }
    
    /* Smooth scrolling */
    html {
        scroll-behavior: smooth;
    }
    
    /* Loading spinner enhancement */
    .stSpinner>div {
        border-color: #667eea transparent transparent transparent;
    }
</style>
""", unsafe_allow_html=True)

# Header dengan gradient
st.markdown("""
<div class="main-header">
    <h1>📊 TA-13 — Model Lotka–Volterra (COVID-19)</h1>
    <p>Pemodelan Predator–Prey dengan Dataset COVID-19</p>
</div>
""", unsafe_allow_html=True)

# Info box dengan styling
st.markdown("""
<div class="info-box">
    <h3 style="color: #667eea; margin-top: 0;">📋 Pemetaan Variabel</h3>
    <p><strong>🦌 x(t)</strong> = Kasus baru harian (new confirmed) → proxy <em>prey</em></p>
    <p><strong>🐺 y(t)</strong> = Removal harian = sembuh + meninggal (new recovered + new deaths) → proxy <em>predator</em></p>
    <p style="margin-bottom: 0;"><em>Catatan: Ini pendekatan interaksi 2 variabel untuk kebutuhan tugas.</em></p>
</div>
""", unsafe_allow_html=True)

DEFAULT_PATH = "covid_19_clean_complete.csv"


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


def simulate_lv(params, t_eval, x0, y0):
    alpha, beta, delta, gamma = params
    alpha = max(alpha, 1e-9)
    beta = max(beta, 1e-9)
    delta = max(delta, 1e-9)
    gamma = max(gamma, 1e-9)

    sol = solve_ivp(
        fun=lambda tt, zz: lotka_volterra(tt, zz, alpha, beta, delta, gamma),
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=[x0, y0],
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-9,
    )
    xs = np.clip(sol.y[0], 0, None)
    ys = np.clip(sol.y[1], 0, None)
    return xs, ys


def rmse(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def make_daily_series(df: pd.DataFrame, country: str) -> pd.DataFrame:
    ts = (
        df[df["Country/Region"] == country]
        .groupby("Date", as_index=False)[["Confirmed", "Deaths", "Recovered", "Active"]]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    for c in ["Confirmed", "Deaths", "Recovered", "Active"]:
        ts[c] = ts[c].fillna(0)

    ts["new_confirmed"] = ts["Confirmed"].diff().fillna(0)
    ts["new_deaths"] = ts["Deaths"].diff().fillna(0)
    ts["new_recovered"] = ts["Recovered"].diff().fillna(0)

    for c in ["new_confirmed", "new_deaths", "new_recovered"]:
        ts[c] = ts[c].clip(lower=0)

    ts["x_raw"] = ts["new_confirmed"]
    ts["y_raw"] = ts["new_recovered"] + ts["new_deaths"]

    ts = ts[(ts["x_raw"] > 0) | (ts["y_raw"] > 0)].reset_index(drop=True)
    return ts


# Sidebar dengan styling modern dan menarik
with st.sidebar:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 1.5rem; border-radius: 15px; margin-bottom: 1.5rem;
                box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3); text-align: center;'>
        <h3 style='color: white; margin: 0; font-weight: 600;'>⚙️ Kontrol Panel</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📁 Input Data")
    uploaded = st.file_uploader(
        "Upload CSV (opsional)", 
        type=["csv"],
        help="Upload file CSV COVID-19 atau gunakan file lokal"
    )
    st.markdown("""
    <div style='background: rgba(102, 126, 234, 0.1); padding: 0.8rem; 
                border-radius: 8px; margin-top: 0.5rem; font-size: 0.85rem;'>
        💡 Jika tidak upload, app akan pakai file lokal: <strong>covid_19_clean_complete.csv</strong>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### ⚙️ Pengaturan")
    scale = st.number_input(
        "Skala (bagi x & y)", 
        min_value=1.0, 
        value=1000.0, 
        step=100.0,
        help="Skala untuk normalisasi data"
    )
    
    st.markdown("---")
    
    st.markdown("### 🎛️ Parameter LV (Manual)")
    st.markdown("""
    <div style='background: rgba(102, 126, 234, 0.1); padding: 0.8rem; 
                border-radius: 8px; margin-bottom: 1rem; font-size: 0.85rem;'>
        Atur parameter Lotka-Volterra secara manual untuk eksperimen
    </div>
    """, unsafe_allow_html=True)
    alpha = st.slider("α (alpha)", 0.0001, 5.0, 1.0, 0.0001, help="Tingkat pertumbuhan prey")
    beta = st.slider("β (beta)", 0.0001, 5.0, 0.10, 0.0001, help="Tingkat predasi")
    delta = st.slider("δ (delta)", 0.0001, 5.0, 0.075, 0.0001, help="Tingkat konversi prey ke predator")
    gamma = st.slider("γ (gamma)", 0.0001, 5.0, 1.5, 0.0001, help="Tingkat kematian predator")
    
    st.markdown("---")
    
    st.markdown("### 🤖 Auto Fit")
    maxiter = st.number_input(
        "Max Iterations", 
        min_value=50, 
        value=250, 
        step=50,
        help="Jumlah iterasi maksimal untuk optimisasi"
    )
    do_fit = st.button("🚀 Jalankan Auto Fit (Optimisasi RMSE)", use_container_width=True)
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 1rem; color: #888; font-size: 0.8rem;'>
        Made with ❤️ using Streamlit
    </div>
    """, unsafe_allow_html=True)


# Load data
if uploaded is not None:
    df = pd.read_csv(uploaded)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
else:
    if not os.path.exists(DEFAULT_PATH):
        st.error("File covid_19_clean_complete.csv tidak ditemukan. Taruh di folder yang sama atau upload lewat sidebar.")
        st.stop()
    df = load_data(DEFAULT_PATH)

# Country picker dengan styling lebih menarik
st.markdown("""
<div style='background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(240, 147, 251, 0.1) 100%);
            padding: 1.5rem; border-radius: 15px; margin: 1.5rem 0;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);'>
    <h3 style='color: #667eea; margin-top: 0; margin-bottom: 1rem; font-weight: 600;'>
        🌍 Pilih Negara & Rentang Waktu
    </h3>
</div>
""", unsafe_allow_html=True)

col_country, col_date = st.columns([1, 1])

countries = sorted(df["Country/Region"].dropna().unique().tolist())
default_idx = countries.index("Indonesia") if "Indonesia" in countries else 0

with col_country:
    country = st.selectbox("📍 Negara", countries, index=default_idx, help="Pilih negara untuk dianalisis")

ts = make_daily_series(df, country)
if len(ts) < 10:
    st.error("⚠️ Data terlalu sedikit setelah preprocessing. Coba negara lain.")
    st.stop()

min_d = ts["Date"].min().date()
max_d = ts["Date"].max().date()

with col_date:
    d1, d2 = st.date_input("📅 Rentang Tanggal", value=(min_d, max_d), min_value=min_d, max_value=max_d, help="Pilih rentang tanggal untuk analisis")

tsw = ts[(ts["Date"].dt.date >= d1) & (ts["Date"].dt.date <= d2)].reset_index(drop=True)
if len(tsw) < 10:
    st.warning("⚠️ Rentang tanggal terlalu sempit. Perlebar rentang.")
    st.stop()

t = np.arange(len(tsw), dtype=float)
x_obs = tsw["x_raw"].to_numpy(float) / float(scale)
y_obs = tsw["y_raw"].to_numpy(float) / float(scale)

x0 = float(max(x_obs[0], 1e-6))
y0 = float(max(y_obs[0], 1e-6))

p_best = np.array([alpha, beta, delta, gamma], dtype=float)
status = "Manual"

# Auto fit dengan loading indicator
if do_fit:
    with st.spinner("🔄 Menjalankan optimisasi parameter... Mohon tunggu..."):
        dx = np.diff(x_obs)
        dy = np.diff(y_obs)

        x_mid = x_obs[:-1]
        y_mid = y_obs[:-1]
        xy = x_mid * y_mid

        A1 = np.column_stack([x_mid, -xy])
        coef1, *_ = np.linalg.lstsq(A1, dx, rcond=None)
        a0, b0 = float(max(coef1[0], 1e-6)), float(max(coef1[1], 1e-6))

        A2 = np.column_stack([xy, -y_mid])
        coef2, *_ = np.linalg.lstsq(A2, dy, rcond=None)
        d0, g0 = float(max(coef2[0], 1e-6)), float(max(coef2[1], 1e-6))

        p0 = np.array([a0, b0, d0, g0], dtype=float)

        def objective(log_params):
            params = np.exp(log_params)
            try:
                xs, ys = simulate_lv(params, t, x0, y0)
                return rmse(xs, x_obs) + rmse(ys, y_obs)
            except Exception:
                return 1e9

        res = minimize(
            objective,
            np.log(p0),
            method="L-BFGS-B",
            options={"maxiter": int(maxiter)},
        )

        if res.success:
            p_best = np.exp(res.x)
            status = "Auto Fit (success)"
            st.success("✅ Optimisasi berhasil! Parameter telah dioptimasi.")
        else:
            status = f"Auto Fit gagal: {res.message} (pakai manual)"
            st.warning(f"⚠️ {status}")

# Simulate
x_sim, y_sim = simulate_lv(p_best, t, x0, y0)

# Layout dengan styling modern
st.markdown("---")
st.markdown("""
<div style='background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(240, 147, 251, 0.1) 100%);
            padding: 1.5rem; border-radius: 15px; margin: 1.5rem 0;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);'>
    <h3 style='color: #667eea; margin-top: 0; margin-bottom: 0; font-weight: 600;'>
        📈 Visualisasi & Hasil
    </h3>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 0.8])

with col1:
    st.markdown("#### 📊 Overlay Plot (Data vs Simulasi)")
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor('white')
    
    # Warna modern dengan gradient effect
    ax.plot(tsw["Date"], x_obs, "--", label="Data x(t) (Prey)", color="#667eea", 
            linewidth=2.5, alpha=0.6, marker='o', markersize=3, markevery=len(tsw)//20)
    ax.plot(tsw["Date"], x_sim, "-", label="Sim x(t) (Prey)", color="#667eea", 
            linewidth=3, alpha=0.9)
    ax.plot(tsw["Date"], y_obs, "--", label="Data y(t) (Predator)", color="#f093fb", 
            linewidth=2.5, alpha=0.6, marker='s', markersize=3, markevery=len(tsw)//20)
    ax.plot(tsw["Date"], y_sim, "-", label="Sim y(t) (Predator)", color="#f093fb", 
            linewidth=3, alpha=0.9)
    
    # Fill area untuk visualisasi yang lebih menarik
    ax.fill_between(tsw["Date"], x_obs, alpha=0.15, color="#667eea")
    ax.fill_between(tsw["Date"], y_obs, alpha=0.15, color="#f093fb")
    
    ax.set_xlabel("Tanggal", fontsize=13, fontweight="bold", color="#333")
    ax.set_ylabel("Populasi (scaled)", fontsize=13, fontweight="bold", color="#333")
    ax.set_title("Perbandingan Data Aktual vs Simulasi Model", fontsize=16, 
                fontweight="bold", pad=25, color="#667eea")
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    ax.set_facecolor('#fafafa')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#ddd')
    ax.spines['bottom'].set_color('#ddd')
    ax.legend(ncol=2, loc="upper left", framealpha=0.95, 
             fancybox=True, shadow=True, fontsize=10)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig)

with col2:
    st.markdown("#### 📋 Parameter & Metrik")
    
    # Status badge dengan styling lebih menarik
    if "success" in status.lower():
        st.markdown("""
        <div style='background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%); 
                    padding: 1rem; border-radius: 12px; color: white; 
                    box-shadow: 0 4px 12px rgba(76, 175, 80, 0.3); 
                    margin-bottom: 1.5rem; text-align: center; font-weight: 600;'>
            ✅ {status}
        </div>
        """.format(status=status), unsafe_allow_html=True)
    elif "gagal" in status.lower():
        st.markdown("""
        <div style='background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%); 
                    padding: 1rem; border-radius: 12px; color: white; 
                    box-shadow: 0 4px 12px rgba(244, 67, 54, 0.3); 
                    margin-bottom: 1.5rem; text-align: center; font-weight: 600;'>
            ❌ {status}
        </div>
        """.format(status=status), unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #2196F3 0%, #1976D2 100%); 
                    padding: 1rem; border-radius: 12px; color: white; 
                    box-shadow: 0 4px 12px rgba(33, 150, 243, 0.3); 
                    margin-bottom: 1.5rem; text-align: center; font-weight: 600;'>
            ℹ️ {status}
        </div>
        """.format(status=status), unsafe_allow_html=True)
    
    # Parameter dalam card style dengan gradient
    st.markdown("""
    <div style='background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
                padding: 1.2rem; border-radius: 12px; margin-bottom: 1rem;'>
        <h4 style='color: #667eea; margin-top: 0; margin-bottom: 1rem; font-weight: 600;'>
            🔬 Parameter Lotka-Volterra
        </h4>
    </div>
    """, unsafe_allow_html=True)
    
    param_col1, param_col2 = st.columns(2)
    
    with param_col1:
        st.metric("α (alpha)", f"{float(p_best[0]):.6f}", 
                 help="Tingkat pertumbuhan prey")
        st.metric("β (beta)", f"{float(p_best[1]):.6f}",
                 help="Tingkat predasi")
    
    with param_col2:
        st.metric("δ (delta)", f"{float(p_best[2]):.6f}",
                 help="Tingkat konversi prey ke predator")
        st.metric("γ (gamma)", f"{float(p_best[3]):.6f}",
                 help="Tingkat kematian predator")
    
    st.markdown("---")
    
    # Metrik evaluasi dengan styling
    st.markdown("""
    <div style='background: linear-gradient(135deg, rgba(240, 147, 251, 0.1) 0%, rgba(102, 126, 234, 0.1) 100%);
                padding: 1.2rem; border-radius: 12px; margin-bottom: 1rem;'>
        <h4 style='color: #f093fb; margin-top: 0; margin-bottom: 1rem; font-weight: 600;'>
            📊 Metrik Evaluasi
        </h4>
    </div>
    """, unsafe_allow_html=True)
    
    st.metric("RMSE x (Prey)", f"{rmse(x_sim, x_obs):.6f}",
             help="Root Mean Square Error untuk Prey")
    st.metric("RMSE y (Predator)", f"{rmse(y_sim, y_obs):.6f}",
             help="Root Mean Square Error untuk Predator")

# Phase Portrait di bawah dengan styling lebih menarik
st.markdown("---")
st.markdown("#### 🔄 Phase Portrait")
col_phase1, col_phase2, col_phase3 = st.columns([0.5, 2, 0.5])

with col_phase2:
    fig2, ax2 = plt.subplots(figsize=(10, 10))
    fig2.patch.set_facecolor('white')
    
    # Plot dengan styling lebih menarik
    ax2.plot(x_obs, y_obs, "--", label="Data Aktual", color="#667eea", 
            linewidth=2.5, alpha=0.6, marker='o', markersize=4, markevery=max(1, len(x_obs)//15))
    ax2.plot(x_sim, y_sim, "-", label="Simulasi LV", color="#f093fb", 
            linewidth=3, alpha=0.9)
    
    # Scatter points untuk highlight
    ax2.scatter(x_obs[0], y_obs[0], color="#667eea", s=150, 
               marker='o', zorder=5, edgecolors='white', linewidths=2, label='Start (Data)')
    ax2.scatter(x_sim[0], y_sim[0], color="#f093fb", s=150, 
               marker='s', zorder=5, edgecolors='white', linewidths=2, label='Start (Sim)')
    ax2.scatter(x_obs[-1], y_obs[-1], color="#667eea", s=150, 
               marker='*', zorder=5, edgecolors='white', linewidths=2, label='End (Data)')
    ax2.scatter(x_sim[-1], y_sim[-1], color="#f093fb", s=150, 
               marker='*', zorder=5, edgecolors='white', linewidths=2, label='End (Sim)')
    
    ax2.set_xlabel("x(t) - Prey (scaled)", fontsize=13, fontweight="bold", color="#333")
    ax2.set_ylabel("y(t) - Predator (scaled)", fontsize=13, fontweight="bold", color="#333")
    ax2.set_title("Phase Portrait: Prey vs Predator", fontsize=16, 
                 fontweight="bold", pad=25, color="#667eea")
    ax2.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    ax2.set_facecolor('#fafafa')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_color('#ddd')
    ax2.spines['bottom'].set_color('#ddd')
    ax2.legend(loc="upper right", framealpha=0.95, fancybox=True, 
              shadow=True, fontsize=10, ncol=2)
    plt.tight_layout()
    st.pyplot(fig2)

# Tips dengan styling lebih menarik
st.markdown("---")
st.markdown("""
<div style='background: linear-gradient(135deg, rgba(33, 150, 243, 0.1) 0%, rgba(102, 126, 234, 0.1) 100%);
            padding: 1.5rem; border-radius: 15px; border-left: 5px solid #2196F3;
            box-shadow: 0 4px 12px rgba(33, 150, 243, 0.15); margin: 1.5rem 0;'>
    <h4 style='color: #2196F3; margin-top: 0; margin-bottom: 0.8rem; font-weight: 600;'>
        💡 Tips & Saran
    </h4>
    <p style='margin: 0; color: #333; line-height: 1.8;'>
        Jika overlay kurang bagus, coba ubah <strong>rentang tanggal</strong>, <strong>skala</strong>, 
        atau jalankan <strong>Auto Fit</strong> untuk optimisasi otomatis parameter. 
        Parameter yang dioptimasi akan memberikan hasil yang lebih akurat dengan RMSE yang lebih rendah.
    </p>
</div>
""", unsafe_allow_html=True)
