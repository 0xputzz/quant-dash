CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Inter:wght@300;400;500;600;700&display=swap');
    
    :root {
        --bg-primary: #0E1117;
        --bg-secondary: #161B22;
        --bg-card: #1C2128;
        --border: #30363D;
        --text-primary: #E6EDF3;
        --text-secondary: #8B949E;
        --accent-green: #00FF88;
        --accent-red: #FF4757;
        --accent-blue: #1E90FF;
        --accent-yellow: #FFC107;
        --accent-purple: #A855F7;
        --accent-cyan: #00D4FF;
    }
    
    /* Force dark theme */
    .stApp {
        background-color: var(--bg-primary);
    }
    
    /* Override Streamlit defaults */
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 0rem;
        max-width: 100%;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }
    
    h1 { font-size: 1.8rem !important; }
    h2 { font-size: 1.4rem !important; }
    h3 { font-size: 1.15rem !important; }
    
    /* Metric cards */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem !important;
        transition: border-color 0.2s;
    }
    [data-testid="stMetric"]:hover {
        border-color: var(--accent-blue);
    }
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 600 !important;
        font-size: 1.4rem !important;
    }
    [data-testid="stMetricLabel"] {
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-size: 0.7rem !important;
    }
    [data-testid="stMetricDelta"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.85rem !important;
    }
    
    /* DataFrame styling */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: var(--accent-blue) !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        opacity: 0.9;
        transform: translateY(-1px);
    }
    
    /* Selectbox and inputs */
    [data-baseweb="select"] {
        background: var(--bg-card) !important;
    }
    .stTextInput > div > div > input {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: 6px !important;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: var(--text-primary) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-secondary);
        border-radius: 8px;
        padding: 4px;
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--text-secondary);
        border-radius: 6px;
        padding: 8px 16px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: var(--bg-card) !important;
        color: var(--accent-blue) !important;
    }
    
    /* Signal badges */
    .signal-buy {
        background: rgba(0, 200, 83, 0.15);
        color: var(--buy);
        padding: 2px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    .signal-sell {
        background: rgba(255, 23, 68, 0.15);
        color: var(--sell);
        padding: 2px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    .signal-neutral {
        background: rgba(255, 193, 7, 0.15);
        color: var(--neutral);
        padding: 2px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    
    /* Card */
    .quant-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--text-secondary); }
    
    /* Divider */
    hr {
        border-color: var(--border) !important;
    }
    
    /* Tooltips */
    .stTooltipContent {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
    }
    
    /* Plotly chart backgrounds */
    .js-plotly-plot .plotly .main-svg {
        background: transparent !important;
    }
    
    /* Code blocks */
    code {
        font-family: 'JetBrains Mono', monospace !important;
        background: var(--bg-card) !important;
    }
</style>
"""


def apply_theme():
    import streamlit as st
    st.set_page_config(
        page_title="Quant Terminal",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str = None, delta_style: str = "normal"):
    import streamlit as st
    delta_color = "normal"
    if delta_style == "inverse":
        delta_color = "inverse"
    elif delta_style == "off":
        delta_color = "off"
    st.metric(label=label, value=value, delta=delta, delta_color=delta_color)


def signal_badge(signal_type: str) -> str:
    if signal_type == "buy":
        return '<span class="signal-buy">BUY</span>'
    elif signal_type == "sell":
        return '<span class="signal-sell">SELL</span>'
    return '<span class="signal-neutral">NEUTRAL</span>'


def gradient_color(value: float, min_val: float = 0, max_val: float = 100) -> str:
    ratio = (value - min_val) / (max_val - min_val) if max_val > min_val else 0.5
    ratio = max(0, min(1, ratio))
    if ratio > 0.5:
        r = int(255 * (1 - ratio) * 2)
        g = 255
    else:
        r = 255
        g = int(255 * ratio * 2)
    return f"rgb({r}, {g}, 50)"