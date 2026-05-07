from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Movie Extractor", page_icon="🎬", layout="centered")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background: #0a0a0a;
    color: #d4cfc5;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 3rem; padding-bottom: 2rem; max-width: 700px; }

/* ── Header ── */
.page-header {
    margin-bottom: 2.5rem;
}
.page-header h1 {
    font-family: 'Cormorant Garamond', serif;
    font-size: 3rem;
    font-weight: 700;
    color: #f0ece0;
    letter-spacing: -1px;
    margin: 0 0 4px;
    line-height: 1.1;
}
.page-header p {
    font-size: 0.72rem;
    color: #555;
    margin: 0;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
.accent-line {
    width: 48px;
    height: 2px;
    background: #c8a96e;
    margin: 14px 0 10px;
}

/* ── Textarea ── */
.stTextArea label {
    font-size: 0.72rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #666 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.stTextArea textarea {
    background: #111 !important;
    border: 1px solid #222 !important;
    border-radius: 10px !important;
    color: #d4cfc5 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.83rem !important;
    line-height: 1.7 !important;
    caret-color: #c8a96e;
}
.stTextArea textarea:focus {
    border-color: #c8a96e !important;
    box-shadow: 0 0 0 1px #c8a96e22 !important;
}

/* ── Button ── */
.stButton button {
    background: #c8a96e !important;
    color: #0a0a0a !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    padding: 0.55rem 2rem !important;
    transition: opacity 0.15s !important;
}
.stButton button:hover { opacity: 0.85 !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #c8a96e !important; }

/* ── Result card ── */
.result-card {
    background: #111;
    border: 1px solid #1e1e1e;
    border-radius: 12px;
    padding: 1.6rem 1.8rem;
    margin-top: 1.8rem;
}
.result-label {
    font-size: 0.68rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #c8a96e;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.result-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e1e1e;
}
.result-content {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
    line-height: 1.95;
    color: #c8c3b5;
    white-space: pre-wrap;
}

/* ── Error ── */
.err-box {
    background: #1a0c0c;
    border: 1px solid #5a1a1a;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 0.8rem;
    color: #e08080;
    margin-top: 1rem;
}

/* ── Footer ── */
.footer {
    text-align: center;
    font-size: 0.65rem;
    color: #333;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)

# ── Model & prompt (cached) ───────────────────────────────────────────────────
@st.cache_resource
def get_chain():
    model = init_chat_model("google_genai:gemini-2.5-flash-lite")

    prompt = ChatPromptTemplate.from_messages([
        ("system",
        """You are an expert information extraction assistant.
    Your task:
    Your job is to extract structured data from media-related paragraphs accurately and concisely.
    
    Rules:
    - DO NOT add explanations
    - DO NOT add extra commentary
    - Follow the exact format
    - if information is missing write NULL
    - keep summary short (2-3 lines maximum)
    - DO NOT guess unknown facts

    Output Format:
    Movie Title:
    Release Year:
    Genre:
    Director:
    Main Cast:
    Setting/Location:
    Plot:
    Themes:
    Ratings:
    Notable Features:

    Short Summary:
    """),
        ("human",
        """
    Extract the following information from the paragraph below:
    {paragraph}
    """)
    ])

    return prompt | model

chain = get_chain()

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <h1>🎬 Movie Extractor</h1>
    <div class="accent-line"></div>
    <p>Paste a movie description · extract structured info instantly</p>
</div>
""", unsafe_allow_html=True)

para = st.text_area(
    "Movie description",
    placeholder="Paste your movie paragraph here...",
    height=180,
)

if st.button("Extract Info"):
    if not para.strip():
        st.markdown('<div class="err-box">Please enter a movie description first.</div>', unsafe_allow_html=True)
    else:
        with st.spinner("Extracting..."):
            response = chain.invoke({"paragraph": para})

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Extracted information</div>
            <div class="result-content">{response.content}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('<div class="footer">powered by gemini-2.5-flash-lite · langchain</div>', unsafe_allow_html=True)