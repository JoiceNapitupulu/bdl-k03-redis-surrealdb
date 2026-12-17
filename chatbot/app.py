"""Streamlit Web UI for Hybrid GraphRAG Academic & Curriculum Advisor Chatbot."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from chatbot.dataset import find_kaggle_csv
from chatbot.engine import AdvisorResponse, HybridGraphRAGAdvisor
from chatbot.ingest import ingest_all

st.set_page_config(
    page_title="Hybrid GraphRAG Advisor (Redis 8 + SurrealDB 4)",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    .badge-hit {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #10B981;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-miss {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: #F5F3FF;
        color: #5B21B6;
        border: 1px solid #8B5CF6;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-meta {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        font-size: 0.80rem;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_advisor() -> HybridGraphRAGAdvisor:
    return HybridGraphRAGAdvisor()


advisor = get_advisor()

if "session_id" not in st.session_state:
    st.session_state.session_id = f"stu_{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: System Telemetry, Controls & Dataset Info
with st.sidebar:
    st.header("Architecture Telemetry")
    health = advisor.health()

    col1, col2 = st.columns(2)
    col1.metric("Redis 8.12", "Online" if health["redis_ok"] else "Offline")
    col2.metric("SurrealDB 4", "Online" if health["surreal_ok"] else "Offline")

    col3, col4 = st.columns(2)
    col3.metric("Courses (Surreal)", health["courses_indexed"])
    col4.metric("Cached (Redis)", health["cached_queries"])

    llm_status = "Gemini API Active" if health["gemini_configured"] else "Offline Synthesis (Free)"
    st.caption(f"Synthesis mode: **{llm_status}**")

    st.divider()
    st.subheader("Query Controls")
    difficulty_filter = st.selectbox(
        "Difficulty Filter (SurrealDB)",
        options=["All", "Beginner", "Intermediate", "Advanced"],
        index=0,
    )
    sim_threshold = st.slider(
        "Redis Semantic Cache Threshold",
        min_value=0.70,
        max_value=0.99,
        value=0.88,
        step=0.01,
        help="Minimum cosine similarity to serve a cached response directly from Redis HNSW.",
    )

    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("Clear Cache", use_container_width=True):
        n_del = advisor.clear_cache()
        st.success(f"Cleared {n_del} cached entries.")
        st.rerun()
    if c_btn2.button("Re-Ingest DB", use_container_width=True):
        with st.spinner("Ingesting catalog into SurrealDB + Redis..."):
            stats = ingest_all()
            st.cache_resource.clear()
        st.success(f"Ingested {stats['courses']} courses ({stats['edges_teaches']} teaches edges).")
        st.rerun()

    st.divider()
    st.subheader("Redis Session Memory (TTL)")
    sess_turns, sess_ttl = advisor.get_session_history(st.session_state.session_id)
    st.caption(f"Session `{st.session_state.session_id}` | TTL: **{sess_ttl}s** | Turns: **{len(sess_turns)}**")
    if sess_turns:
        for t in sess_turns[-4:]:
            preview = t["text"][:65] + ("..." if len(t["text"]) > 65 else "")
            st.text(f"[{t['role']}] {preview}")

    st.divider()
    st.subheader("Dataset Source")
    csv_found = find_kaggle_csv()
    if csv_found:
        st.success(f"Using Kaggle CSV: `{csv_found.name}`")
    else:
        st.info(
            "Using built-in 60-course curriculum catalog. To use a Kaggle dataset, drop `coursera.csv` into `chatbot/data/` and click **Re-Ingest DB**."
        )

# Main Header
st.title("🎓 Hybrid GraphRAG Academic & Curriculum Advisor")
st.caption(
    "Polyglot Persistence Demo — **Redis 8.12.2** (Rate Limiter, TTL Session Memory, HNSW Semantic Cache) + "
    "**SurrealDB v4.1.0** (Document Store, HNSW Vector Store, Native `RELATE` Knowledge Graph)"
)

# Quick-try prompt buttons
st.markdown("**Try sample curriculum questions (click twice to observe Redis Semantic Cache HIT!):**")
q_cols = st.columns(3)
sample_prompts = [
    "I know Python and SQL, what NoSQL and GraphRAG courses should I take next?",
    "Recommend beginner courses on Redis caching and Docker containers",
    "Which advanced courses cover HNSW vector search and LLM evaluation?",
]
clicked_prompt = None
for idx, sp in enumerate(sample_prompts):
    if q_cols[idx].button(sp, use_container_width=True, key=f"sample_{idx}"):
        clicked_prompt = sp

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "meta" in msg:
            m: AdvisorResponse = msg["meta"]
            if m.cache_hit:
                st.markdown(
                    f'<span class="badge-hit">CACHE HIT (Redis HNSW)</span>'
                    f'<span class="badge-meta">Total: {m.total_ms} ms</span>'
                    f'<span class="badge-meta">Redis: {m.redis_ms} ms</span>'
                    f'<span class="badge-meta">Similarity: {m.similarity}</span>'
                    f'<span class="badge-meta">LLM: Bypassed</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<span class="badge-miss">CACHE MISS (SurrealDB GraphRAG)</span>'
                    f'<span class="badge-meta">Total: {m.total_ms} ms</span>'
                    f'<span class="badge-meta">SurrealDB: {m.surreal_ms} ms</span>'
                    f'<span class="badge-meta">Redis: {m.redis_ms} ms</span>'
                    f'<span class="badge-meta">Mode: {m.llm_mode}</span>',
                    unsafe_allow_html=True,
                )
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg and (msg["meta"].graph_paths or msg["meta"].courses):
            with st.expander("Inspect SurrealDB GraphRAG Paths & Retrieved Courses"):
                if msg["meta"].matched_cached_query:
                    st.caption(f"Matched cached query in Redis: *\"{msg['meta'].matched_cached_query}\"*")
                if msg["meta"].graph_paths:
                    st.markdown("**Graph Traversal (`RELATE` edges):**")
                    for gp in msg["meta"].graph_paths[:8]:
                        st.code(gp, language="text")
                if msg["meta"].courses:
                    st.markdown("**Top Retrieved Courses:**")
                    for c in msg["meta"].courses:
                        st.markdown(
                            f"- **{c['title']}** ({c['university']} · `{c['difficulty']}` · ★ {c['rating']}) "
                            f"— Sim: `{c.get('similarity')}`"
                        )

user_input = st.chat_input("Ask about courses, skills, prerequisites, or study paths...")
prompt = clicked_prompt or user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("Querying Redis Hot Layer & SurrealDB GraphRAG..."):
        resp = advisor.ask(
            query=prompt,
            session_id=st.session_state.session_id,
            difficulty_filter=difficulty_filter,
            sim_threshold=sim_threshold,
        )
    st.session_state.messages.append({"role": "assistant", "content": resp.answer, "meta": resp})
    st.rerun()
