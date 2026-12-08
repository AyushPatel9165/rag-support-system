"""Light-theme Streamlit helpdesk workbench with Home/Overview for the Support Ticket RAG API."""

from __future__ import annotations

import html
import os
from typing import Any

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# CONFIG: Endpoint URLs, timeouts, category options, and sample presets
# ---------------------------------------------------------------------------
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"
RESOLVE_ENDPOINT = f"{API_BASE_URL}/resolve"
REQUEST_TIMEOUT = 120
_NO_PROXY = {"http": None, "https": None}

CATEGORIES = [
    "All",
    "Billing",
    "Billing & Payments",
    "Login",
    "Shipping",
    "Late Delivery",
    "Technical",
    "Account",
    "Account & Auth",
    "Refund",
    "Refunds",
    "Order Cancellation",
    "Promotions & Coupons",
    "Damaged Product",
    "Wrong Item",
    "Address Change",
]

SAMPLE_COMPLAINTS = [
    ("Duplicate Charge", "My payment was deducted twice at checkout for the same order."),
    ("Delayed Order", "Mera order 2 hafte se nahi aaya, tracking update nahi ho rahi."),
    ("Refund Pending", "My refund was approved 10 days ago but has not reached my bank account."),
]

_LIGHT_HELPDESK_CSS = """
<style>
/* App canvas and header */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background-color: #F6F8FB !important;
    color: #0F172A !important;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 1.5rem !important;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #EEF2F7 !important;
    border-right: 1px solid #D9E2EC !important;
    color: #0F172A !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #0F172A !important;
}

/* Global readable typography */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp label, .stApp p, .stApp li {
    color: #0F172A;
}
.stCaption, [data-testid="stCaptionContainer"] p {
    color: #475569 !important;
}

/* Inputs, selectboxes, and expanders */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}
.stTextArea textarea:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.18) !important;
}
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE3EC !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p {
    color: #0F172A !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton > button[kind="primary"] {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #2563EB !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
}
.stButton > button:not([kind="primary"]) {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}
.stButton > button:not([kind="primary"]):hover {
    border-color: #2563EB !important;
    color: #2563EB !important;
}

/* Helpdesk cards and semantic pills */
.hd-topbar {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}
.hd-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}
.hd-subtitle {
    font-size: 0.88rem;
    color: #475569;
    margin-top: 2px;
}
.hd-card {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
    color: #0F172A;
}
.hd-reply-card {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-left: 4px solid #2563EB;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 10px;
    color: #0F172A;
    line-height: 1.55;
}
.hd-card-label {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 8px;
}
.hd-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}
.hd-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.hd-red { background: #FEE2E2; color: #991B1B; }
.hd-amber { background: #FEF3C7; color: #92400E; }
.hd-green { background: #DCFCE7; color: #166534; }
.hd-neutral { background: #EEF2F7; color: #334155; }
.hd-muted { color: #475569; font-size: 0.92rem; }

/* Overview 4-stage flow grid */
.ov-intro {
    font-size: 0.94rem;
    color: #334155;
    line-height: 1.55;
    margin-bottom: 12px;
}
.ov-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
}
.ov-step {
    background: #F8FAFC;
    border: 1px solid #DCE3EC;
    border-radius: 10px;
    padding: 11px 13px;
}
.ov-step-num {
    font-size: 0.74rem;
    font-weight: 700;
    color: #2563EB;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 3px;
}
.ov-step-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 3px;
}
.ov-step-desc {
    font-size: 0.82rem;
    color: #475569;
    line-height: 1.4;
}

/* Layered 3D visual card stack */
.stack-3d-wrap {
    perspective: 900px;
    padding: 6px 4px 10px 4px;
}
.stack-3d {
    transform-style: preserve-3d;
    display: flex;
    flex-direction: column;
    gap: 10px;
}
.stack-layer {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-radius: 12px;
    padding: 12px 15px;
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
    transform-origin: center center;
}
.stack-layer-1 {
    transform: rotateX(4deg) rotateY(-4deg) translateZ(0px);
    box-shadow: 0 6px 14px rgba(15, 23, 42, 0.06);
    border-left: 4px solid #64748B;
}
.stack-layer-2 {
    transform: rotateX(3deg) rotateY(-3deg) translateX(8px);
    box-shadow: 0 10px 22px rgba(37, 99, 235, 0.10);
    border-left: 4px solid #2563EB;
}
.stack-layer-3 {
    transform: rotateX(2deg) rotateY(-2deg) translateX(16px);
    box-shadow: 0 14px 28px rgba(22, 101, 52, 0.10);
    border-left: 4px solid #16A34A;
}
.stack-layer:hover {
    transform: rotateX(0deg) rotateY(0deg) translateY(-4px) translateX(6px);
    box-shadow: 0 16px 32px rgba(37, 99, 235, 0.16);
    border-color: #2563EB;
}
.stack-tag {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    margin-bottom: 3px;
}
.stack-heading {
    font-size: 0.94rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 2px;
}
.stack-text {
    font-size: 0.82rem;
    color: #475569;
}
</style>
"""


def _extract_complaint_from_snippet(snippet: str) -> str:
    """Extract the complaint portion from a retrieved ticket snippet."""
    if "| Resolution:" in snippet:
        part = snippet.split("| Resolution:", 1)[0].strip()
    else:
        part = snippet.strip()
    if part.startswith("Complaint:"):
        return part[len("Complaint:") :].strip()
    return part


def _confidence_pill(confidence: str) -> str:
    val = confidence.strip().lower()
    if val == "high":
        return "hd-green"
    if val == "medium":
        return "hd-amber"
    return "hd-red"


def _priority_pill(priority: str) -> str:
    val = priority.strip().lower()
    if val == "high":
        return "hd-red"
    if val == "medium":
        return "hd-amber"
    if val == "low":
        return "hd-green"
    return "hd-neutral"


def _clamp_score(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _set_preset(text: str) -> None:
    st.session_state["complaint_input"] = text


def _load_history_item(index: int) -> None:
    history = st.session_state.get("history", [])
    if 0 <= index < len(history):
        entry = history[index]
        st.session_state["complaint_input"] = entry["complaint"]
        st.session_state["last_result"] = entry["result"]


def _render_top_bar() -> None:
    """Render compact helpdesk header and API health status pill from GET /health."""
    health = st.session_state.get("api_health")
    if isinstance(health, dict) and health.get("ok"):
        payload = health.get("data") or {}
        status = html.escape(str(payload.get("status", "ok")).upper())
        indexed = html.escape(str(payload.get("tickets_indexed", 0)))
        pill_html = f'<span class="hd-pill hd-green">API {status} &bull; {indexed} tickets indexed</span>'
    elif isinstance(health, dict) and health.get("ok") is False:
        pill_html = '<span class="hd-pill hd-red">API Unreachable</span>'
    else:
        pill_html = '<span class="hd-pill hd-neutral">API Health: Not checked</span>'

    st.markdown(
        '<div class="hd-topbar">'
        "<div>"
        '<div class="hd-title">AI-Powered Customer Support Ticket Resolution</div>'
        '<div class="hd-subtitle">Hybrid Retrieval (BM25 + Vector Search) via FastAPI &amp; ChromaDB</div>'
        "</div>"
        f"<div>{pill_html}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_home_overview() -> None:
    """Render collapsible Home/Overview section with 4-stage pipeline and 3D card stack."""
    with st.expander("Home & System Overview", expanded=True):
        ov_left, ov_right = st.columns([1.35, 1.0], gap="large")
        with ov_left:
            st.markdown(
                '<div class="ov-intro">'
                "An end-to-end Retrieval-Augmented Generation (RAG) system for customer support "
                "ticket resolution using <strong>Hybrid Retrieval (BM25 + Dense Vector Search)</strong> "
                "in ChromaDB, a <strong>FastAPI</strong> backend, this <strong>Streamlit</strong> UI, "
                "and an OpenAI-compatible LLM &mdash; generating cited resolutions when "
                "<code>score &gt;= 0.40</code> or escalating to a human agent when <code>score &lt; 0.40</code>."
                "</div>"
                '<div class="ov-grid">'
                '<div class="ov-step">'
                '<div class="ov-step-num">Stage 1</div>'
                '<div class="ov-step-title">Sanitize &amp; Mask PII</div>'
                '<div class="ov-step-desc">Validates input and redacts emails, phone numbers, and card digits.</div>'
                "</div>"
                '<div class="ov-step">'
                '<div class="ov-step-num">Stage 2</div>'
                '<div class="ov-step-title">LLM Complaint Analyzer</div>'
                '<div class="ov-step-desc">Extracts structured <code>summary</code>, <code>category</code>, and <code>priority</code>.</div>'
                "</div>"
                '<div class="ov-step">'
                '<div class="ov-step-num">Stage 3</div>'
                '<div class="ov-step-title">Hybrid Retriever</div>'
                '<div class="ov-step-desc">Searches 55 tickets in <code>data/resolved_tickets.csv</code> via BM25 + ChromaDB.</div>'
                "</div>"
                '<div class="ov-step">'
                '<div class="ov-step-num">Stage 4</div>'
                '<div class="ov-step-title">Grounded LLM or Escalate</div>'
                '<div class="ov-step-desc">Cites matched tickets (<code>score &gt;= 0.40</code>) or escalates (<code>&lt; 0.40</code>).</div>'
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with ov_right:
            st.markdown(
                '<div class="stack-3d-wrap">'
                '<div class="stack-3d">'
                '<div class="stack-layer stack-layer-1">'
                '<div class="stack-tag">Layer 1 &bull; Intake</div>'
                '<div class="stack-heading">Customer Complaint</div>'
                '<div class="stack-text">Sanitized text triaged into summary, category, and priority.</div>'
                "</div>"
                '<div class="stack-layer stack-layer-2">'
                '<div class="stack-tag">Layer 2 &bull; Evidence</div>'
                '<div class="stack-heading">Matched Resolved Tickets</div>'
                '<div class="stack-text">Top-K historical tickets ranked by Hybrid (BM25 + Dense) score.</div>'
                "</div>"
                '<div class="stack-layer stack-layer-3">'
                '<div class="stack-tag">Layer 3 &bull; Action</div>'
                '<div class="stack-heading">Suggested Resolution</div>'
                '<div class="stack-text">Grounded agent reply with ticket citations or human escalation.</div>'
                "</div>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )


def _render_triage_card(data: dict[str, Any]) -> None:
    """Render complaint triage metadata, confidence, escalation, and optional note."""
    confidence = str(data.get("confidence", "low")).lower()
    escalate = bool(data.get("escalate", False))
    note = data.get("note")
    analysis = data.get("analysis") or {}
    category = str(analysis.get("category", "General"))
    priority = str(analysis.get("priority", "Medium"))
    summary = str(analysis.get("summary", ""))

    esc_pill = "hd-red" if escalate else "hd-green"
    esc_text = "Escalate: Yes" if escalate else "Escalate: No"

    pills = (
        f'<div class="hd-pills">'
        f'<span class="hd-pill {_confidence_pill(confidence)}">Confidence: {html.escape(confidence.upper())}</span>'
        f'<span class="hd-pill {_priority_pill(priority)}">Priority: {html.escape(priority)}</span>'
        f'<span class="hd-pill hd-neutral">Category: {html.escape(category)}</span>'
        f'<span class="hd-pill {esc_pill}">{esc_text}</span>'
        f"</div>"
    )
    summary_html = (
        f"<div><strong>Summary:</strong> {html.escape(summary)}</div>"
        if summary
        else '<div class="hd-muted">Summary not available.</div>'
    )
    st.markdown(
        f'<div class="hd-card"><div class="hd-card-label">Triage Analysis</div>'
        f"{pills}{summary_html}</div>",
        unsafe_allow_html=True,
    )

    if escalate:
        msg = "Is case ko human support agent ko forward karna chahiye."
        if note:
            msg = f"{msg} (Note: {note})"
        st.warning(msg)
    elif note:
        st.warning(f"Note: {note}")


def _render_right_pane(data: dict[str, Any]) -> None:
    """Render analysis summary, solution (or AI draft), and Referenced Resolved Tickets."""
    confidence = str(data.get("confidence", "low")).lower()
    escalate = bool(data.get("escalate", False))
    analysis = data.get("analysis") or {}
    category = str(analysis.get("category", "General"))
    priority = str(analysis.get("priority", "Medium"))
    summary = str(analysis.get("summary", ""))

    m1, m2, m3 = st.columns(3)
    m1.metric("Confidence", confidence.upper())
    m2.metric("Category", category)
    m3.metric("Priority", priority)
    if summary:
        st.caption(f"Summary: {summary}")

    if escalate:
        st.subheader("AI draft (agent review required)")
    else:
        st.subheader("Suggested Resolution")
    solution = str(data.get("suggested_solution") or "").strip()
    if solution:
        formatted = html.escape(solution).replace("\n", "<br/>")
        st.markdown(
            f'<div class="hd-reply-card">'
            f'<div class="hd-card-label">Outgoing Agent Reply Draft</div>'
            f"{formatted}</div>",
            unsafe_allow_html=True,
        )
        if st.toggle("Show copyable plain text", value=False):
            st.code(solution, language=None)
    else:
        st.info("No suggested resolution was returned.")

    st.subheader("Referenced Resolved Tickets")
    tickets = data.get("retrieved_tickets") or []
    if not tickets:
        st.info("No tickets exceeded the similarity threshold.")
        return

    for idx, item in enumerate(tickets):
        tid = str(item.get("id", "N/A"))
        score = _clamp_score(item.get("score", 0.0))
        dense_score = _clamp_score(item.get("dense_score", 0.0))
        bm25_score = _clamp_score(item.get("bm25_score", 0.0))
        cat = str(item.get("category", "General"))
        prio = str(item.get("priority", "Medium"))
        snippet = str(item.get("snippet", ""))
        complaint_text = _extract_complaint_from_snippet(snippet)
        resolution_text = str(item.get("resolution", ""))

        header = f"{tid} — {cat} | Priority: {prio} | Match: {score:.4f}"
        with st.expander(header, expanded=(idx == 0)):
            st.markdown(
                f'<div class="hd-pills">'
                f'<span class="hd-pill hd-neutral">ID: {html.escape(tid)}</span>'
                f'<span class="hd-pill hd-neutral">Category: {html.escape(cat)}</span>'
                f'<span class="hd-pill {_priority_pill(prio)}">Priority: {html.escape(prio)}</span>'
                f'<span class="hd-pill hd-neutral">Overall: {score:.4f}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            with c1:
                st.progress(dense_score, text=f"Dense (Semantic): {dense_score:.4f}")
            with c2:
                st.progress(bm25_score, text=f"BM25 (Lexical): {bm25_score:.4f}")
            st.markdown(f"**Complaint:** {complaint_text}")
            st.markdown(f"**Resolution:** {resolution_text}")


# ---------------------------------------------------------------------------
# Page Setup & Session State
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Powered Customer Support Ticket Resolution",
    page_icon="🎫",
    layout="wide",
)
st.markdown(_LIGHT_HELPDESK_CSS, unsafe_allow_html=True)

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "history" not in st.session_state:
    st.session_state["history"] = []
if "complaint_input" not in st.session_state:
    st.session_state["complaint_input"] = ""
if "api_health" not in st.session_state:
    st.session_state["api_health"] = None

# ---------------------------------------------------------------------------
# Sidebar: Retrieval Settings & Health Check
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Top-K Tickets", min_value=1, max_value=10, value=4)
    category = st.selectbox("Category Filter (Optional)", CATEGORIES, index=0)

    if st.button("Check API Health"):
        try:
            resp = requests.get(HEALTH_ENDPOINT, timeout=10, proxies=_NO_PROXY)
            resp.raise_for_status()
            health_json = resp.json()
            st.session_state["api_health"] = {"ok": True, "data": health_json}
            st.success(f"API OK: {health_json}")
        except requests.ConnectionError:
            st.session_state["api_health"] = {"ok": False}
            st.error(f"Backend not running at {API_BASE_URL}.")
        except requests.Timeout:
            st.session_state["api_health"] = {"ok": False}
            st.error("Health check timed out.")
        except requests.RequestException as exc:
            st.session_state["api_health"] = {"ok": False}
            st.error(f"API health check failed: {exc}")

_render_top_bar()
_render_home_overview()

# ---------------------------------------------------------------------------
# Main Workbench: Two-Column Helpdesk Layout
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.0, 1.4], gap="large")

with left_col:
    preset_cols = st.columns(len(SAMPLE_COMPLAINTS))
    for col, (label, sample_text) in zip(preset_cols, SAMPLE_COMPLAINTS, strict=True):
        col.button(
            label,
            on_click=_set_preset,
            args=(sample_text,),
            use_container_width=True,
        )

    complaint = st.text_area(
        "Customer Complaint",
        key="complaint_input",
        placeholder="Enter customer complaint (e.g., My payment was deducted twice at checkout)...",
        height=140,
    )

    if st.button("Resolve Ticket", type="primary", use_container_width=True):
        if not complaint.strip():
            st.warning("Please enter a complaint.")
        else:
            payload: dict[str, Any] = {"complaint": complaint.strip(), "top_k": top_k}
            if category and category.strip() and category.strip().lower() != "all":
                payload["category"] = category.strip()

            with st.spinner("Analyzing complaint and searching resolved tickets..."):
                try:
                    resp = requests.post(
                        RESOLVE_ENDPOINT,
                        json=payload,
                        timeout=REQUEST_TIMEOUT,
                        proxies=_NO_PROXY,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    st.session_state["last_result"] = result
                    history = st.session_state["history"]
                    history.insert(0, {"complaint": complaint.strip(), "result": result})
                    st.session_state["history"] = history[:8]
                except requests.ConnectionError:
                    st.error(
                        f"Cannot connect to backend at {API_BASE_URL}. "
                        "Please ensure FastAPI is running."
                    )
                except requests.Timeout:
                    st.error(
                        f"Request timed out after {REQUEST_TIMEOUT}s. Please try again."
                    )
                except requests.HTTPError as exc:
                    detail = ""
                    try:
                        detail = exc.response.json().get("detail", "")
                    except (ValueError, AttributeError):
                        detail = exc.response.text if exc.response is not None else ""
                    status = exc.response.status_code if exc.response is not None else "HTTP"
                    st.error(f"API error ({status}): {detail or exc}")
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")

    if st.session_state["last_result"] is not None:
        _render_triage_card(st.session_state["last_result"])

    if st.session_state["history"]:
        with st.expander(f"Session History ({len(st.session_state['history'])})", expanded=False):
            for idx, entry in enumerate(st.session_state["history"]):
                preview = entry["complaint"][:65] + ("..." if len(entry["complaint"]) > 65 else "")
                st.button(
                    preview,
                    key=f"hist_{idx}",
                    on_click=_load_history_item,
                    args=(idx,),
                    use_container_width=True,
                )

with right_col:
    if st.session_state["last_result"] is not None:
        _render_right_pane(st.session_state["last_result"])
    else:
        st.markdown(
            '<div class="hd-card"><div class="hd-card-label">Agent Reply &amp; Evidence</div>'
            '<div class="hd-muted">Enter a customer complaint on the left and click '
            "<strong>Resolve Ticket</strong> to draft a grounded reply and inspect matching KB tickets.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
