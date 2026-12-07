"""Streamlit UI for the Customer Support Ticket Resolution RAG system (`streamlit run ui.py`)."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
_NO_PROXY = {"http": None, "https": None}

CATEGORIES = ["All", "Billing", "Login", "Shipping", "Technical", "Account", "Refund"]

st.set_page_config(
    page_title="Support Ticket RAG Assistant",
    page_icon="🎫",
    layout="wide",
)

st.title("AI-Powered Customer Support Ticket Resolution")
st.caption("Hybrid Retrieval (BM25 + Vector Search) via FastAPI & ChromaDB")

with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Top-K Tickets", min_value=1, max_value=10, value=4)
    category = st.selectbox("Category Filter (Optional)", CATEGORIES)
    if st.button("Check API Health"):
        try:
            r = requests.get(f"{API_BASE_URL}/health", timeout=5, proxies=_NO_PROXY)
            r.raise_for_status()
            st.success(f"API OK: {r.json()}")
        except requests.RequestException as exc:
            st.error(f"API unreachable: {exc}")

complaint = st.text_area(
    "Customer Complaint",
    placeholder="Enter customer complaint (e.g., My payment was deducted twice at checkout)...",
    height=130,
)

if st.button("Resolve Ticket", type="primary"):
    if not complaint.strip():
        st.warning("Please enter a complaint.")
    else:
        payload: dict[str, object] = {"complaint": complaint, "top_k": top_k}
        if category != "All":
            payload["category"] = category

        with st.spinner("Analyzing complaint and searching knowledge base..."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/resolve",
                    json=payload,
                    timeout=45,
                    proxies=_NO_PROXY,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
                st.stop()

        confidence = data.get("confidence", "low")
        escalate = data.get("escalate", False)

        c1, c2 = st.columns([1, 3])
        with c1:
            if confidence == "high":
                st.success(f"Confidence: {confidence.upper()}")
            elif confidence == "medium":
                st.info(f"Confidence: {confidence.upper()}")
            else:
                st.warning(f"Confidence: {confidence.upper()}")
        with c2:
            if escalate:
                st.error("Escalate to Human: Context insufficient or below threshold.")

        st.subheader("Complaint Analysis")
        analysis = data.get("analysis", {})
        m1, m2 = st.columns(2)
        m1.metric("Category", analysis.get("category", "General"))
        m2.metric("Priority", analysis.get("priority", "Medium"))
        st.write(f"**Summary:** {analysis.get('summary', '')}")

        st.subheader("Suggested Solution")
        st.markdown(data.get("suggested_solution", ""))

        st.subheader("Retrieved Similar Tickets")
        tickets = data.get("retrieved_tickets", [])
        if not tickets:
            st.info("No tickets exceeded the similarity threshold.")
        else:
            for item in tickets:
                header = (
                    f"{item['id']} — Hybrid: {item['score']:.4f} "
                    f"(Dense: {item['dense_score']:.4f}, BM25: {item['bm25_score']:.4f})"
                )
                with st.expander(header):
                    st.write(item["snippet"])
