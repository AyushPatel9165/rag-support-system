"""Streamlit frontend for the RAG Customer Support Ticket Resolution System."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
_NO_PROXY = {"http": None, "https": None}

CATEGORIES = [
    "All",
    "billing",
    "refunds",
    "account_access",
    "shipping_delivery",
    "damaged_item",
    "wrong_item",
    "cancellation",
    "promotions",
    "technical_bug",
    "subscription",
]

st.set_page_config(
    page_title="Support Ticket RAG Assistant",
    page_icon="🎫",
    layout="wide",
)

st.title("AI-Powered Customer Support Ticket Resolution")
st.caption("Retrieval-Augmented Generation backed by ChromaDB and FastAPI")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K Similar Tickets", min_value=1, max_value=10, value=4)
    selected_category = st.selectbox("Category Filter (Optional)", CATEGORIES)
    if st.button("Check Backend Health"):
        try:
            resp = requests.get(f"{API_BASE_URL}/health", timeout=5, proxies=_NO_PROXY)
            resp.raise_for_status()
            st.success(f"Backend OK: {resp.json()}")
        except requests.RequestException as exc:
            st.error(f"Backend unreachable: {exc}")

complaint = st.text_area(
    "Customer Complaint",
    placeholder="Describe the customer's issue (e.g., My credit card was charged twice for order ORD-4012)...",
    height=140,
)

if st.button("Resolve Ticket", type="primary"):
    if not complaint.strip():
        st.warning("Please enter a customer complaint before submitting.")
    else:
        payload: dict[str, object] = {"complaint": complaint, "top_k": top_k}
        if selected_category != "All":
            payload["category"] = selected_category

        with st.spinner("Analyzing complaint and searching knowledge base..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/resolve",
                    json=payload,
                    timeout=45,
                    proxies=_NO_PROXY,
                )
                response.raise_for_status()
                data = response.json()
            except requests.RequestException as exc:
                st.error(f"API request failed: {exc}")
                st.stop()

        confidence = data.get("confidence", "low")
        confidence_score = data.get("confidence_score", 0.0)
        escalate = data.get("escalate", False)

        col1, col2 = st.columns([1, 3])
        with col1:
            label = f"Confidence: {confidence.upper()} (similarity heuristic: {confidence_score:.2f})"
            if confidence == "high":
                st.success(label)
            elif confidence == "medium":
                st.info(label)
            else:
                st.warning(label)
            st.caption("Similarity heuristic is uncalibrated (not a probability).")
        with col2:
            if escalate:
                st.error("Escalation Recommended: Route this ticket to a human agent.")

        st.subheader("Complaint Analysis")
        analysis = data.get("analysis", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("Category", analysis.get("category", "general"))
        m2.metric("Priority", analysis.get("priority", "medium"))
        m3.metric("Sentiment", analysis.get("sentiment", "neutral"))
        st.write(f"**Summary:** {analysis.get('summary', '')}")

        st.subheader("Suggested Solution")
        st.markdown(data.get("suggested_solution", ""))

        st.subheader("Retrieved Similar Tickets")
        tickets = data.get("retrieved_tickets", [])
        if not tickets:
            st.info("No past resolved tickets exceeded the similarity threshold.")
        else:
            for item in tickets:
                with st.expander(f"{item['id']} — Similarity Score: {item['score']:.4f}"):
                    st.write(item["snippet"])
