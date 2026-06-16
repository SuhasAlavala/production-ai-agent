# app.py — Streamlit UI for the research agent

import os
import requests
import streamlit as st

# Where the FastAPI backend lives. Defaults to localhost; can be
# overridden later (e.g. in Docker / AWS) via an environment variable.
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Research Agent", page_icon="🔎")
st.title("🔎 Research Agent")
st.caption("Ask a research question and get a synthesized report.")

question = st.text_area(
    "Your research question",
    value="What are the main tradeoffs between REST and GraphQL APIs?",
    height=100,
)

if st.button("Run research", type="primary"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Researching… this can take up to a minute."):
            try:
                resp = requests.post(
                    f"{API_URL}/research",
                    json={"question": question},
                    timeout=300,  # the pipeline can be slow
                )
                resp.raise_for_status()
                data = resp.json()
                st.subheader("Report")
                st.markdown(data["report"])
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach the backend at {API_URL}.\n\n{e}")