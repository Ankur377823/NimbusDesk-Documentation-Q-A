# ui/app.py  -  chat UI for the NimbusDesk Documentation Q&A
#
# 1) start the API:   python -m uvicorn api.main:app --app-dir src
# 2) start this UI:   python -m streamlit run ui/app.py
import hmac
import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")   # set this on the server; empty = no login (local use)

st.set_page_config(page_title="NimbusDesk Docs Q&A", page_icon="📚")

# ---------------------------------------------------------------
# Login (only when APP_PASSWORD is set)
# ---------------------------------------------------------------
if APP_PASSWORD and not st.session_state.get("logged_in"):
    st.title("NimbusDesk Docs Q&A")
    typed = st.text_input("Password", type="password")
    if typed:
        if hmac.compare_digest(typed.encode(), APP_PASSWORD.encode()):
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()   # nothing below this line runs until the password is correct


def api_is_up():
    try:
        return httpx.get(f"{API_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def ask_api(question):
    """Send the question to POST /ask. Returns the result dict, or a dict with 'error'."""
    try:
        response = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=120)
        response.raise_for_status()
        return response.json()
    except httpx.ConnectError:
        return {"error": f"Cannot reach the API at {API_URL}. Is it running?"}
    except httpx.HTTPStatusError as e:
        return {"error": f"The API returned an error ({e.response.status_code})."}
    except httpx.HTTPError as e:
        return {"error": f"The request failed: {e}"}


def upload_to_api(uploaded):
    """Send one file to POST /upload. Returns the result dict, or a dict with 'error'."""
    try:
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
        response = httpx.post(f"{API_URL}/upload", files=files, timeout=300)
        if response.status_code >= 400:
            try:
                reason = response.json().get("detail", "")
            except ValueError:
                reason = ""
            return {"error": reason or f"The API returned an error ({response.status_code})."}
        return response.json()
    except httpx.ConnectError:
        return {"error": f"Cannot reach the API at {API_URL}. Is it running?"}
    except httpx.HTTPError as e:
        return {"error": f"The upload failed: {e}"}


def show_result(result):
    """Draw one answer: the text, then its confidence and sources."""
    if "error" in result:
        st.error(result["error"])
        return

    status = result.get("status")
    answer = result.get("answer") or ""

    if status == "answered":
        st.markdown(answer)
    elif status == "conflict":
        st.warning("The documents disagree. Check the versions below.", icon="⚠️")
        st.markdown(answer)
    elif status == "needs_clarification":
        st.info(result.get("clarifying_question") or "Could you be more specific?", icon="❓")
    else:  # not_found
        st.markdown(f"*{answer or 'No supporting information found in the documents.'}*")

    citations = result.get("citations") or []
    if citations:
        confidence = result.get("confidence", 0.0)
        st.progress(min(max(confidence, 0.0), 1.0), text=f"Confidence: {confidence:.0%}")
        with st.expander(f"Sources ({len(citations)})"):
            for c in citations:
                where = " · ".join(
                    part for part in [
                        f"[{c['number']}]" if c.get("number") is not None else "",
                        c.get("source") or c.get("title"),
                        c.get("doc_id"),
                        c.get("section"),
                        f"version {c['version']}" if c.get("version") else "",
                        f"page {c['page']}" if c.get("page") else "",
                    ] if part
                )
                st.markdown(f"**{where}**")
                st.caption(c.get("excerpt", ""))


# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.header("NimbusDesk Docs Q&A")
    if api_is_up():
        st.success("API connected")
    else:
        st.error("API not reachable")
        st.caption("Start it with:")
        st.code("python -m uvicorn api.main:app --app-dir src", language="powershell")
    st.caption(f"API: {API_URL}")

    st.divider()
    st.subheader("Add a document")
    uploaded = st.file_uploader("PDF, Markdown, text or HTML", type=["pdf", "md", "txt", "html"])
    if uploaded and st.button("Add to knowledge base", type="primary", use_container_width=True):
        with st.spinner("Reading and indexing..."):
            outcome = upload_to_api(uploaded)
        if "error" in outcome:
            st.error(outcome["error"])
        else:
            st.success(f"Added {outcome['doc_id']} ({outcome['chunks']} chunks). You can ask about it now.")

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------
# Chat
# ---------------------------------------------------------------
st.title("Ask the documentation")
st.caption("Answers come only from the NimbusDesk documents, with sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []   # each item: {"role": "user"/"assistant", "content": ...}

# Streamlit re-runs this file on every interaction, so redraw the whole conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_result(message["content"])

question = st.chat_input("Ask a question, e.g. How do I reset my password?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            result = ask_api(question)
        show_result(result)
    st.session_state.messages.append({"role": "assistant", "content": result})
