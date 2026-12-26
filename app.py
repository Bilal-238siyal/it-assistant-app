import os
import uuid
import streamlit as st

st.set_page_config(page_title="IT Troubleshooting Assistant", page_icon="🛠️")

try:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass

from langgraph.types import Command
import graph as g

st.title("🛠️ IT Troubleshooting Assistant")
if not g.API_KEY:
    st.warning("Offline demo mode (keyword rules, not an LLM). Add GROQ_API_KEY for the real model.")

def config():
    return {"configurable": {"thread_id": st.session_state.thread}}

with st.form("problem"):
    problem = st.text_input("Describe your problem", placeholder="My computer is running slowly")
    if st.form_submit_button("Diagnose") and problem.strip():
        st.session_state.thread = str(uuid.uuid4())
        g.graph.invoke({"problem": problem.strip(), "diagnosis": "", "attempted_solutions": [],
                        "attempt_count": 0, "status": "new", "response": ""}, config())

if "thread" in st.session_state:
    snapshot = g.graph.get_state(config())
    s = snapshot.values
    st.caption(f"Problem: {s['problem']} | Diagnosis: {s['diagnosis']} | "
               f"Attempts: {s['attempt_count']}/{g.MAX_ATTEMPTS}")
    if snapshot.next:  # paused at verify
        st.info(f"Try this: **{s['attempted_solutions'][-1]}**. Did it solve the problem?")
        yes, no = st.columns(2)
        key = f"{st.session_state.thread}-{s['attempt_count']}"
        for column, label, answer in ((yes, "✅ Yes", True), (no, "❌ No", False)):
            if column.button(label, key=f"{label}-{key}"):
                g.graph.invoke(Command(resume=answer), config())
                st.rerun()
    else:
        (st.success if s["status"] == "resolved" else st.error)(s["response"])

with st.expander("LangGraph architecture"):
    st.code(g.graph.get_graph().draw_mermaid(), language="text")
