"""Operator UI.  streamlit run ui/streamlit_app.py   (expects API at $API_URL)."""
import os
import uuid

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="NMC Copilot", layout="wide")
st.title("NMC Copilot")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []

units = requests.get(f"{API}/ups", timeout=10).json()
ups_id = st.sidebar.selectbox("UPS", [u["ups_id"] for u in units])
info = next(u for u in units if u["ups_id"] == ups_id)
st.sidebar.caption(f"{info['model']} · {info['site']} · battery {info['battery_age_months']} months")

status = requests.get(f"{API}/ups/{ups_id}/status", timeout=10).json()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Output source", status["output_source"])
c2.metric("Load", f"{status['output_load_pct']:.0f}%")
c3.metric("Battery", f"{status['battery_charge_pct']:.0f}%")
c4.metric("Runtime", f"{status['runtime_remaining_min']:.0f} min")

tab_chat, tab_alarms, tab_snmp, tab_risk = st.tabs(["Chat", "Alarms", "SNMP", "Battery risk"])

with tab_chat:
    for m in st.session_state.messages:
        st.chat_message(m["role"]).write(m["content"])
    if prompt := st.chat_input(f"Ask about {ups_id}, e.g. 'Why did {ups_id} switch to battery?'"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)
        resp = requests.post(f"{API}/chat", json={"session_id": st.session_state.session_id,
                                                  "message": prompt, "ups_id": ups_id}, timeout=120).json()
        with st.chat_message("assistant"):
            st.write(resp["answer"])
            if resp.get("report"):
                st.json(resp["report"], expanded=False)
            st.caption("tools: " + ", ".join(resp["tool_calls"]))
            with st.expander("Sources"):
                for c in resp["citations"]:
                    st.markdown(f"**{c['source']}** `{c['chunk_id']}`\n\n{c['snippet']}")
        st.session_state.messages.append({"role": "assistant", "content": resp["answer"]})

with tab_alarms:
    st.dataframe(pd.DataFrame(requests.get(f"{API}/ups/{ups_id}/alarms", timeout=10).json()))

with tab_snmp:
    st.dataframe(pd.DataFrame(requests.get(f"{API}/ups/{ups_id}/snmp", timeout=10).json()))

with tab_risk:
    st.json(requests.get(f"{API}/ups/{ups_id}/battery-risk", timeout=10).json())
