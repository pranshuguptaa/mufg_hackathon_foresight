import os
import time
import json
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

API_BASE = os.environ.get('API_BASE', 'http://127.0.0.1:8000')

st.set_page_config(page_title="AI Autoscaling Dashboard", layout="wide")
st.title("AI-Powered Autoscaling & Security Dashboard")

with st.sidebar:
    st.header("Settings")
    api_base = st.text_input("API Base URL", API_BASE)
    refresh_sec = st.slider("Auto-refresh (sec)", 0, 60, 0, help="0 disables auto-refresh")
    st.markdown("---")
    st.subheader("Real-time Input")
    ts = st.text_input("timestamp", value=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
    load_1m = st.number_input("load_1m", value=0.85, step=0.05)
    load_5m = st.number_input("load_5m", value=0.78, step=0.05)
    load_15m = st.number_input("load_15m", value=0.72, step=0.05)
    cpu_user = st.number_input("cpu_user", value=65.2, step=0.1)
    cpu_system = st.number_input("cpu_system", value=12.1, step=0.1)
    cpu_iowait = st.number_input("cpu_iowait", value=8.5, step=0.1)
    sys_mem_available = st.number_input("sys_mem_available", value=2048.0, step=1.0)
    sys_mem_total = st.number_input("sys_mem_total", value=4096.0, step=1.0)
    disk_io_time = st.number_input("disk_io_time", value=45.2, step=0.1)
    disk_io_read = st.number_input("disk_io_read", value=120.5, step=0.1)
    disk_io_write = st.number_input("disk_io_write", value=85.3, step=0.1)
    requests_per_ip = st.number_input("requests_per_ip (opt)", value=0.0, step=1.0)
    source_variety = st.number_input("source_variety (opt)", value=0.0, step=1.0)
    source_ip = st.text_input("source_ip (opt)", value="")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Health")
    try:
        health = requests.get(f"{api_base}/health", timeout=5).json()
        st.json(health)
        st.metric("Active Instances", health.get("active_instances", "-"))
    except Exception as e:
        st.error(f"Health check failed: {e}")

with col2:
    st.subheader("Primary Forecast (next 4h)")
    try:
        forecast = requests.get(f"{api_base}/predict/primary", params={"hours": 4}, timeout=8).json()
        fdf = pd.DataFrame(forecast.get("forecast", []))
        if not fdf.empty:
            fdf['timestamp'] = pd.to_datetime(fdf['timestamp'])
            fig = px.line(fdf, x='timestamp', y='predicted_active_users', title='Forecasted Active Users')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No forecast available.")
    except Exception as e:
        st.error(f"Forecast failed: {e}")

with col3:
    st.subheader("Scaling History")
    try:
        hist = requests.get(f"{api_base}/scaling/history", timeout=5).json()
        hdf = pd.DataFrame(hist.get("history", []))
        if not hdf.empty:
            st.dataframe(hdf)
        else:
            st.info("No scaling actions yet.")
    except Exception as e:
        st.error(f"History failed: {e}")

st.markdown("---")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Secondary Decision (dry run)")
    payload = {
        "timestamp": ts,
        "load_1m": load_1m,
        "load_5m": load_5m,
        "load_15m": load_15m,
        "cpu_user": cpu_user,
        "cpu_system": cpu_system,
        "cpu_iowait": cpu_iowait,
        "sys_mem_available": sys_mem_available,
        "sys_mem_total": sys_mem_total,
        "disk_io_time": disk_io_time,
        "disk_io_read": disk_io_read,
        "disk_io_write": disk_io_write,
    }
    if requests_per_ip:
        payload["requests_per_ip"] = requests_per_ip
    if source_variety:
        payload["source_variety"] = source_variety
    if source_ip:
        payload["source_ip"] = source_ip

    if st.button("Get Decision"):
        try:
            res = requests.post(f"{api_base}/predict/secondary", json=payload, timeout=8).json()
            st.json(res)
        except Exception as e:
            st.error(f"Decision error: {e}")

with c2:
    st.subheader("Realtime (executes scaling)")
    if st.button("Send Realtime Event"):
        try:
            res = requests.post(f"{api_base}/predict/realtime", json=payload, timeout=10).json()
            st.json(res)
        except Exception as e:
            st.error(f"Realtime error: {e}")

if refresh_sec > 0:
    time.sleep(refresh_sec)
    st.experimental_rerun()
