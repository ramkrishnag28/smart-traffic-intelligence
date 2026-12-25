
import streamlit as st
from src.live_tracking import run_live_tracking

st.set_page_config(
    page_title="Live Vehicle Tracking",
    page_icon="🚦",
    layout="wide"
)

run_live_tracking()
