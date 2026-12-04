import streamlit as st

st.set_page_config(page_title="NeuroDrive", layout="wide")
st.title("NeuroDrive")
st.write("Explore facial expressions and eye closure in webcam footage or a video clip.")
st.page_link("pages/drowsiness.py", label="Drowsiness monitoring")
st.page_link("pages/emotion.py", label="Facial expression and fatigue cues")
