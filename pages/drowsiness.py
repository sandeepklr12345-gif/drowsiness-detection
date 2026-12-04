import streamlit as st

from monitor import monitor

st.title("Drowsiness monitoring")
st.write("An alert sounds after 1.5 seconds of observed eye closure. Keep one face in view.")
monitor(include_expression=False)
