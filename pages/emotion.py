import streamlit as st

from monitor import monitor


def run():
    st.title("Facial expression and fatigue cues")
    st.write("Shows a facial expression estimate and the duration of continuous eye closure. Keep one face in view.")
    monitor(include_expression=True)


if __name__ == "__main__":
    run()
