"""Streamlit video monitor for the local camera or a prerecorded clip."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import dlib
import numpy as np
import streamlit as st

from expression import ExpressionModel, ROOT
from fatigue import ClosureMonitor, eye_ratio


@st.cache_resource
def landmarks():
    path = ROOT / "models" / "models" / "shape_predictor_68_face_landmarks.dat"
    return dlib.get_frontal_face_detector(), dlib.shape_predictor(str(path))


@st.cache_resource
def expressions():
    return ExpressionModel()


def analyze(frame, detector, predictor, classifier):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)
    if len(faces) != 1:
        return None, None
    face = faces[0]
    x, y = max(0, face.left()), max(0, face.top())
    crop = gray[y:face.bottom()+1, x:face.right()+1]
    if not crop.size:
        return None, None
    points = np.array([(p.x, p.y) for p in predictor(gray, face).parts()])
    ear = (eye_ratio(points[36:42]) + eye_ratio(points[42:48])) / 2
    label = classifier.predict(crop) if classifier else None
    return ear, label


def monitor(include_expression):
    source = st.radio("Video source", ["Local webcam", "Upload a video"], horizontal=True)
    clip = None
    if source == "Upload a video":
        clip = st.file_uploader("Video clip", type=["mp4", "avi", "mov"])
    else:
        st.caption("Uses the webcam on the computer running Streamlit.")
    start, stop = st.columns(2)
    running = start.button("Start", disabled=source == "Upload a video" and clip is None)
    stop.button("Stop")
    if not running:
        return

    detector, predictor = landmarks()
    classifier = expressions() if include_expression else None
    tracker = ClosureMonitor()
    display, status, sound = st.empty(), st.empty(), st.empty()
    temp = None
    cap = None
    try:
        if clip is not None:
            with NamedTemporaryFile(suffix=Path(clip.name).suffix, delete=False) as file:
                temp = Path(file.name)
                file.write(clip.getbuffer())
        cap = cv2.VideoCapture(str(temp) if temp else 0)
        if not cap.isOpened():
            st.error("Could not open the selected video source.")
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        if temp and (not np.isfinite(fps) or fps <= 0):
            st.error("Video frame rate is unavailable.")
            return
        index = 0
        alerting = False
        while True:
            ok, frame = cap.read()
            if not ok:
                if temp and index:
                    st.caption(f"Processed {index} frames.")
                else:
                    st.error("Could not read a video frame.")
                break
            ear, label = analyze(frame, detector, predictor, classifier)
            state, seconds = tracker.update(ear, index / fps if temp else monotonic())
            details = [state]
            if ear is not None and np.isfinite(ear):
                details.extend([f"Eye aspect ratio {ear:.2f}", f"Closure {seconds:.1f} s"])
            if include_expression:
                details.append(f"Expression: {label or 'unavailable'}")
            status.write(" | ".join(details))
            active = state == "Prolonged eye closure"
            if active and not alerting:
                sound.audio(str(ROOT / "sounds" / "alert.wav"), autoplay=True)
            alerting = active
            display.image(frame, channels="BGR")
            index += 1
    finally:
        if cap is not None:
            cap.release()
        if temp:
            temp.unlink(missing_ok=True)
