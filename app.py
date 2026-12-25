"""Attendance kiosk. Run with: .venv/bin/streamlit run app.py"""
import csv
import io
import subprocess
import sys
from datetime import date

import cv2
import numpy as np
import pandas  # noqa: F401  Load it fully first: the attendance table and the liveness check may otherwise meet it half loaded.
import streamlit as st

from src.common import ROOT
from src.kiosk import Kiosk

st.set_page_config(page_title="Attendance kiosk", page_icon=":material/badge:", layout="centered")
VERDICT = {"accepted": ("success", "Accepted"), "unknown": ("warning", "Unknown person"),
           "spoof": ("error", "Spoof rejected"), "no face": ("info", "No face found")}


@st.cache_resource(show_spinner="Loading models…")
def kiosk():
    return Kiosk()


def read(upload):
    image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("That file is not a readable picture.")
    return image


def show(result):
    kind, title = VERDICT[result["event"]]
    who = f": {result['person']}" if result["event"] == "accepted" else ""
    getattr(st, kind)(f"**{title}{who}**")
    if result["live"] is not None:
        left, right = st.columns(2)
        left.metric("Liveness", f"{result['live']:.2f}")
        left.caption(f"Live at {kiosk().pad.threshold:.2f} or more")
        right.metric("Best match", f"{result['match']:.2f}")
        right.caption(f"Same person at {kiosk().match_at:.2f} or more")


def picture(key, label):
    """The camera stays off until someone chooses it."""
    source = st.radio("Picture from", ["File", "Webcam"], horizontal=True, key=f"{key}-source")
    if source == "Webcam":
        return st.camera_input(label, key=f"{key}-camera")
    return st.file_uploader(label, ["jpg", "jpeg", "png"], key=f"{key}-file")


engine = kiosk()
st.title("Attendance kiosk")
check, live, enrol, records = st.tabs(["Check a picture", "Live kiosk", "Enrol", "Records and privacy"])

with check:
    photo = picture("check", "Picture to check")
    if photo:
        try:
            result = engine.check(read(photo))
            show(result)
            if result["event"] == "accepted" and st.button("Record attendance", type="primary"):
                engine.log.add(result["person"], "accepted", result["live"], result["match"])
                st.success("Recorded.")
        except ValueError as error:
            st.error(str(error))

with live:
    st.write("Opens a camera window that checks everyone who steps in front of it. Press Q in that window to stop.")
    if st.button("Start live kiosk", type="primary"):
        with st.spinner("The kiosk is running in its own window…"):
            run = subprocess.run([sys.executable, "-m", "src.live"], cwd=ROOT, capture_output=True, text=True)
        if run.returncode:
            st.error(run.stderr.strip().splitlines()[-1] if run.stderr.strip() else "The kiosk stopped unexpectedly.")
        else:
            st.success(run.stdout.strip().splitlines()[-1] if run.stdout.strip() else "Kiosk closed.")

with enrol:
    person = st.text_input("Person's ID")
    photo = picture("enrol", "Picture of one face")
    agreed = st.checkbox("This person has agreed to be enrolled")
    if st.button("Enrol", type="primary", disabled=not (person.strip() and photo and agreed)):
        try:
            st.success(f"{engine.enrol(person, read(photo))} is enrolled.")
        except ValueError as error:
            st.error(str(error))
    st.caption("Only an encrypted list of 512 numbers is saved. The picture is not kept.")

with records:
    st.download_button("Download attendance (CSV)", engine.log.attendance_csv(), f"attendance_{date.today()}.csv", "text/csv", type="primary")
    rows = engine.log.rows()
    if rows:
        st.dataframe(rows[::-1], hide_index=True)
    else:
        st.info("Nothing recorded yet.")
    st.subheader("Delete my data")
    if engine.people:
        gone = st.selectbox("ID", list(engine.people))
        if st.button("Delete this person's data"):
            _, lines = engine.delete(gone)
            st.session_state["deleted"] = f"{gone} is deleted, with {lines} log entries."
            st.rerun()
    else:
        st.caption("Nobody is enrolled.")
    st.subheader("End the session")
    st.write("Erases every enrolled person, the attendance log and the encryption key.")
    sure = st.checkbox("I have downloaded the attendance I need")
    if st.button("Erase everything", disabled=not sure):
        engine.end_session()
        st.session_state["deleted"] = "Everything is erased."
        st.rerun()
    if "deleted" in st.session_state:
        st.success(st.session_state.pop("deleted"))
