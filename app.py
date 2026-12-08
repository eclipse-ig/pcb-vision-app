"""PCB-Vision - Intelligent PCB Quality Inspection (Streamlit entry point).

Run with:  streamlit run app.py      (or: python run.py app)
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "src", ROOT / "frontend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

st.set_page_config(page_title="PCB-Vision", page_icon=str(ROOT / "frontend" / "assets" / "logo_icon.svg"),
                   layout="wide")
dark = st.context.theme.type == "dark"
st.logo(str(ROOT / "frontend" / "assets" / ("logo_dark.svg" if dark else "logo.svg")), size="large")

pages = ROOT / "frontend" / "app_pages"
page = st.navigation(
    [
        st.Page(pages / "home.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page(pages / "single_inspection.py", title="Inspect", icon=":material/center_focus_strong:",
                url_path="inspect"),
        st.Page(pages / "batch.py", title="Batch", icon=":material/stacks:", url_path="batch"),
        st.Page(pages / "performance.py", title="Performance", icon=":material/monitoring:",
                url_path="performance"),
        st.Page(pages / "about.py", title="About", icon=":material/info:", url_path="about"),
    ],
    position="top",
)
page.run()
