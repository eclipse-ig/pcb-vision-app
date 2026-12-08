import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from common import default_conf, detector_or_stop, footer, page_header, pct
from inspection import batch_table, inspect_image
from preprocessing import ImageValidationError, bgr_to_rgb, decode_image, encode_png

page_header("Batch inspection", ":material/stacks:", "Inspect many boards at once and export the results.")

with st.form("batch_form", border=True):
    files = st.file_uploader("PCB images", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                             key="batch_files", help="JPG or PNG, up to 20 MB each.")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    conf = c1.slider("Confidence threshold", 0.05, 0.95, default_conf(), 0.05, key="batch_conf")
    binar = c2.toggle("Otsu binarisation", value=False, key="batch_bin",
                      help="Converts each image to black and white like the DeepPCB scans.")
    run = st.form_submit_button("Inspect all", icon=":material/play_arrow:", type="primary")

if run:
    if not files:
        st.warning("Add at least one image first.", icon=":material/warning:")
        st.stop()
    detector = detector_or_stop()
    reports, annotated, errors = [], {}, []
    bar = st.progress(0.0, text="Inspecting...")
    for i, f in enumerate(files, 1):
        try:
            img = decode_image(f.getvalue(), f.name)
            rep, ann = inspect_image(detector, img, f.name, conf=conf, binarize=binar)
            reports.append(rep)
            annotated[f"{len(reports):03d}_{Path(f.name).stem}"] = ann  # unique even for duplicate names
        except ImageValidationError as e:
            errors.append({"Image": f.name, "Error": str(e)})
        except Exception as e:  # noqa: BLE001 - keep the batch going but report the failure
            errors.append({"Image": f.name, "Error": f"Unexpected error: {e}"})
        bar.progress(i / len(files), text=f"Inspecting {i} of {len(files)}: {f.name}")
    bar.empty()
    # Build the zip once per run (not on every rerun). A numeric prefix keeps duplicate file names apart.
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for key, r in zip(annotated, reports, strict=True):
            z.writestr(f"{key}_annotated.png", encode_png(annotated[key]))
            z.writestr(f"{key}_report.json", r.to_json())
    st.session_state.batch = {"reports": reports, "annotated": annotated, "errors": errors, "conf": conf,
                              "zip": zbuf.getvalue()}

res = st.session_state.get("batch")
if not res:
    with st.container(border=True, height=260, horizontal_alignment="center", vertical_alignment="center"):
        st.markdown("## :material/upload_file:", text_alignment="center")
        st.markdown("**No results yet**", text_alignment="center")
        st.caption("Add images above and press **Inspect all**.", text_alignment="center")
    footer()
    st.stop()

reports, errors = res["reports"], res["errors"]
if errors:
    with st.expander(f"{len(errors)} file(s) could not be inspected", icon=":material/broken_image:"):
        st.dataframe(pd.DataFrame(errors), hide_index=True, alt="Files that could not be inspected")
if not reports:
    st.error("None of the files could be inspected.", icon=":material/error:")
    st.stop()

df = batch_table(reports)
n_fail = int((df["Result"] == "FAIL").sum())
st.subheader("Results", anchor=False)
st.caption(f"{len(df)} boards inspected at confidence threshold {res['conf']:.2f}")
with st.container(horizontal=True):
    st.metric("Boards inspected", len(df), border=True, icon=":material/stacks:")
    st.metric("Passed", len(df) - n_fail, border=True, icon=":material/check_circle:")
    st.metric("Failed", n_fail, border=True, icon=":material/cancel:")
    st.metric("Pass rate", pct((len(df) - n_fail) / len(df), 0), border=True, icon=":material/percent:")
    st.metric("Defects found", int(df["Total defects"].sum()), border=True, icon=":material/bug_report:")

with st.container(horizontal=True, horizontal_alignment="right"):
    st.download_button("CSV report", df.to_csv(index=False).encode("utf-8"), "pcb_batch_inspection.csv",
                       "text/csv", icon=":material/download:", type="primary")
    st.download_button("Images and JSON (zip)", res["zip"], "pcb_batch_results.zip", "application/zip",
                       icon=":material/folder_zip:")

tab_table, tab_types, tab_images = st.tabs(["Results table", "Defects by type", "Annotated images"])
with tab_table:
    good, bad = ("#3DBA8A", "#EF6B5E") if st.context.theme.type == "dark" else ("#1A7F4B", "#C2362B")
    main = df[["Image", "Result", "Total defects", "Defect categories", "Average confidence"]].copy()
    main["Average confidence"] = main["Average confidence"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    styled = main.style.map(lambda v: f"color: {good if v == 'PASS' else bad}; font-weight: 600", subset=["Result"])
    st.dataframe(styled, hide_index=True, alt="Inspection result for each board",
                 column_config={"Defect categories": st.column_config.TextColumn(width="large"),
                                "Average confidence": st.column_config.TextColumn(alignment="right")})
with tab_types:
    cat_cols = [c for c in df.columns if c.startswith("n_")]
    totals = pd.DataFrame({"Type": [c[2:] for c in cat_cols], "Count": [int(df[c].sum()) for c in cat_cols]})
    st.bar_chart(totals, x="Type", y="Count", horizontal=True, height=300, x_label="Defects", y_label="",
                 alt="Defects of each type in the batch")
with tab_images:
    names = list(res["annotated"])
    pick = st.selectbox("Board", names, key="batch_pick")
    st.image(bgr_to_rgb(res["annotated"][pick]), width=640, alt=f"{pick} with detected defects outlined")
footer()
