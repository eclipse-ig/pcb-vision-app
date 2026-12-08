from pathlib import Path

import pandas as pd
import streamlit as st

from common import default_conf, detector_or_stop, footer, page_header, sample_images, template_for
from inspection import inspect_image
from preprocessing import ImageValidationError, bgr_to_rgb, decode_image, encode_png

page_header("Inspect a board", ":material/center_focus_strong:",
            "Check one PCB image for defects and get a PASS or FAIL decision.")

controls, results = st.columns([1, 2.3], gap="large")

# ---- Controls -----------------------------------------------------------------------------------
with controls:
    with st.container(border=True):
        st.markdown("**1 · Choose an image**")
        source = st.segmented_control("Image source", ["Test board", "Upload"], default="Test board",
                                      required=True, key="single_source", label_visibility="collapsed",
                                      width="stretch")
        upload = sample = None
        samples = sample_images()
        if source == "Upload":
            upload = st.file_uploader("PCB image", type=["jpg", "jpeg", "png"], key="single_upload",
                                      help="A bare-board image, ideally 640 × 640 like the training data.")
        else:
            sample = st.selectbox("Test board", [p.name for p in samples], index=None,
                                  placeholder="Choose a held-out test board", key="single_sample")
            st.caption("Boards from the test split, never seen during training, one per board design.")

    with st.container(border=True):
        st.markdown("**2 · Settings**")
        conf = st.slider("Confidence threshold", 0.05, 0.95, default_conf(), 0.05, key="single_conf",
                         help="Detections below this confidence are ignored. The default was chosen on "
                              "validation data.")
        use_tpl = st.toggle("Compare with a clean reference", value=True, key="single_tpl",
                            help="Drops detections on regions identical to an aligned defect-free template, "
                                 "for example designed drill holes mistaken for pin holes.")
        tpl_upload = None
        if use_tpl and source == "Upload":
            tpl_upload = st.file_uploader("Clean reference image (optional)", type=["jpg", "jpeg", "png"],
                                          key="single_tpl_upload",
                                          help="An aligned, defect-free image of the same board region.")
        with st.expander("Advanced", icon=":material/tune:"):
            binar = st.toggle("Otsu binarisation", value=False, key="single_bin",
                              help="Converts the image to black and white like the DeepPCB scans. "
                                   "Useful for greyscale or colour photos.")

# ---- Resolve the input --------------------------------------------------------------------------
tpl_name = tpl_data = None
if upload is not None:
    name, data = upload.name, upload.getvalue()
    if tpl_upload is not None:
        tpl_name, tpl_data = tpl_upload.name, tpl_upload.getvalue()
elif sample:
    path = next(p for p in samples if p.name == sample)
    name, data = path.name, path.read_bytes()
    if use_tpl and (tp := template_for(path.stem)):
        tpl_name, tpl_data = tp.name, tp.read_bytes()
else:
    with results:
        with st.container(border=True, height=460, horizontal_alignment="center", vertical_alignment="center"):
            st.markdown("## :material/image_search:", text_alignment="center")
            st.markdown("**No image selected**", text_alignment="center")
            st.caption("Choose a test board or upload a JPG or PNG image to start.", text_alignment="center")
    footer()
    st.stop()

# ---- Inspect ------------------------------------------------------------------------------------
with results:
    try:
        img = decode_image(data, name)
        template = decode_image(tpl_data, tpl_name) if tpl_data else None
    except ImageValidationError as e:
        st.error(str(e), icon=":material/broken_image:")
        st.stop()

    detector = detector_or_stop()
    with st.spinner("Inspecting the board..."):
        try:
            report, annotated = inspect_image(detector, img, name, conf=conf, binarize=binar, template=template)
        except ImageValidationError as e:  # e.g. template size mismatch
            st.error(str(e), icon=":material/broken_image:")
            st.stop()

    passed = report.result == "PASS"
    verdict = (":green-badge[:material/check_circle: PASS]" if passed else ":red-badge[:material/cancel: FAIL]")
    found = "No defects found" if passed else f"{report.total_defects} defect{'s' if report.total_defects != 1 else ''} found"
    st.subheader(f"{verdict}&nbsp; {found}", anchor=False)
    st.caption(f"Image `{name}` · clean reference " + (f"`{tpl_name}`" if template is not None else
               "off, so designed holes may be reported as pin holes"))

    with st.container(horizontal=True):
        st.metric("Defects", report.total_defects, border=True)
        st.metric("Average confidence", f"{report.average_confidence:.2f}" if report.average_confidence else "-",
                  border=True)
        st.metric("Inference time", f"{report.inference_ms:.0f} ms", border=True)
        st.metric("Threshold", f"{conf:.2f}", border=True)

    for w in report.warnings:
        st.warning(w, icon=":material/warning:")
    for n in report.notes:
        st.caption(f":material/filter_alt: {n}")

    tab_det, tab_orig, tab_both = st.tabs(["Detections", "Original", "Side by side"])
    with tab_det:
        st.image(bgr_to_rgb(annotated), width=640, alt=f"{name} with detected defects outlined")
    with tab_orig:
        st.image(bgr_to_rgb(img), width=640, alt=f"{name} as uploaded")
    with tab_both:
        a, b = st.columns(2)
        a.image(bgr_to_rgb(img), caption="Original", width="stretch", alt=f"{name} as uploaded")
        b.image(bgr_to_rgb(annotated), caption="Detections", width="stretch",
                alt=f"{name} with detected defects outlined")

# ---- Details ------------------------------------------------------------------------------------
st.space("small")
table_col, chart_col = st.columns([1.6, 1], gap="medium")
with table_col.container(border=True, height="stretch"):
    st.markdown("**Detections**")
    if report.detections:
        df = pd.DataFrame([{"Defect": d["display_name"], "Confidence": d["confidence"],
                            "Box (x1, y1, x2, y2)": ", ".join(str(v) for v in d["bbox_xyxy"])}
                           for d in report.detections])
        st.dataframe(df, hide_index=True, height=280, alt="Detected defects with confidence and box position",
                     column_config={"Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                 format="%.2f")})
    else:
        st.caption("No defects were detected above the threshold.")
with chart_col.container(border=True, height="stretch"):
    st.markdown("**Defects by type**")
    counts = pd.DataFrame({"Type": list(report.defects_by_category),
                           "Count": list(report.defects_by_category.values())})
    st.bar_chart(counts, x="Type", y="Count", horizontal=True, height=280, x_label="Defects", y_label="",
                 alt="Number of defects of each type")

stem = Path(name).stem
with st.container(horizontal=True):
    st.download_button("Annotated image", encode_png(annotated), f"{stem}_annotated.png", "image/png",
                       icon=":material/download:", type="primary")
    st.download_button("JSON report", report.to_json(), f"{stem}_report.json", "application/json",
                       icon=":material/data_object:")
with st.expander("View the JSON report", icon=":material/code:"):
    st.json(report.to_dict())
footer()
