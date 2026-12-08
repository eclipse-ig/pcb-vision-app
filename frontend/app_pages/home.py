import streamlit as st

from common import ASSETS, CFG, DEFECT_TYPES, footer, pct, read_json, resolve

metrics = read_json("results/reports/test_metrics.json")
model_ready = resolve(CFG["inference"]["weights"]).exists()

# ---- Hero -------------------------------------------------------------------------------------
left, right = st.columns([1.4, 1], gap="large", vertical_alignment="center")
with left:
    st.badge("YOLOv8n · DeepPCB", icon=":material/memory:", color="primary")
    st.title("Automated PCB defect inspection", anchor=False)
    st.markdown(
        "Upload an image of a bare printed circuit board. PCB-Vision finds every manufacturing defect, "
        "names its type, and gives a **PASS** or **FAIL** decision with an annotated image and a report."
    )
    if not model_ready:
        st.warning("No trained model found at `models/best.pt`. Train one with `python run.py train`.",
                   icon=":material/warning:")
    with st.container(horizontal=True):
        if st.button("Inspect a board", type="primary", icon=":material/center_focus_strong:"):
            st.switch_page("frontend/app_pages/single_inspection.py")
        if st.button("Run a batch", icon=":material/stacks:"):
            st.switch_page("frontend/app_pages/batch.py")
        if st.button("See model performance", type="tertiary", icon=":material/arrow_forward:",
                     icon_position="right"):
            st.switch_page("frontend/app_pages/performance.py")
with right.container(horizontal_alignment="center"):
    st.image(str(ASSETS / "hero_board.png"), width=400,
             alt="Test board with nine detected defects outlined by coloured boxes",
             caption="Held-out test board 20085291 · all 9 defects found")

# ---- Key results --------------------------------------------------------------------------------
st.space("small")
st.subheader("Results on 500 unseen test boards", anchor=False)
if metrics:
    op = metrics["operating_point"]["iou_0.5"]
    clean = metrics.get("defect_free_templates") or {}
    with st.container(horizontal=True):
        st.metric("mAP@0.5", f"{metrics['coco_style']['mAP50']:.3f}", border=True, icon=":material/target:",
                  help="Mean average precision at IoU 0.5 across the six defect types.")
        st.metric("Defects found", pct(op["recall"]), border=True, icon=":material/search_check:",
                  help=f"Recall at the deployed threshold ({metrics['operating_point']['conf']}).")
        if clean:
            st.metric("Clean boards passed", pct(clean["PASS_rate"]), border=True, icon=":material/verified:",
                      help="Share of defect-free test boards that correctly PASS.")
        st.metric("Inference time", f"{metrics['speed_ms_per_image']['inference']:.1f} ms", border=True,
                  icon=":material/speed:", help="Per 640 × 640 image on an RTX 3050 laptop GPU.")
else:
    st.caption("Run `python run.py evaluate` to see test results here.")

# ---- How it works -------------------------------------------------------------------------------
st.space("small")
st.subheader("How it works", anchor=False)
steps = [
    (":material/upload:", "1 · Upload", "A JPG or PNG image of a bare board, checked for type, size and corruption."),
    (":material/center_focus_strong:", "2 · Detect", "YOLOv8n locates and classifies every defect in a single pass."),
    (":material/compare:", "3 · Verify", "Optional: detections on regions identical to a clean reference are dropped."),
    (":material/fact_check:", "4 · Decide", "Any defect above the threshold fails the board. Export JSON or CSV."),
]
with st.container(horizontal=True):
    for icon, title, text in steps:
        with st.container(border=True):
            st.markdown(f"{icon} **{title}**")
            st.caption(text)

# ---- Defect types -------------------------------------------------------------------------------
st.space("small")
st.subheader("Six defect types it detects", anchor=False)
for row in (DEFECT_TYPES[:3], DEFECT_TYPES[3:]):
    cols = st.columns(3)
    for col, (name, stem, text) in zip(cols, row, strict=True):
        with col.container(border=True, horizontal=True, vertical_alignment="center"):
            st.image(str(ASSETS / "defects" / f"{stem}.png"), width=84, alt=f"Close-up of a {name.lower()} defect")
            with st.container(gap=None):
                st.markdown(f"**{name}**")
                st.caption(text)

st.caption("Dataset: DeepPCB (Tang et al., 2019) · 1,500 image pairs · "
           "[github.com/tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB)")
footer()
