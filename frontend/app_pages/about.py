import streamlit as st

from common import footer, page_header

page_header("About PCB-Vision", ":material/info:",
            "An academic project on automated PCB inspection with deep learning.")

st.markdown(
    "PCB-Vision is a prototype automated optical inspection (AOI) system. It finds and locates manufacturing "
    "defects on printed circuit boards with a fine-tuned YOLOv8n detector and turns them into a PASS/FAIL "
    "decision with an annotated, explainable report."
)
with st.container(horizontal=True, gap="small"):
    for tech in ("Python", "PyTorch", "Ultralytics YOLOv8", "torchvision", "OpenCV", "NumPy", "pandas",
                 "scikit-learn", "Matplotlib", "Streamlit"):
        st.badge(tech, color="gray")

st.space("small")
left, right = st.columns(2, gap="medium")
with left.container(border=True, height="stretch"):
    st.markdown(":material/dataset: **Dataset: DeepPCB**")
    st.markdown(
        "- 1,500 aligned pairs of a defective image and a defect-free template, 640 × 640, binarised\n"
        "- 10,013 annotated defects across six types\n"
        "- Official split kept: 500 test boards untouched; 1,000 split 850 / 150 for training and validation\n"
        "- The 850 training templates are added as defect-free examples"
    )
    st.caption("Tang, He, Huang and Yang, *Online PCB Defect Detector on a New PCB Defect Dataset*, "
               "arXiv:1902.06197, 2019 · [github.com/tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB)")
with right.container(border=True, height="stretch"):
    st.markdown(":material/memory: **Model: YOLOv8n**")
    st.markdown(
        "- **Backbone:** convolution and C2f blocks extract features at three scales\n"
        "- **Neck:** PAN-FPN mixes fine and coarse features, important for defects about 18 px wide\n"
        "- **Head:** decoupled and anchor-free; CIoU and DFL loss for boxes, BCE for classes\n"
        "- About 3 million parameters: fits a 4 GB laptop GPU and runs in about 5 ms per image"
    )
    st.caption("Baseline for comparison: a ResNet18 patch classifier.")

with st.container(border=True):
    st.markdown(":material/route: **Method**")
    st.markdown(
        "1. Inspect and verify the original annotations, then convert them to YOLO format.\n"
        "2. Fine-tune COCO-pretrained YOLOv8n on the training boards and their clean templates "
        "(AdamW, cosine learning rate, mixed precision, mosaic and flip augmentation).\n"
        "3. Choose the confidence threshold on the validation split by F1 × clean-board PASS rate.\n"
        "4. Evaluate once on the untouched test split: precision, recall, F1, mAP and the PASS rate on "
        "defect-free boards.\n"
        "5. Optionally compare each detection with an aligned clean reference (Otsu, XOR, morphological opening)."
    )

st.space("small")
st.subheader("Team", anchor=False)
team = [
    ("Guranshdeep Singh", "Dataset & image processing",
     "DeepPCB analysis, YOLO conversion and split, label verification, preprocessing, clean-reference filter."),
    ("Ayush Sihag", "Model training & evaluation",
     "YOLOv8n transfer learning, GPU training setup, metrics, threshold selection, error analysis, ResNet18 baseline."),
    ("Parth Kanwar", "Application & documentation",
     "Inference pipeline, PASS/FAIL reports, this Streamlit app, command-line tool, tests and README."),
]
with st.container(horizontal=True):
    for name, role, work in team:
        with st.container(border=True):
            st.markdown(f":material/person: **{name}**")
            st.badge(role, color="primary")
            st.caption(work)
st.caption("All members shared problem selection, review of results, the limitations analysis and the final report.")

with st.expander("Limitations", icon=":material/report:"):
    st.markdown(
        "- Trained only on binarised, aligned DeepPCB images; colour photos, other resolutions and assembled "
        "boards are outside what the model has learned.\n"
        "- Board designs never seen in training can still be rejected (most remaining false FAILs).\n"
        "- Outputs are bounding boxes, not pixel masks, so defect area is not measured.\n"
        "- The PASS/FAIL rule is a demonstration, not a certified industrial quality standard."
    )
footer()
