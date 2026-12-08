# PCB-Vision

Automated PCB defect inspection, deployed with Streamlit. Upload an image of a bare printed circuit board
(or pick one of the sample test boards): a fine-tuned **YOLOv8n** detector finds and classifies six defect
types (open circuit, short circuit, mouse bite, spur, spurious copper, pin hole) and the app gives a
**PASS/FAIL** decision with an annotated image and a JSON/CSV report.

- Trained on the public [DeepPCB](https://github.com/tangsanli5201/DeepPCB) dataset (Tang et al., 2019).
- Test results on 500 unseen boards: mAP@0.5 0.964, 95.9% of defects found, 88.2% of defect-free boards pass.
- Runs on CPU in the cloud, so an inspection takes a few hundred milliseconds instead of ~5 ms on a GPU.

This repository holds only what the web app needs at run time (code, trained model, evaluation results and
11 sample boards). Training, evaluation and the full documentation are in the main project.

Run locally:

```
pip install -r requirements.txt
streamlit run app.py
```

Academic project (UCS668) by Guranshdeep Singh, Ayush Sihag and Parth Kanwar.

*The PASS/FAIL rule is a demonstration, not a certified industrial quality-control standard.*
