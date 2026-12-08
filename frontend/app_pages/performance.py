import altair as alt
import pandas as pd
import streamlit as st

from common import footer, graph, page_header, pct, read_json, resolve

page_header("Model performance", ":material/monitoring:",
            "YOLOv8n on the held-out DeepPCB test split. Every number is read from the evaluation files in "
            "`results/`, nothing is typed in.")

metrics = read_json("results/reports/test_metrics.json")
train = read_json("results/reports/training_summary.json")
resnet = read_json("results/reports/resnet_metrics.json")
ablation = read_json("results/reports/ablation_summary.json")

if not metrics:
    st.warning("No evaluation results yet. Run `python run.py evaluate` after training.", icon=":material/warning:")
    st.stop()

cs, op = metrics["coco_style"], metrics["operating_point"]
op5 = op["iou_0.5"]
clean = metrics.get("defect_free_templates")

with st.container(horizontal=True):
    st.metric("mAP@0.5", f"{cs['mAP50']:.3f}", border=True, help="Averaged over all confidence thresholds.")
    st.metric("mAP@0.5:0.95", f"{cs['mAP50-95']:.3f}", border=True, help="COCO metric; rewards tight boxes.")
    st.metric("Precision", f"{op5['precision']:.3f}", border=True, help=f"At the deployed threshold {op['conf']}.")
    st.metric("Recall", f"{op5['recall']:.3f}", border=True, help=f"At the deployed threshold {op['conf']}.")
    st.metric("F1-score", f"{op5['f1']:.3f}", border=True, help=f"At the deployed threshold {op['conf']}.")
    if clean:
        st.metric("Clean boards passed", pct(clean["PASS_rate"]), border=True,
                  help=f"Defect-free test templates that PASS ({clean['images']} boards).")
st.caption(f"{metrics['n_images']} test boards · deployed confidence threshold {op['conf']} · IoU ≥ 0.5 unless noted")

tabs = st.tabs(["Overview", "Per class", "Errors", "Improvements", "Training", "Baseline"])

# ---- Overview -----------------------------------------------------------------------------------
with tabs[0]:
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown("**Detection at the deployed threshold**")
        rows = [{"Matching": f"IoU ≥ {k.split('_')[1]}" + (" (DeepPCB criterion)" if k == "iou_0.33" else ""),
                 "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1"],
                 "TP": v["tp"], "FP": v["fp"], "FN": v["fn"]} for k, v in op.items() if k.startswith("iou")]
        tf = metrics.get("template_filter")
        if tf:
            rows += [{"Matching": f"IoU ≥ {k.split('_')[1]} + clean reference",
                      "Precision": tf[k]["precision"], "Recall": tf[k]["recall"], "F1": tf[k]["f1"],
                      "TP": tf[k]["tp"], "FP": tf[k]["fp"], "FN": tf[k]["fn"]} for k in ("iou_0.5", "iou_0.33")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Precision, recall and F1 under each matching rule",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Precision", "Recall", "F1")})
        notes = []
        if (sel := metrics.get("threshold_selection")) and sel.get("objective") == "f1_x_pass_rate":
            notes.append(f"The threshold {op['conf']} maximises F1 × clean-board PASS rate on the validation split "
                         f"(validation F1 {sel['val_f1_at_conf']:.3f}, PASS rate {pct(sel['val_pass_rate_at_conf'])}).")
        if tf:
            notes.append(f"The clean reference drops detections where fewer than {tf['min_diff_frac']:.1%} of the "
                         "box's pixels differ from an aligned defect-free template.")
        for n in notes:
            st.caption(n)
    with right:
        st.markdown("**Defect-free boards**")
        if clean:
            passed = clean["images"] - clean["false_FAIL"]
            st.markdown(f"**{passed} of {clean['images']}** clean test boards pass ({pct(clean['PASS_rate'])}). "
                        f"The other {clean['false_FAIL']} are rejected by false detections.")
            top = list(clean["false_detections_by_class"].items())[:3]
            if top:
                st.caption("Most common false detections: " + ", ".join(f"{k} ({v})" for k, v in top))
            by_group = pd.DataFrame({"Board design": list(clean["false_FAIL_by_group"]),
                                     "Falsely failed": list(clean["false_FAIL_by_group"].values())})
            st.dataframe(by_group, hide_index=True, height=250, alt="Falsely failed clean boards per board design")
        else:
            st.caption("Not measured: the raw DeepPCB templates were not found.")

    preds = sorted(resolve("results/predictions").glob("*_gt_vs_pred.jpg"))
    if preds:
        st.space("small")
        st.markdown("**Example predictions**")
        pick = st.selectbox("Test board", [p.name.replace("_gt_vs_pred.jpg", "") for p in preds], key="perf_sample")
        st.image(str(resolve("results/predictions") / f"{pick}_gt_vs_pred.jpg"), width="stretch",
                 alt=f"Board {pick}: ground truth on the left, model prediction on the right",
                 caption="Left: ground truth · Right: YOLOv8n prediction")

# ---- Per class ----------------------------------------------------------------------------------
with tabs[1]:
    pc = pd.DataFrame(metrics["per_class"]).rename(columns={"class": "Class", "precision": "Precision",
                                                           "recall": "Recall", "f1": "F1-score"})
    order = pc.sort_values("F1-score", ascending=False)["Class"].tolist()
    long = pc.melt(id_vars="Class", value_vars=["F1-score", "mAP50"], var_name="Metric", value_name="Score")
    long["Metric"] = long["Metric"].replace({"mAP50": "mAP@0.5"})
    lo = round(min(0.85, long["Score"].min() - 0.02), 2)
    xscale = alt.Scale(domain=[lo, 1.0], zero=False, nice=False)
    rule = alt.Chart(pc).mark_rule(strokeWidth=3, opacity=0.3).encode(
        x=alt.X("F1-score:Q", scale=xscale), x2="mAP50:Q", y=alt.Y("Class:N", sort=order, title=None))
    dots = alt.Chart(long).mark_circle(size=170, opacity=1).encode(
        x=alt.X("Score:Q", scale=xscale, title=f"Score (axis starts at {lo})"),
        y=alt.Y("Class:N", sort=order, title=None),
        color=alt.Color("Metric:N", legend=alt.Legend(orient="top", title=None)),
        tooltip=["Class", "Metric", alt.Tooltip("Score:Q", format=".3f")])
    st.markdown("**F1-score and mAP@0.5 by defect type**")
    st.altair_chart(rule + dots, height=320, alt="Dot plot of F1-score and mAP@0.5 for each defect type")
    st.caption("Short circuit and pin hole trail the other four: thin copper bridges resemble designed gaps, and "
               "designed drill holes on an unseen board design are mistaken for pin holes.")
    st.dataframe(pc.rename(columns={"mAP50": "mAP@0.5", "mAP50-95": "mAP@0.5:0.95"}), hide_index=True,
                 alt="Per-class precision, recall, F1 and mAP",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("Precision", "Recall", "F1-score", "mAP@0.5", "mAP@0.5:0.95")})

# ---- Errors -------------------------------------------------------------------------------------
with tabs[2]:
    c1, c2 = st.columns(2, gap="large")
    if g := graph(f"confusion_matrix_conf{op['conf']}_iou0.5.png"):
        c1.image(str(g), width="stretch", caption="Confusion matrix at the deployed threshold (counts)",
                 alt="Confusion matrix of defect types plus background at the deployed threshold")
    if g := graph("confusion_matrix_template_filter.png"):
        c2.image(str(g), width="stretch", caption="Same, with the clean-reference filter",
                 alt="Confusion matrix with the clean-reference filter applied")
    st.caption("Defect types are almost never confused with each other; nearly all errors are missed defects or "
               "false alarms on the background.")
    c3, c4 = st.columns(2, gap="large")
    if g := graph("test_PR_curve.png"):
        c3.image(str(g), width="stretch", caption="Precision-recall curve", alt="Precision-recall curve per class")
    if g := graph("test_F1_curve.png"):
        c4.image(str(g), width="stretch", caption="F1 against confidence", alt="F1-score against confidence threshold")

# ---- Improvements -------------------------------------------------------------------------------
with tabs[3]:
    st.markdown("**Fixing false FAILs on clean boards**")
    if ablation:
        ab = pd.DataFrame(ablation["rows"])
        long = ab.melt(id_vars="Variant", value_vars=["Recall", "F1", "Clean-board PASS rate"],
                       var_name="Measure", value_name="Value")
        left, right = st.columns([1.4, 1], gap="large")
        with left:
            measures = ["Recall", "F1", "Clean-board PASS rate"]
            variants = ab["Variant"].tolist()
            enc = dict(x=alt.X("Measure:N", sort=measures, axis=alt.Axis(labelAngle=0, title=None, labelLimit=300)),
                       xOffset=alt.XOffset("Variant:N", sort=variants),
                       y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format=".1f", title=None)))
            bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                **enc, color=alt.Color("Variant:N", sort=variants,
                                       scale=alt.Scale(range=["#9AA9A2", "#C8762D", "#0B6E4F"]),
                                       legend=alt.Legend(orient="top", direction="vertical", title=None,
                                                         labelLimit=400)),
                tooltip=["Variant", "Measure", alt.Tooltip("Value:Q", format=".3f")])
            labels = alt.Chart(long).mark_text(dy=-7, fontSize=11).encode(**enc, text=alt.Text("Value:Q", format=".3f"))
            st.altair_chart(bars + labels, height=380,
                            alt="Recall, F1 and clean-board PASS rate for the three model variants")
        with right:
            base, final = ab.iloc[0], ab.iloc[-1]
            st.metric("Clean boards passed", pct(final["Clean-board PASS rate"]),
                      delta=f"{(final['Clean-board PASS rate'] - base['Clean-board PASS rate']) * 100:+.1f} pts",
                      border=True)
            st.metric("Recall", f"{final['Recall']:.3f}", delta=f"{final['Recall'] - base['Recall']:+.3f}",
                      border=True)
            st.caption("Training with the clean templates as negatives, plus choosing the threshold by "
                       "F1 × PASS rate on validation data, passes far more clean boards while keeping recall.")
        st.dataframe(ab, hide_index=True, alt="Before and after comparison of the three variants",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ("Precision", "Recall", "F1", "Clean-board PASS rate", "mAP@0.5")})
        st.caption(ablation["note"])
    else:
        st.caption("Run `python src/compare_runs.py` to build the comparison.")
    if g := graph("threshold_selection.png"):
        st.image(str(g), width=720, caption="Threshold selection on the validation split",
                 alt="Validation F1, recall and PASS rate against the confidence threshold")

# ---- Training -----------------------------------------------------------------------------------
with tabs[4]:
    if train:
        with st.container(horizontal=True):
            st.metric("Epochs", f"{train['epochs_completed']} / {train['epochs_requested']}", border=True)
            st.metric("Batch size", train["batch"], border=True)
            st.metric("Image size", f"{train['imgsz']} px", border=True)
            st.metric("Training time", f"{train['train_time_min']} min", border=True)
        st.caption(f"Device: {train['gpu']}")
    for f, cap in (("loss_curves.png", "Training and validation losses"),
                   ("val_metrics_curves.png", "Validation metrics per epoch")):
        if g := graph(f):
            st.image(str(g), width="stretch", caption=cap, alt=cap)
    if train:
        with st.expander("All hyper-parameters", icon=":material/tune:"):
            st.json(train["hyperparameters"])

# ---- Baseline -----------------------------------------------------------------------------------
with tabs[5]:
    st.markdown("**ResNet18 patch classifier**")
    st.caption("ResNet18 classifies crops around defects whose position is already known (plus defect-free "
               "crops). It does not find defects, so its accuracy is not directly comparable with YOLOv8n's mAP.")
    if resnet:
        with st.container(horizontal=True):
            st.metric("Accuracy", f"{resnet['test_accuracy']:.3f}", border=True)
            st.metric("Macro precision", f"{resnet['macro_precision']:.3f}", border=True)
            st.metric("Macro recall", f"{resnet['macro_recall']:.3f}", border=True)
            st.metric("Macro F1", f"{resnet['macro_f1']:.3f}", border=True)
        c1, c2 = st.columns(2, gap="large")
        if g := graph("resnet_confusion_matrix.png"):
            c1.image(str(g), width="stretch", caption="Confusion matrix", alt="ResNet18 confusion matrix")
        if g := graph("resnet_training_curves.png"):
            c2.image(str(g), width="stretch", caption="Training curves", alt="ResNet18 training curves")
    else:
        st.caption("Not run yet: `python run.py resnet`.")
footer()
