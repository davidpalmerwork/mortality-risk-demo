"""Streamlit research dashboard for admission-time mortality risk (Step 4).

Loads the pre-trained XGBoost model and pre-computed evaluation artifacts
(never re-trains) and presents performance, single-admission prediction,
subgroup fairness, and behind-the-scenes model details.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import InputValidationError, predict_admission

ARTIFACT_DIR = Path("artifacts")

st.set_page_config(
    page_title="Admission Mortality Risk Explorer",
    page_icon="🏥",
    layout="wide",
)

# Calm clinical styling for header card, tags, and metric cards
st.markdown(
    """
    <style>
    .header-card {
        background-color: #FFFFFF;
        border: 1px solid #DCE4EC;
        border-left: 6px solid #1F6E8C;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .header-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #1E293B;
        margin: 0 0 0.35rem 0;
    }
    .header-question {
        font-size: 1.02rem;
        color: #475569;
        margin: 0 0 0.75rem 0;
    }
    .tag-pill {
        display: inline-block;
        background-color: #EBF4F8;
        color: #1F6E8C;
        border: 1px solid #C5DCE6;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .tag-warn {
        background-color: #FEF3C7;
        color: #92400E;
        border-color: #FDE68A;
    }
    .chart-caption {
        font-size: 0.88rem;
        color: #475569;
        margin-top: -0.5rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACT_DIR / "model.joblib")


@st.cache_data
def load_artifacts() -> tuple[dict, dict]:
    with open(ARTIFACT_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(ARTIFACT_DIR / "fairness.json", encoding="utf-8") as f:
        fairness = json.load(f)
    return metrics, fairness


def lookup_threshold_row(table: list[dict], threshold_prob: float) -> dict:
    """Return the pre-computed threshold row closest to threshold_prob."""
    return min(table, key=lambda r: abs(r["threshold"] - threshold_prob))


def main() -> None:
    model = load_model()
    metrics, fairness = load_artifacts()
    schema = metrics["schema"]
    xgb = metrics["xgboost"]
    base = metrics["baseline"]

    if "applied_threshold_pct" not in st.session_state:
        st.session_state["applied_threshold_pct"] = 5.0
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    # 1. Header Card
    st.markdown(
        """
        <div class="header-card">
            <div class="header-title">In-Hospital Mortality Risk Explorer</div>
            <div class="header-question">
                <strong>Research Question:</strong> When a patient is admitted to hospital, can we estimate their risk of dying during that stay using only information available at arrival?
            </div>
            <span class="tag-pill">Synthetic data</span>
            <span class="tag-pill tag-warn">Not for clinical use</span>
            <span class="tag-pill">Admission-time inputs only</span>
            <span class="tag-pill">XGBoost vs. Simple Baseline</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Alert-Threshold Control with Apply Button
    with st.container(border=True):
        t_col1, t_col2 = st.columns([4, 1], vertical_alignment="bottom")
        with t_col1:
            pending_pct = st.slider(
                "Alert threshold (% predicted risk above which an admission is flagged)",
                min_value=0.5,
                max_value=50.0,
                value=float(st.session_state["applied_threshold_pct"]),
                step=0.5,
                format="%.1f%%",
            )
        with t_col2:
            if st.button("Apply", type="primary", use_container_width=True):
                st.session_state["applied_threshold_pct"] = pending_pct

    applied_pct = st.session_state["applied_threshold_pct"]
    applied_prob = applied_pct / 100.0
    xgb_thr = lookup_threshold_row(xgb["threshold_table"], applied_prob)
    base_thr = lookup_threshold_row(base["threshold_table"], applied_prob)

    # 3. Row of Summary Cards Comparing with Simple Baseline
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "AUROC (95% CI)",
        f"{xgb['auroc']:.3f} ({xgb['auroc_ci_low']:.3f}–{xgb['auroc_ci_high']:.3f})",
        delta=f"{xgb['auroc'] - base['auroc']:+.3f} vs. baseline ({base['auroc']:.3f})",
    )
    c2.metric(
        "AUPRC (vs. 2.3% no-skill)",
        f"{xgb['auprc']:.3f}",
        delta=f"{xgb['auprc'] - base['auprc']:+.3f} vs. baseline ({base['auprc']:.3f})",
    )
    c3.metric(
        f"Deaths Caught at {applied_pct:.1f}%",
        f"{xgb_thr['caught']} / {metrics['n_test_deaths']}",
        delta=f"{xgb_thr['caught'] - base_thr['caught']:+d} vs. baseline ({base_thr['caught']})",
    )
    c4.metric(
        f"False Alarms at {applied_pct:.1f}%",
        f"{xgb_thr['false_alarms']}",
        delta=f"{xgb_thr['false_alarms'] - base_thr['false_alarms']:+d} vs. baseline ({base_thr['false_alarms']})",
        delta_color="inverse",
    )

    # 4. Tabs
    tab_perf, tab_pred, tab_fair, tab_bts = st.tabs(
        [
            "Model Performance",
            "Predict One Admission",
            "Fairness",
            "Behind the Scenes",
        ]
    )

    # --- TAB 1: MODEL PERFORMANCE ---
    with tab_perf:
        col_cm, col_roc = st.columns(2)

        with col_cm:
            z = [
                [xgb_thr["true_negatives"], xgb_thr["false_alarms"]],
                [xgb_thr["missed"], xgb_thr["caught"]],
            ]
            text = [
                [
                    f"Correct Non-Alert<br>{xgb_thr['true_negatives']}",
                    f"False Alarm<br>{xgb_thr['false_alarms']}",
                ],
                [
                    f"Missed Death<br>{xgb_thr['missed']}",
                    f"Caught Death<br>{xgb_thr['caught']}",
                ],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z,
                    x=["No Alert", "Alert Fired"],
                    y=["Survived", "Died"],
                    text=text,
                    texttemplate="%{text}",
                    colorscale=[[0, "#F1F5F9"], [1, "#1F6E8C"]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix at {applied_pct:.1f}% Alert Threshold",
                height=370,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            st.markdown(
                f'<p class="chart-caption">At a {applied_pct:.1f}% alert threshold, the model catches {xgb_thr["caught"]} of {metrics["n_test_deaths"]} deaths, misses {xgb_thr["missed"]}, and raises {xgb_thr["false_alarms"]} false alarms.</p>',
                unsafe_allow_html=True,
            )

        with col_roc:
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=xgb["roc_curve"]["fpr"],
                    y=xgb["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"XGBoost (AUROC {xgb['auroc']:.3f})",
                    line=dict(color="#1F6E8C", width=3),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=base["roc_curve"]["fpr"],
                    y=base["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"Simple Baseline (AUROC {base['auroc']:.3f})",
                    line=dict(color="#94A3B8", width=2, dash="dash"),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Coin Flip (0.500)",
                    line=dict(color="#CBD5E1", width=1, dash="dot"),
                )
            )
            fig_roc.update_layout(
                title="ROC Curve (Ranking Separation)",
                xaxis_title="False Alarm Rate",
                yaxis_title="Share of Deaths Caught (Sensitivity)",
                height=370,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
            )
            st.plotly_chart(fig_roc, use_container_width=True)
            st.markdown(
                '<p class="chart-caption">Curves closer to the top-left corner mean the model ranks high-risk admissions above low-risk ones more reliably.</p>',
                unsafe_allow_html=True,
            )

        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=xgb["calibration_curve"]["prob_pred"],
                y=xgb["calibration_curve"]["prob_true"],
                mode="lines+markers",
                name="XGBoost",
                line=dict(color="#1F6E8C", width=3),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=base["calibration_curve"]["prob_pred"],
                y=base["calibration_curve"]["prob_true"],
                mode="lines+markers",
                name="Simple Baseline",
                line=dict(color="#94A3B8", width=2, dash="dash"),
            )
        )
        max_cal = max(
            max(xgb["calibration_curve"]["prob_pred"]),
            max(xgb["calibration_curve"]["prob_true"]),
            0.15,
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[0, max_cal],
                y=[0, max_cal],
                mode="lines",
                name="Perfect Calibration",
                line=dict(color="#CBD5E1", width=1.5, dash="dot"),
            )
        )
        fig_cal.update_layout(
            title="Calibration Curve (Honesty of Risk Percentages)",
            xaxis_title="Predicted Mortality Risk",
            yaxis_title="Observed Mortality Rate",
            height=340,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_cal, use_container_width=True)
        st.markdown(
            '<p class="chart-caption">Points near the dotted diagonal show that when the model predicts a given risk percentage, roughly that share of patients actually died.</p>',
            unsafe_allow_html=True,
        )

    # --- TAB 2: PREDICT ONE ADMISSION ---
    with tab_pred:
        st.write(
            "Enter the 10 admission-time details below and click **Predict Mortality Risk** to see the model's estimate."
        )
        cats = schema["categories"]
        with st.form("predict_form"):
            p1, p2 = st.columns(2)
            with p1:
                age_val = st.slider("Age at admission (years)", 18, 110, 68)
                gender_val = st.selectbox("Sex", cats["gender"])
                adm_type_val = st.selectbox("Admission type", cats["admission_type"])
                adm_loc_val = st.selectbox("Admitted from", cats["admission_location"])
                ins_val = st.selectbox("Insurance", cats["insurance"])
            with p2:
                mar_val = st.selectbox("Marital status", cats["marital_status"])
                lang_val = st.selectbox("Language", cats["language"])
                ed_flag_str = st.selectbox(
                    "Came through Emergency Department?", ["Yes", "No"]
                )
                ed_hours_val = st.slider(
                    "Hours spent in ED before admission", 0.0, 48.0, 4.0, step=0.5
                )
                prev_adm_val = st.slider("Number of previous admissions", 0, 20, 1)

            submitted = st.form_submit_button("Predict Mortality Risk", type="primary")

        if submitted:
            came_from_ed_int = 1 if ed_flag_str == "Yes" else 0
            effective_ed_hours = ed_hours_val if came_from_ed_int == 1 else 0.0
            payload = {
                "age_at_admission": age_val,
                "came_from_ed": came_from_ed_int,
                "ed_hours": effective_ed_hours,
                "prev_admissions": prev_adm_val,
                "gender": gender_val,
                "admission_type": adm_type_val,
                "admission_location": adm_loc_val,
                "insurance": ins_val,
                "marital_status": mar_val,
                "language": lang_val,
            }
            try:
                res = predict_admission(payload, model=model, schema=schema)
                st.session_state["last_prediction"] = res
            except InputValidationError as err:
                st.error(f"Input rejected: {err}")

        if st.session_state["last_prediction"] is not None:
            prob = st.session_state["last_prediction"]["probability"]
            prob_pct = 100.0 * prob
            alert_triggered = prob >= applied_prob
            r1, r2 = st.columns(2)
            r1.metric("Predicted In-Hospital Mortality Risk", f"{prob_pct:.1f}%")
            r2.metric(
                f"Alert Status (Threshold {applied_pct:.1f}%)",
                "ALERT: High Risk" if alert_triggered else "Below Alert Threshold",
            )
            if alert_triggered:
                st.warning(
                    f"This admission's estimated risk ({prob_pct:.1f}%) meets or exceeds the {applied_pct:.1f}% alert threshold."
                )
            else:
                st.success(
                    f"This admission's estimated risk ({prob_pct:.1f}%) is below the {applied_pct:.1f}% alert threshold."
                )

    # --- TAB 3: FAIRNESS ---
    with tab_fair:
        st.write(
            "Subgroup performance on the 2,289 unseen test admissions (at the default 5.0% threshold). "
            "Any group with **fewer than 10 deaths** is flagged as **Too small to judge**."
        )
        fair_rows = []
        for dim_label, key in [
            ("Sex", "by_sex"),
            ("Age Group", "by_age_group"),
            ("Ethnic Group (race)", "by_ethnic_group"),
        ]:
            for row in fairness[key]:
                fair_rows.append({"Dimension": dim_label, **row})

        fair_df = pd.DataFrame(fair_rows)
        display_df = fair_df[
            [
                "Dimension",
                "group",
                "n_patients",
                "n_admissions",
                "n_deaths",
                "auroc",
                "sensitivity_at_5pct",
                "status",
            ]
        ].rename(
            columns={
                "group": "Group",
                "n_patients": "Patients",
                "n_admissions": "Admissions",
                "n_deaths": "Deaths",
                "auroc": "AUROC",
                "sensitivity_at_5pct": "Sensitivity @ 5%",
                "status": "Sample Size Check",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        fig_fair = go.Figure()
        colors = [
            "#94A3B8" if small else "#1F6E8C"
            for small in fair_df["too_small_to_judge"]
        ]
        fig_fair.add_trace(
            go.Bar(
                x=fair_df["group"],
                y=fair_df["auroc"],
                marker_color=colors,
                text=[
                    f"{v:.2f} (n={d} deaths)" if v is not None else "N/A"
                    for v, d in zip(fair_df["auroc"], fair_df["n_deaths"])
                ],
                textposition="outside",
            )
        )
        fig_fair.update_layout(
            title="AUROC by Patient Subgroup (Grey = Fewer than 10 Deaths, Too Small to Judge)",
            yaxis_title="AUROC",
            yaxis_range=[0, 1.15],
            height=380,
            margin=dict(l=20, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_fair, use_container_width=True)
        st.markdown(
            '<p class="chart-caption">Blue bars show groups with at least 10 test deaths; grey bars have fewer than 10 deaths and are too small to judge reliably.</p>',
            unsafe_allow_html=True,
        )

    # --- TAB 4: BEHIND THE SCENES ---
    with tab_bts:
        st.subheader("Exact Inputs Sent to the Model and Result Returned")
        if st.session_state["last_prediction"] is None:
            st.info(
                "No single-admission prediction has been run yet. Go to **Predict One Admission** and click **Predict Mortality Risk** to inspect the exact inputs and output here."
            )
        else:
            last = st.session_state["last_prediction"]
            bts_col1, bts_col2 = st.columns([2, 1])
            with bts_col1:
                inp_df = pd.DataFrame(
                    [
                        {"Input Feature": k, "Value Sent to Model": str(v)}
                        for k, v in last["validated_inputs"].items()
                    ]
                )
                st.dataframe(inp_df, use_container_width=True, hide_index=True)
            with bts_col2:
                prob_pct = 100.0 * last["probability"]
                st.metric("Raw Model Probability", f"{last['probability']:.4f} ({prob_pct:.1f}%)")
                st.metric("Applied Alert Threshold", f"{applied_prob:.3f} ({applied_pct:.1f}%)")
                st.metric(
                    "Decision",
                    "Alert Fired" if last["probability"] >= applied_prob else "No Alert",
                )

        st.subheader("Top Features Driving the XGBoost Model Overall")
        top_df = pd.DataFrame(metrics["top_features"]).sort_values("importance")
        fig_imp = go.Figure(
            go.Bar(
                x=top_df["importance"],
                y=top_df["feature"],
                orientation="h",
                marker_color="#1F6E8C",
            )
        )
        fig_imp.update_layout(
            title="Top 12 Encoded Features by Relative Importance",
            xaxis_title="Relative Importance",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.markdown(
            '<p class="chart-caption">Longer bars show which admission-time inputs the decision trees relied on most often across the training data.</p>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
