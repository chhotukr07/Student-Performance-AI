import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_csv, validate_dataset
from src.preprocessing import (
    clean_dataset,
    dataset_summary,
    get_prediction_features,
    outlier_bounds,
    performance_category,
)
from src.model_training import train_models, save_model, load_model
from src.prediction import predict_grade, predict_bulk
from src.recommendations import recommendations, risk_assessment
from src.feature_selection import correlation_with_target, model_feature_importance
from src.report_generator import generate_student_report
from database.database import PredictionDatabase
from utils.helpers import format_columns


st.set_page_config(page_title="Student Performance AI", layout="wide", page_icon="🎓")

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
[data-testid="stMetric"] {background: #111827; border: 1px solid #334155; border-radius: 12px; padding: 16px;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {color: #CBD5E1 !important;}
[data-testid="stMetricValue"] {color: #F8FAFC !important;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #CBD5E1 !important;}
.dashboard-subtitle {color: #CBD5E1; font-size: 1.05rem; line-height: 1.55; margin: 0.5rem 0 1.5rem;}
div.stButton > button {border-radius: 8px;}
</style>
""", unsafe_allow_html=True)

DATABASE = PredictionDatabase()


@st.cache_data
def load_default(subject: str) -> pd.DataFrame:
    return load_csv(f"data/student-{subject}.csv", subject)


def get_data():
    if "data" not in st.session_state:
        st.session_state.data = load_default("mat")
    return st.session_state.data


def train_current(scenario: str):
    df = get_data()
    df = clean_dataset(df)
    use_grades = scenario == "With G1 and G2"
    features = get_prediction_features(df, use_grades)
    st.session_state["features"] = features
    st.session_state["scenario"] = scenario
    bundle = train_models(df, features)
    st.session_state["bundle"] = bundle
    return bundle


def ensure_bundle(scenario: str):
    key = f"bundle_{scenario}"
    if key not in st.session_state:
        df = clean_dataset(get_data())
        features = get_prediction_features(df, scenario == "With G1 and G2")
        st.session_state[key] = train_models(df, features)
    return st.session_state[key]


pages = [
    "Home Dashboard", "Dataset Management", "Data Preprocessing", "Student Analytics",
    "Data Visualization", "Machine Learning Models", "Model Evaluation",
    "Individual Prediction", "Bulk Prediction", "Student Comparison",
    "At-Risk Students", "Performance Recommendations", "Prediction History",
    "Report Generation", "About Project",
]
page = st.sidebar.radio("Navigation", pages)

st.sidebar.markdown("---")
scenario = st.sidebar.selectbox("Prediction Scenario", ["With G1 and G2", "Early Prediction"])
subject = st.sidebar.selectbox("Default Dataset", ["mat", "por"], format_func=lambda x: "Mathematics" if x == "mat" else "Portuguese")

if "last_subject" not in st.session_state:
    st.session_state.last_subject = subject
if subject != st.session_state.last_subject:
    st.session_state.data = load_default(subject)
    st.session_state.last_subject = subject

df = get_data()

if page == "Home Dashboard":
    st.title("🎓 Student Performance Dashboard")
    st.markdown(
        '<p class="dashboard-subtitle">An intelligent machine learning platform to analyze student academic performance, predict final grades, identify at-risk students, and generate data-driven insights.</p>',
        unsafe_allow_html=True,
    )
    numeric_g3 = pd.to_numeric(df["G3"], errors="coerce")
    low_count = int((numeric_g3 < 10).sum())
    good_count = int((numeric_g3 >= 14).sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", len(df))
    col2.metric("Average Final Grade", f"{numeric_g3.mean():.2f}")
    col3.metric("Lowest / Highest", f"{numeric_g3.min():.0f} / {numeric_g3.max():.0f}")
    col4.metric("Low / Good Performance", f"{low_count} / {good_count}")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(df, x="G3", nbins=21, title="Final Grade Distribution", color_discrete_sequence=["#2563eb"])
        fig.update_layout(bargap=0.08)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        if "studytime" in df:
            fig = px.box(df, x="studytime", y="G3", title="Study Time vs Final Grade",
                         category_orders={"studytime": [1, 2, 3, 4]}, color_discrete_sequence=["#0d9488"])
            st.plotly_chart(fig, use_container_width=True)

elif page == "Dataset Management":
    st.title("Dataset Management")
    uploaded = st.file_uploader("Upload a student CSV", type=["csv"])
    if uploaded:
        try:
            uploaded_df = load_csv(uploaded, "uploaded")
            valid, message = validate_dataset(uploaded_df)
            if valid:
                st.success(message)
                st.session_state.data = uploaded_df
                df = uploaded_df
            else:
                st.error(message)
        except ValueError as exc:
            st.error(str(exc))
    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", len(df))
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing Cells", int(df.isna().sum().sum()))
    st.subheader("Data Types")
    st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values}), use_container_width=True)
    st.download_button("Download Current Dataset", df.to_csv(index=False).encode("utf-8"),
                       "processed_students.csv", "text/csv")

elif page == "Data Preprocessing":
    st.title("Data Preprocessing")
    summary = dataset_summary(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Duplicate Records", summary["duplicate_rows"])
    c2.metric("Missing Cells", summary["missing_cells"])
    c3.metric("Columns", summary["columns"])
    st.subheader("Missing Values by Column")
    missing = df.isna().sum()
    st.dataframe(missing[missing > 0].rename("Missing Count"), use_container_width=True)
    cleaned = clean_dataset(df)
    st.success(f"Processed view: {len(cleaned)} rows; missing values and duplicate records handled.")
    st.dataframe(cleaned.head(), use_container_width=True)
    st.download_button("Download Cleaned Dataset", cleaned.to_csv(index=False).encode("utf-8"),
                       "cleaned_students.csv", "text/csv")

elif page == "Student Analytics":
    st.title("Student Analytics")
    cleaned = clean_dataset(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean G3", f"{cleaned['G3'].mean():.2f}")
    c2.metric("Median G3", f"{cleaned['G3'].median():.2f}")
    c3.metric("G3 Standard Deviation", f"{cleaned['G3'].std():.2f}")
    st.subheader("Statistical Summary")
    st.dataframe(cleaned.describe(include="all").transpose(), use_container_width=True)
    st.subheader("Correlation with Final Grade")
    st.dataframe(correlation_with_target(cleaned), use_container_width=True)

elif page == "Data Visualization":
    st.title("Data Visualization")
    cleaned = clean_dataset(df)
    with st.expander("Interactive Filters", expanded=False):
        cols = st.columns(3)
        filtered = cleaned.copy()
        if "sex" in cleaned:
            sex = cols[0].multiselect("Gender", sorted(cleaned["sex"].dropna().unique()), default=sorted(cleaned["sex"].dropna().unique()))
            filtered = filtered[filtered["sex"].isin(sex)]
        if "age" in cleaned:
            age_range = cols[1].slider("Age", int(cleaned["age"].min()), int(cleaned["age"].max()),
                                       (int(cleaned["age"].min()), int(cleaned["age"].max())))
            filtered = filtered[filtered["age"].between(*age_range)]
        if "failures" in cleaned:
            failures = cols[2].multiselect("Previous Failures", sorted(cleaned["failures"].unique()),
                                           default=sorted(cleaned["failures"].unique()))
            filtered = filtered[filtered["failures"].isin(failures)]

    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(filtered, x="G3", nbins=21, title="Final Grade Distribution"), use_container_width=True)
        if {"G1", "G3"} <= set(filtered):
            st.plotly_chart(px.scatter(filtered, x="G1", y="G3", color="G2" if "G2" in filtered else None,
                                       title="G1 vs G3 Comparison"), use_container_width=True)
        if "absences" in filtered:
            st.plotly_chart(px.scatter(filtered, x="absences", y="G3", title="Absences vs Final Grade",
                                       ), use_container_width=True)
    with right:
        if "G2" in filtered:
            st.plotly_chart(px.scatter(filtered, x="G2", y="G3", title="G2 vs G3 Comparison",
                                       ), use_container_width=True)
        if "failures" in filtered:
            st.plotly_chart(px.box(filtered, x="failures", y="G3", title="Previous Failures vs Performance"),
                            use_container_width=True)
        numeric = filtered.select_dtypes(include=np.number)
        if numeric.shape[1] >= 2:
            st.plotly_chart(px.imshow(numeric.corr(), text_auto=".2f", aspect="auto", title="Correlation Heatmap"),
                            use_container_width=True)

elif page in {"Machine Learning Models", "Model Evaluation"}:
    st.title(page)
    if st.button("Train and Compare Models", type="primary"):
        with st.spinner("Training four regression models..."):
            bundle = train_current(scenario)
        st.success(f"Best model: {bundle['best_name']}")
    bundle = ensure_bundle(scenario)
    metrics = bundle["metrics"]
    st.subheader("Model Comparison")
    st.dataframe(metrics, use_container_width=True)
    st.plotly_chart(px.bar(metrics, x="Model", y="RMSE", title="RMSE by Model"), use_container_width=True)
    if page == "Model Evaluation":
        actual = bundle["y_test"].to_numpy()
        predicted = bundle["predictions"][bundle["best_name"]]
        comparison = pd.DataFrame({"Actual": actual, "Predicted": predicted})
        comparison["Error"] = comparison["Predicted"] - comparison["Actual"]
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.scatter(comparison, x="Actual", y="Predicted", title="Actual vs Predicted",
                                       ), use_container_width=True)
        with right:
            st.plotly_chart(px.histogram(comparison, x="Error", nbins=25, title="Prediction Error Distribution"),
                            use_container_width=True)
        st.caption("Metrics describe continuous grade prediction. R² is not classification accuracy.")

elif page == "Individual Prediction":
    st.title("Individual Student Grade Prediction")
    st.info("G1 and G2 are included only in the 'With G1 and G2' scenario.")
    bundle = ensure_bundle(scenario)
    features = bundle["feature_columns"]
    values = {}
    with st.form("individual_prediction"):
        cols = st.columns(3)
        if "age" in features:
            values["age"] = cols[0].number_input("Age", 15, 30, 17)
        if "sex" in features:
            values["sex"] = cols[1].selectbox("Gender", ["F", "M"])
        if "studytime" in features:
            values["studytime"] = cols[2].select_slider("Study Time", [1, 2, 3, 4], value=2)
        cols = st.columns(3)
        if "failures" in features:
            values["failures"] = cols[0].number_input("Previous Failures", 0, 4, 0)
        if "absences" in features:
            values["absences"] = cols[1].number_input("Absences", 0, 93, 3)
        if "schoolsup" in features:
            values["schoolsup"] = cols[2].selectbox("School Support", ["no", "yes"])
        cols = st.columns(3)
        if "famsup" in features:
            values["famsup"] = cols[0].selectbox("Family Support", ["no", "yes"])
        if "internet" in features:
            values["internet"] = cols[1].selectbox("Internet Access", ["no", "yes"])
        if "G1" in features:
            values["G1"] = cols[2].slider("First Period Grade (G1)", 0, 20, 10)
        if "G2" in features:
            values["G2"] = st.slider("Second Period Grade (G2)", 0, 20, 10)
        submitted = st.form_submit_button("Predict Final Grade", type="primary")
    if submitted:
        grade = predict_grade(bundle, values)
        category = performance_category(grade)
        risk = risk_assessment(grade, values.get("failures", 0), values.get("absences", 0))
        suggestions = recommendations(values, grade)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Grade", f"{grade:.2f} / 20")
        c2.metric("Performance Category", category)
        c3.metric("Risk Level", risk)
        st.subheader("Model-Based Academic Insights")
        for suggestion in suggestions:
            st.write(f"- {suggestion}")
        DATABASE.add_prediction(datetime.now().isoformat(timespec="minutes"), json.dumps(values),
                                 grade, category, risk)
        st.session_state.last_prediction = {
            "values": values, "grade": grade, "category": category, "risk": risk,
            "suggestions": suggestions,
        }
        st.success("Prediction saved to history.")

elif page == "Bulk Prediction":
    st.title("Bulk Student Prediction")
    uploaded = st.file_uploader("Upload bulk student CSV", type=["csv"], key="bulk")
    if uploaded:
        bulk_df = load_csv(uploaded, "bulk")
        bundle = ensure_bundle(scenario)
        try:
            grades = predict_bulk(bundle, bulk_df)
            result = bulk_df.copy()
            result["Predicted_G3"] = grades
            result["Performance_Category"] = [performance_category(grade) for grade in grades]
            result["Risk_Level"] = [
                risk_assessment(grade, int(row.get("failures", 0)), int(row.get("absences", 0)))
                for grade, (_, row) in zip(grades, result.iterrows())
            ]
            st.dataframe(result, use_container_width=True)
            st.download_button("Download Predictions", result.to_csv(index=False).encode("utf-8"),
                               "bulk_predictions.csv", "text/csv")
        except ValueError as exc:
            st.error(str(exc))

elif page == "Student Comparison":
    st.title("Student Comparison")
    cleaned = clean_dataset(df)
    if "G3" not in cleaned:
        st.error("G3 is required.")
    else:
        options = [f"{i}: G3={row['G3']}" for i, row in cleaned.head(300).iterrows()]
        selected = st.multiselect("Select students", options, default=options[:2])
        if len(selected) >= 2:
            indexes = [int(option.split(":")[0]) for option in selected]
            comparison = cleaned.loc[indexes]
            st.dataframe(comparison, use_container_width=True)
            if "sex" in comparison:
                st.plotly_chart(px.bar(comparison.reset_index(), x="index", y="G3",
                                       color="sex", title="Compared Final Grades"), use_container_width=True)

elif page == "At-Risk Students":
    st.title("At-Risk Students")
    cleaned = clean_dataset(df)
    grade_series = pd.to_numeric(cleaned["G3"], errors="coerce")
    cleaned["Risk_Level"] = [
        risk_assessment(grade, int(row.get("failures", 0) if pd.notna(row.get("failures", 0)) else 0),
                        int(row.get("absences", 0) if pd.notna(row.get("absences", 0)) else 0))
        for grade, (_, row) in zip(grade_series, cleaned.iterrows())
    ]
    filtered = cleaned[cleaned["Risk_Level"].isin(["Medium", "High"])]
    st.metric("Students Requiring Attention", len(filtered))
    st.dataframe(filtered.sort_values("G3").head(100), use_container_width=True)
    st.caption("Risk labels are decision-support indicators, not definitive judgments.")

elif page == "Performance Recommendations":
    st.title("Performance Recommendations")
    cleaned = clean_dataset(df)
    numeric = pd.to_numeric(cleaned["G3"], errors="coerce")
    candidates = cleaned.assign(G3=numeric).sort_values("G3").head(20)
    st.write("Recommended actions for the lowest-performing sample:")
    for _, row in candidates.iterrows():
        student_values = row.to_dict()
        suggestions = recommendations(student_values, float(row["G3"]))
        with st.expander(f"Student row {row.name} - G3: {row['G3']:.1f}"):
            for suggestion in suggestions:
                st.write(f"- {suggestion}")

elif page == "Prediction History":
    st.title("Prediction History")
    records = DATABASE.get_predictions()
    if records:
        history = pd.DataFrame(records, columns=[
            "ID", "Prediction Date", "Student Information", "Predicted Grade",
            "Performance Category", "Risk Level",
        ])
        st.dataframe(history, use_container_width=True)
        col1, col2 = st.columns(2)
        selected = col1.number_input("Prediction ID to delete", min_value=1, step=1)
        if col1.button("Delete Selected"):
            DATABASE.delete_prediction(int(selected))
            st.rerun()
        if col2.button("Clear All History"):
            DATABASE.clear_all()
            st.rerun()
    else:
        st.info("No prediction records yet.")

elif page == "Report Generation":
    st.title("Report Generation")
    if "last_prediction" not in st.session_state:
        st.warning("Create an individual prediction first.")
    else:
        prediction = st.session_state.last_prediction
        bundle = ensure_bundle(scenario)
        if st.button("Generate PDF Report", type="primary"):
            report_path = f"reports/generated_reports/student_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            generate_student_report(
                report_path,
                "Student Performance Prediction Report",
                prediction["values"],
                prediction["grade"],
                prediction["category"],
                prediction["risk"],
                prediction["suggestions"],
                bundle["metrics"],
            )
            with open(report_path, "rb") as report:
                st.download_button("Download PDF Report", report.read(),
                                   file_name=Path(report_path).name, mime="application/pdf")
        st.download_button("Download Analysis CSV",
                           df.to_csv(index=False).encode("utf-8"),
                           "student_analysis.csv", "text/csv")

elif page == "About Project":
    st.title("About the Project")
    st.markdown("""
    This application uses the UCI Student Performance datasets to support academic analytics
    and machine learning-based grade estimation. It provides two scenarios:

    - **With G1 and G2:** later-stage prediction using previous period grades.
    - **Early Prediction:** estimates using earlier information, without G1/G2.

    The project follows responsible-use principles: predictions are estimates and should not
    replace educator judgment or be treated as definitive judgments about students.
    """)
