
import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.features import add_engineered_features


# PAGE CONFIGURATION

st.set_page_config(
    page_title="PlacePredict",
    page_icon="🎓",
    layout="wide"
)


# CUSTOM DASHBOARD DESIGN

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #eef2ff 0%,
        #f8fafc 55%,
        #e0f2fe 100%
    );
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #172554,
        #1e40af
    );
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,0.09);
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 8px;
    transition: 0.3s;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.22);
}

/* HEADINGS */

.section-title {
    color: #172554;
    font-size: 30px;
    font-weight: 800;
}

h2, h3 {
    color: #1e3a8a !important;
    font-weight: 700 !important;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #dbeafe;
    box-shadow: 0 5px 18px rgba(30,64,175,0.08);
}

/* FORM */

div[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #dbeafe;
    box-shadow: 0 6px 24px rgba(30,64,175,0.07);
}

/* BUTTONS */

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #4f46e5
    );
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    transition: 0.3s;
    box-shadow: 0 4px 12px rgba(37,99,235,0.2);
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: linear-gradient(
        90deg,
        #1d4ed8,
        #4338ca
    );
    color: white;
    transform: translateY(-2px);
}

/* TABLE */

div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 14px;
    padding: 8px;
    box-shadow: 0 4px 15px rgba(30,64,175,0.06);
}

/* ALERTS */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* DIVIDER */

hr {
    border-color: #cbd5e1;
    margin-top: 20px;
    margin-bottom: 20px;
}

/* FOOTER */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# LOAD MODEL AND DATA

@st.cache_resource
def load_model():
    return joblib.load("models/placement_model.pkl")


@st.cache_data
def load_reference_data():
    return pd.read_csv(
        "data/cleaned_student_career_success_dataset.csv"
    )


@st.cache_data
def load_input_columns():
    return joblib.load("models/input_columns.pkl")


try:

    model = load_model()
    reference_df = load_reference_data()
    input_columns = load_input_columns()

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.info(
        "Run cleaning.py and train_model.py before starting the dashboard."
    )

    st.stop()


# HEADER

st.markdown(
    '<div style="'
    'background:linear-gradient(120deg,#172554,#2563eb,#4f46e5);'
    'padding:45px 40px;'
    'border-radius:22px;'
    'margin-bottom:30px;'
    'box-shadow:0 8px 25px rgba(37,99,235,0.22);'
    '">'
    '<h1 style="'
    'color:white;'
    'font-size:54px;'
    'font-weight:900;'
    'letter-spacing:-1px;'
    'margin:0;'
    '">'
    '🎓 PlacePredict'
    '</h1>'
    '<p style="'
    'color:#dbeafe;'
    'font-size:23px;'
    'font-weight:500;'
    'margin-top:12px;'
    'margin-bottom:0;'
    '">'
    'Student Placement Prediction Using Machine Learning'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)


# SIDEBAR NAVIGATION

st.sidebar.markdown("""
<div style="text-align:center; padding:15px 5px;">
    <div style="font-size:42px;">🎓</div>
    <div style="font-size:25px; font-weight:800;">
        PlacePredict
    </div>
    <div style="font-size:12px;">
        STUDENT PLACEMENT SYSTEM
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Predict Placement",
        "Feature Importance",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Machine Learning Based Student Placement Prediction System"
)


# PAGE 1: PREDICT PLACEMENT

if page == "Predict Placement":

    st.markdown(
        '<div class="section-title">Predict Student Placement</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the student's academic performance, skills and "
        "experience to predict the placement result."
    )

    st.markdown("---")

    st.subheader("📋 Student Details")

    with st.form("placement_form"):

        input_data = {}

        col1, col2 = st.columns(2)

        for index, column in enumerate(input_columns):

            current_col = col1 if index % 2 == 0 else col2

            with current_col:

                if column not in reference_df.columns:

                    st.error(f"Missing input column: {column}")
                    continue

                series = reference_df[column]

                # NUMERICAL INPUTS

                if pd.api.types.is_numeric_dtype(series):

                    values = pd.to_numeric(
                        series,
                        errors="coerce"
                    ).dropna()

                    # CGPA INPUT: 1 TO 10

                    if column.strip().lower() == "cgpa":

                        default = (
                            float(values.median())
                            if len(values) > 0
                            else 7.0
                        )

                        default = max(
                            1.0,
                            min(10.0, default)
                        )

                        input_data[column] = st.number_input(
                            "CGPA (1 to 10)",
                            min_value=1.0,
                            max_value=10.0,
                            value=default,
                            step=0.1,
                            format="%.2f"
                        )

                    elif len(values) > 0:

                        minimum = float(values.min())
                        maximum = float(values.max())
                        default = float(values.median())

                        if minimum == maximum:
                            minimum -= 1
                            maximum += 1

                        if pd.api.types.is_integer_dtype(series):

                            input_data[column] = st.number_input(
                                column.replace("_", " "),
                                min_value=int(minimum),
                                max_value=int(maximum),
                                value=int(round(default)),
                                step=1
                            )

                        else:

                            input_data[column] = st.number_input(
                                column.replace("_", " "),
                                min_value=minimum,
                                max_value=maximum,
                                value=default,
                                step=0.1,
                                format="%.2f"
                            )

                    else:

                        input_data[column] = st.number_input(
                            column.replace("_", " "),
                            value=0.0
                        )

                # CATEGORICAL INPUTS

                else:

                    values = series.dropna().unique().tolist()

                    if len(values) > 0:

                        mode_values = series.mode(dropna=True)

                        default_value = (
                            mode_values.iloc[0]
                            if not mode_values.empty
                            else values[0]
                        )

                        default_index = (
                            values.index(default_value)
                            if default_value in values
                            else 0
                        )

                        input_data[column] = st.selectbox(
                            column.replace("_", " "),
                            options=values,
                            index=default_index
                        )

                    else:

                        input_data[column] = st.text_input(
                            column.replace("_", " "),
                            value=""
                        )

        st.write("")

        predict_button = st.form_submit_button(
            "🔍 Predict Placement",
            use_container_width=True
        )

    if predict_button:

        try:

            input_df = pd.DataFrame(
                [input_data],
                columns=input_columns
            )

            # FEATURE ENGINEERING

            input_df = add_engineered_features(input_df)

            # MODEL PREDICTION

            prediction = model.predict(input_df)[0]

            probability = model.predict_proba(input_df)[0]

            classes = model.named_steps["model"].classes_

            placed_index = list(classes).index(1)

            placed_probability = (
                probability[placed_index] * 100
            )

            st.markdown("---")

            st.subheader("🎯 Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                if prediction == 1:

                    st.success("🎉 PLACED")

                    st.markdown(
                        "### Student is predicted to be PLACED."
                    )

                else:

                    st.error("NOT PLACED")

                    st.markdown(
                        "### Student is predicted to be NOT PLACED."
                    )

            with result_col2:

                st.metric(
                    "Predicted Placement Probability",
                    f"{placed_probability:.2f}%"
                )

                st.progress(
                    int(round(placed_probability))
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# PAGE 2: FEATURE IMPORTANCE

elif page == "Feature Importance":

    st.markdown(
        '<div class="section-title">Feature Importance</div>',
        unsafe_allow_html=True
    )

    st.write(
        "These charts show which student features contribute "
        "most to the predictions made by each machine learning model."
    )

    st.markdown("---")

    def show_importance_chart(
        file_path,
        title,
        importance_column="Importance"
    ):

        if not os.path.exists(file_path):

            st.warning(
                f"{file_path} not found. Run train_model.py first."
            )

            return

        importance_df = pd.read_csv(file_path)

        if "Feature" not in importance_df.columns:
            st.warning("Feature column not found in the CSV file.")
            return

        if importance_column not in importance_df.columns:
            st.warning(
                f"{importance_column} column not found in the CSV file."
            )
            return

        importance_df = importance_df.sort_values(
            by=importance_column,
            ascending=False
        ).head(15)

        importance_df["Feature"] = (
            importance_df["Feature"]
            .str.replace("numeric__", "", regex=False)
            .str.replace("categorical__", "", regex=False)
            .str.replace("_", " ", regex=False)
        )

        importance_df = importance_df.sort_values(
            by=importance_column,
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(11, 6))

        bars = ax.barh(
            importance_df["Feature"],
            importance_df[importance_column],
            color="#3b82f6",
            edgecolor="#1e40af",
            height=0.65
        )

        ax.set_title(
            title,
            fontsize=16,
            fontweight="bold",
            color="#172554",
            pad=18
        )

        ax.set_xlabel(
            "Feature Importance",
            fontsize=11
        )

        ax.set_ylabel(
            "Student Features",
            fontsize=11
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.25
        )

        ax.set_axisbelow(True)

        for bar in bars:

            width = bar.get_width()

            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:.3f}",
                va="center",
                fontsize=9
            )

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

    # LOGISTIC REGRESSION

    st.subheader("📊 Logistic Regression Feature Importance")

    st.write(
        "Importance is calculated using the absolute values "
        "of Logistic Regression coefficients."
    )

    show_importance_chart(
        "logistic_regression_feature_importance.csv",
        "Top 15 Logistic Regression Features"
    )

    st.markdown("---")

    # RANDOM FOREST

    st.subheader("🌳 Random Forest Feature Importance")

    show_importance_chart(
        "random_forest_feature_importance.csv",
        "Top 15 Random Forest Features"
    )

    st.markdown("---")

    # DECISION TREE

    st.subheader("🌲 Decision Tree Feature Importance")

    show_importance_chart(
        "decision_tree_feature_importance.csv",
        "Top 15 Decision Tree Features"
    )


# PAGE 3: MODEL PERFORMANCE

elif page == "Model Performance":

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Comparison of the three trained machine learning models."
    )

    st.markdown("---")

    performance_path = "model_comparison.csv"

    if os.path.exists(performance_path):

        performance_df = pd.read_csv(performance_path)

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]

        for column in metric_columns:

            if column in performance_df.columns:

                performance_df[column] = (
                    performance_df[column] * 100
                ).round(2)

        st.dataframe(
            performance_df,
            use_container_width=True,
            hide_index=True
        )

        if "F1 Score" in performance_df.columns:

            best_model = performance_df.loc[
                performance_df["F1 Score"].idxmax()
            ]

            st.markdown("---")

            st.subheader("🏆 Best Performing Model")

            st.success(
                f"Best Model: {best_model['Model']}"
            )

            st.metric(
                "F1 Score",
                f"{best_model['F1 Score']:.2f}%"
            )

    else:

        st.warning(
            "Model comparison file not found. "
            "Run train_model.py first."
        )


# FOOTER

st.markdown("---")

st.markdown(
    '<div style="text-align:center; color:#64748b; '
    'padding:15px; font-size:14px;">'
    '🎓 <b>PlacePredict</b> | '
    'Student Placement Prediction System | '
    'Machine Learning Mini Project'
    '</div>',
    unsafe_allow_html=True
)   