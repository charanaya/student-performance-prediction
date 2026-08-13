import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# Load Model
# --------------------------------------------------

model = joblib.load("student_performance_model.pkl")


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.title {
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 17px;
    color: #9ca3af;
    margin-bottom: 30px;
}

.section-title {
    font-size: 23px;
    font-weight: 600;
    margin-top: 15px;
    margin-bottom: 15px;
}

.result-card {
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
    border: 1px solid #374151;
}

.score {
    font-size: 48px;
    font-weight: 700;
}

.result-label {
    font-size: 18px;
    color: #9ca3af;
}

.info-card {
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #374151;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    '<div class="title">🎓 Student Performance Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning based system to predict a student\'s final examination score.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# Main Layout
# --------------------------------------------------

left, right = st.columns([1.4, 1])


# --------------------------------------------------
# Student Input Section
# --------------------------------------------------

with left:

    st.markdown(
        '<div class="section-title">📚 Student Academic Details</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        study_hours = st.number_input(
            "📖 Study Hours per Day",
            min_value=0.0,
            max_value=15.0,
            value=4.0,
            step=0.5
        )

        previous_score = st.number_input(
            "📝 Previous Exam Score",
            min_value=0.0,
            max_value=100.0,
            value=65.0,
            step=1.0
        )

        midterm_score = st.number_input(
            "📊 Midterm Score",
            min_value=0.0,
            max_value=100.0,
            value=68.0,
            step=1.0
        )

    with col2:

        attendance = st.number_input(
            "📅 Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=1.0
        )

        assignment_score = st.number_input(
            "📚 Assignment Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=1.0
        )

        sleep_hours = st.number_input(
            "😴 Sleep Hours per Day",
            min_value=0.0,
            max_value=15.0,
            value=7.0,
            step=0.5
        )

    extracurricular = st.selectbox(
        "🏆 Participates in Extracurricular Activities?",
        ["No", "Yes"]
    )

    extra_value = 1 if extracurricular == "Yes" else 0

    st.write("")

    predict_button = st.button(
        "🔮 Predict Final Score",
        use_container_width=True
    )


# --------------------------------------------------
# Information Section
# --------------------------------------------------

with right:

    st.markdown(
        '<div class="section-title">🤖 About the Model</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">

    <b>Machine Learning Algorithm</b><br>
    Linear Regression

    <br><br>

    <b>Input Features</b><br>
    • Study Hours<br>
    • Attendance<br>
    • Previous Score<br>
    • Assignment Score<br>
    • Midterm Score<br>
    • Sleep Hours<br>
    • Extracurricular Activities

    <br><br>

    <b>Prediction Target</b><br>
    Final Examination Score

    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if predict_button:

    input_data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_score": [previous_score],
        "assignment_score": [assignment_score],
        "midterm_score": [midterm_score],
        "sleep_hours": [sleep_hours],
        "extracurricular": [extra_value]
    })

    prediction = model.predict(input_data)[0]

    prediction = max(0, min(100, prediction))

    # Performance category
    if prediction >= 90:
        category = "Excellent 🌟"

    elif prediction >= 75:
        category = "Good 👍"

    elif prediction >= 60:
        category = "Average 📚"

    else:
        category = "Needs Improvement 💪"


    # --------------------------------------------------
    # Result
    # --------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🎯 Prediction Result</div>',
        unsafe_allow_html=True
    )

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Predicted Final Score",
            f"{prediction:.2f} / 100"
        )

    with result_col2:

        st.metric(
            "Performance Level",
            category
        )

    with result_col3:

        st.metric(
            "Model",
            "Linear Regression"
        )


    # Progress bar

    st.write("")

    st.progress(
        int(prediction),
        text=f"Predicted Score: {prediction:.2f}%"
    )


    # Recommendation

    if prediction >= 90:

        st.success(
            "🌟 Excellent performance! Keep maintaining your current study habits."
        )

    elif prediction >= 75:

        st.success(
            "👍 Good performance! Consistent preparation can help improve the score further."
        )

    elif prediction >= 60:

        st.warning(
            "📚 Average performance. Increasing study time and maintaining attendance may help."
        )

    else:

        st.error(
            "💪 More preparation may be helpful. Focus on consistent study and academic activities."
        )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")

st.caption(
    "🎓 Student Performance Prediction | Machine Learning Project"
)