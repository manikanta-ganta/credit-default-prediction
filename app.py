import json
import os

import pandas as pd
import streamlit as st
from xgboost import XGBClassifier


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Credit Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==================================================
# CUSTOM CSS - BLUE GLASSMORPHISM LIGHT THEME
# ==================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --navy: #18365f;
    --blue: #1769e8;
    --blue-dark: #0754df;
    --muted: #627da5;
    --line: #c9ddff;
    --green: #079b75;
    --red: #d94848;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(74, 157, 255, 0.16), transparent 24rem),
        radial-gradient(circle at 88% 18%, rgba(119, 188, 255, 0.12), transparent 22rem),
        linear-gradient(135deg, #edf5ff 0%, #f8fbff 52%, #e8f2ff 100%);
    font-family: 'Inter', sans-serif;
    color: var(--navy);
}

.block-container {
    max-width: 1900px;
    padding: 1.25rem 2rem 0.75rem 2rem;
}

header, footer {
    visibility: hidden;
}

/* Header */
.hero {
    text-align: center;
    margin: 0 auto 22px auto;
}

.hero-eyebrow {
    display: inline-block;
    color: #52739f;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(201, 221, 255, 0.95);
    border-radius: 999px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    margin: 0 0 10px 0;
    padding: 7px 14px;
}

.main-title {
    text-align: center;
    font-size: clamp(34px, 3.5vw, 52px);
    line-height: 1.05;
    font-weight: 900;
    letter-spacing: -1.8px;
    color: #123b78;
    margin: 0 0 8px 0;
}

.main-title span {
    color: var(--blue);
}

.subtitle {
    max-width: 720px;
    margin: 0 auto;
    text-align: center;
    color: #526d96;
    font-size: 15px;
    line-height: 1.55;
}

/* Section cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.84) !important;
    border: 1px solid rgba(187, 212, 248, 0.95) !important;
    border-radius: 18px !important;
    box-shadow:
        0 12px 30px rgba(53, 111, 190, 0.11),
        inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
    backdrop-filter: blur(14px);
    min-height: 430px;
    height: 100%;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 10px 12px 12px 12px;
}

.section-title {
    background: linear-gradient(110deg, #0754df, #38a5f8);
    color: #ffffff !important;
    padding: 12px 15px;
    border: 1px solid rgba(255, 255, 255, 0.32);
    border-radius: 12px;
    font-size: 17px;
    line-height: 1.2;
    font-weight: 800;
    margin: 2px 0 14px 0;
    box-shadow: 0 7px 18px rgba(30, 105, 230, 0.19);
}

.section-caption {
    color: #eaf4ff !important;
    font-size: 11px;
    line-height: 1.35;
    font-weight: 500;
    margin-top: 4px;
}

/* Inputs */
.stApp label,
.stApp [data-testid="stWidgetLabel"] p {
    color: var(--navy) !important;
    font-weight: 700 !important;
    font-size: 12.5px !important;
    margin-bottom: 4px;
}

.stApp [data-testid="stNumberInput"] input {
    background: #ffffff !important;
    color: var(--navy) !important;
    -webkit-text-fill-color: var(--navy) !important;
    border: 1px solid var(--line) !important;
    border-radius: 9px !important;
    min-height: 42px;
    box-shadow: 0 2px 7px rgba(40, 100, 180, 0.06);
}

.stApp [data-testid="stNumberInput"] button {
    background: #eff6ff !important;
    color: #1855a5 !important;
    border: 1px solid #d6e5fa !important;
}

.stApp [data-testid="stNumberInput"] button svg {
    fill: #1855a5 !important;
    color: #1855a5 !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] {
    background: #ffffff !important;
    border-radius: 9px !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid var(--line) !important;
    border-radius: 9px !important;
    min-height: 42px;
    color: var(--navy) !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] * {
    color: var(--navy) !important;
    -webkit-text-fill-color: var(--navy) !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div > div:last-child {
    background: var(--blue) !important;
    border-radius: 0 8px 8px 0 !important;
    min-width: 36px !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

/* Streamlit's current selectbox is React Aria: key class is on stElementContainer. */
div[data-testid="stElementContainer"].st-key-repayment_PAY_0 [data-testid="stSelectbox"] [role="group"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_2 [data-testid="stSelectbox"] [role="group"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_3 [data-testid="stSelectbox"] [role="group"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_4 [data-testid="stSelectbox"] [role="group"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_5 [data-testid="stSelectbox"] [role="group"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_6 [data-testid="stSelectbox"] [role="group"] {
    background: #ffffff !important;
    border: 1px solid #c9ddff !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 6px rgba(40, 100, 180, 0.06) !important;
}

div[data-testid="stElementContainer"].st-key-repayment_PAY_0 [role="combobox"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_2 [role="combobox"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_3 [role="combobox"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_4 [role="combobox"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_5 [role="combobox"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_6 [role="combobox"] {
    background: transparent !important;
    color: #18365f !important;
    -webkit-text-fill-color: #18365f !important;
    caret-color: #18365f !important;
    outline: none !important;
}

div[data-testid="stElementContainer"].st-key-repayment_PAY_0 [role="group"] > button[aria-label="Open"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_2 [role="group"] > button[aria-label="Open"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_3 [role="group"] > button[aria-label="Open"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_4 [role="group"] > button[aria-label="Open"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_5 [role="group"] > button[aria-label="Open"],
div[data-testid="stElementContainer"].st-key-repayment_PAY_6 [role="group"] > button[aria-label="Open"] {
    background: #1769e8 !important;
    border: 0 !important;
    border-radius: 0 8px 8px 0 !important;
    color: #ffffff !important;
}

div[data-testid="stElementContainer"].st-key-repayment_PAY_0 [role="group"] > button[aria-label="Open"]:hover,
div[data-testid="stElementContainer"].st-key-repayment_PAY_2 [role="group"] > button[aria-label="Open"]:hover,
div[data-testid="stElementContainer"].st-key-repayment_PAY_3 [role="group"] > button[aria-label="Open"]:hover,
div[data-testid="stElementContainer"].st-key-repayment_PAY_4 [role="group"] > button[aria-label="Open"]:hover,
div[data-testid="stElementContainer"].st-key-repayment_PAY_5 [role="group"] > button[aria-label="Open"]:hover,
div[data-testid="stElementContainer"].st-key-repayment_PAY_6 [role="group"] > button[aria-label="Open"]:hover {
    background: #0754df !important;
}

div[data-testid="stElementContainer"].st-key-repayment_PAY_0 [role="group"] > button[aria-label="Open"] svg,
div[data-testid="stElementContainer"].st-key-repayment_PAY_2 [role="group"] > button[aria-label="Open"] svg,
div[data-testid="stElementContainer"].st-key-repayment_PAY_3 [role="group"] > button[aria-label="Open"] svg,
div[data-testid="stElementContainer"].st-key-repayment_PAY_4 [role="group"] > button[aria-label="Open"] svg,
div[data-testid="stElementContainer"].st-key-repayment_PAY_5 [role="group"] > button[aria-label="Open"] svg,
div[data-testid="stElementContainer"].st-key-repayment_PAY_6 [role="group"] > button[aria-label="Open"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

div[data-testid="stElementContainer"].st-key-repayment_PAY_0 [role="group"]:focus-within,
div[data-testid="stElementContainer"].st-key-repayment_PAY_2 [role="group"]:focus-within,
div[data-testid="stElementContainer"].st-key-repayment_PAY_3 [role="group"]:focus-within,
div[data-testid="stElementContainer"].st-key-repayment_PAY_4 [role="group"]:focus-within,
div[data-testid="stElementContainer"].st-key-repayment_PAY_5 [role="group"]:focus-within,
div[data-testid="stElementContainer"].st-key-repayment_PAY_6 [role="group"]:focus-within {
    border-color: #398df5 !important;
    box-shadow: 0 0 0 2px rgba(57, 141, 245, 0.16) !important;
}

/* The menu is portaled outside the widget, so scope it by its stable listbox label. */
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Latest Month"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="1 Month Ago"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="2 Months Ago"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="3 Months Ago"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="4 Months Ago"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="5 Months Ago"]),
[role="listbox"][aria-label="Latest Month"],
[role="listbox"][aria-label="1 Month Ago"],
[role="listbox"][aria-label="2 Months Ago"],
[role="listbox"][aria-label="3 Months Ago"],
[role="listbox"][aria-label="4 Months Ago"],
[role="listbox"][aria-label="5 Months Ago"] {
    background: #ffffff !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Latest Month"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="1 Month Ago"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="2 Months Ago"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="3 Months Ago"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="4 Months Ago"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="5 Months Ago"]) [role="option"] {
    background: #ffffff !important;
    color: #18365f !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Latest Month"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="1 Month Ago"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="2 Months Ago"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="3 Months Ago"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="4 Months Ago"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="5 Months Ago"]) [role="option"]:hover {
    background: #eaf3ff !important;
    color: #18365f !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Latest Month"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="1 Month Ago"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="2 Months Ago"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="3 Months Ago"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="4 Months Ago"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="5 Months Ago"]) [role="option"][aria-selected="true"] {
    background: #e4efff !important;
    color: #18365f !important;
}

[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
    background: #ffffff !important;
}

[data-baseweb="menu"] li, [role="option"] {
    background: #ffffff !important;
    color: var(--navy) !important;
}

[data-baseweb="menu"] li:hover, [role="option"]:hover {
    background: #eaf3ff !important;
    color: var(--blue-dark) !important;
}

[role="option"][aria-selected="true"] {
    background: #e4efff !important;
    color: var(--blue-dark) !important;
}

/* Customer Information React Aria selectboxes; keys scope styles to these widgets only. */
div[data-testid="stElementContainer"]:is(
    .st-key-customer_gender,
    .st-key-customer_education,
    .st-key-customer_marital_status
) [data-testid="stSelectbox"] [role="group"] {
    background: #ffffff !important;
    border: 1px solid #c9ddff !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 6px rgba(40, 100, 180, 0.06) !important;
}

div[data-testid="stElementContainer"]:is(
    .st-key-customer_gender,
    .st-key-customer_education,
    .st-key-customer_marital_status
) [role="combobox"] {
    background: transparent !important;
    color: #18365f !important;
    -webkit-text-fill-color: #18365f !important;
    caret-color: #18365f !important;
    outline: none !important;
}

div[data-testid="stElementContainer"]:is(
    .st-key-customer_gender,
    .st-key-customer_education,
    .st-key-customer_marital_status
) [role="group"] > button[aria-label="Open"] {
    background: #1769e8 !important;
    border: 0 !important;
    border-radius: 0 8px 8px 0 !important;
    color: #ffffff !important;
}

div[data-testid="stElementContainer"]:is(
    .st-key-customer_gender,
    .st-key-customer_education,
    .st-key-customer_marital_status
) [role="group"] > button[aria-label="Open"]:hover {
    background: #0754df !important;
}

div[data-testid="stElementContainer"]:is(
    .st-key-customer_gender,
    .st-key-customer_education,
    .st-key-customer_marital_status
) [role="group"] > button[aria-label="Open"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

div[data-testid="stElementContainer"]:is(
    .st-key-customer_gender,
    .st-key-customer_education,
    .st-key-customer_marital_status
) [role="group"]:focus-within {
    border-color: #398df5 !important;
    box-shadow: 0 0 0 2px rgba(57, 141, 245, 0.16) !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Gender"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Education"]),
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Marital Status"]),
[role="listbox"][aria-label="Gender"],
[role="listbox"][aria-label="Education"],
[role="listbox"][aria-label="Marital Status"] {
    background: #ffffff !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Gender"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Education"]) [role="option"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Marital Status"]) [role="option"] {
    background: #ffffff !important;
    color: #18365f !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Gender"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Education"]) [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Marital Status"]) [role="option"]:hover {
    background: #eaf3ff !important;
    color: #18365f !important;
}

[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Gender"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Education"]) [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Marital Status"]) [role="option"][aria-selected="true"] {
    background: #e4efff !important;
    color: #18365f !important;
}

.stApp input:focus {
    border: 1px solid #398df5 !important;
    box-shadow: 0 0 0 2px rgba(57, 141, 245, 0.12) !important;
}

/* Analyze button */
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #0754df, #1597f5) !important;
    color: #ffffff !important;
    border: 1px solid #72bdff !important;
    border-radius: 35px !important;
    font-size: 17px !important;
    font-weight: 800 !important;
    min-height: 52px;
    margin-top: 4px;
    padding: 11px 28px !important;
    box-shadow: 0 8px 22px rgba(43, 130, 239, 0.28) !important;
    transition: all 0.22s ease;
}

.stFormSubmitButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 11px 26px rgba(43, 130, 239, 0.38) !important;
    color: #ffffff !important;
}

/* Prediction output */
.result-heading {
    color: var(--blue-dark);
    font-size: 23px;
    line-height: 1.2;
    font-weight: 900;
    margin-bottom: 6px;
}

.result-label {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.3;
    font-weight: 800;
    letter-spacing: 0.45px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.result-number {
    color: #0862df;
    font-size: clamp(34px, 3vw, 44px);
    line-height: 1;
    font-weight: 900;
}

.risk-low, .risk-high {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 999px;
    min-height: 43px;
    padding: 8px 16px;
    font-size: 20px;
    font-weight: 900;
}

.risk-low {
    color: #087b60;
    background: #e4f7f1;
    border: 1px solid #addfd1;
}

.risk-high {
    color: #b43a3a;
    background: #fff0ef;
    border: 1px solid #efc2be;
}

.result-kicker {
    color: var(--muted);
    font-size: 12px;
    margin-top: 8px;
}

.output-card {
    background: rgba(248, 251, 255, 0.86);
    border: 1px solid #d7e6fa;
    border-radius: 14px;
    min-height: 118px;
    padding: 18px 12px 14px 12px;
    text-align: center;
}

.footer-text {
    text-align: center;
    color: #6480a7;
    font-size: 10.5px;
    letter-spacing: 0.35px;
    padding: 14px 8px 8px 8px;
}

@media (max-width: 900px) {
    .block-container {
        padding: 1rem;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        min-height: auto;
    }

    .main-title {
        font-size: 34px;
    }

    .subtitle {
        font-size: 14px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():
    """Load the trained XGBoost model and feature names."""
    app_directory = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(app_directory, "credit_default_model.json")
    feature_path = os.path.join(app_directory, "feature_names.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Please ensure credit_default_model.json is in the application directory."
        )

    if not os.path.exists(feature_path):
        raise FileNotFoundError(
            f"Feature names file not found: {feature_path}. "
            "Please ensure feature_names.json is in the application directory."
        )

    model = XGBClassifier()
    model.load_model(model_path)

    with open(feature_path, "r", encoding="utf-8") as file:
        feature_names = json.load(file)

    if not isinstance(feature_names, list):
        raise ValueError(
            "feature_names.json must contain a JSON array of feature names"
        )

    return model, feature_names


try:
    model, feature_names = load_model()
except FileNotFoundError as e:
    st.error(f"""
    Model files are missing. Please ensure the following files are in your project directory:

    - credit_default_model.json
    - feature_names.json
    """)
    st.caption(str(e))
    st.stop()
except Exception as e:
    st.error(f"Failed to load model: {type(e).__name__}: {e}")
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
<div class="hero">
    <p class="hero-eyebrow">Credit Risk Analytics</p>
    <h1 class="main-title">CREDIT DEFAULT <span>PREDICTION</span></h1>
    <p class="subtitle">
        Analyze customer risk and predict credit card default using Machine Learning.
    </p>
</div>
""",
    unsafe_allow_html=True,
)


# ==================================================
# MAIN INPUT FORM
# ==================================================

with st.form("credit_prediction_form"):
    customer_col, repayment_col, financial_col = st.columns(
        [1.05, 1.05, 1.15],
        gap="medium",
    )

    # 01. CUSTOMER INFORMATION
    with customer_col:
        with st.container(border=True):
            st.markdown(
                """
<div class="section-title">
    01. Customer Information
    <div class="section-caption">Basic profile and credit line details</div>
</div>
""",
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2)

            with c1:
                credit_limit = st.number_input(
                    "Credit Limit ($)",
                    min_value=1000,
                    max_value=1000000,
                    value=500000,
                    step=10000,
                    help="Total credit line available for the customer",
                )

                sex_label = st.selectbox(
                    "Gender",
                    ["Male", "Female"],
                    help="Customer gender",
                    key="customer_gender",
                )

                education_label = st.selectbox(
                    "Education",
                    [
                        "Graduate School",
                        "University",
                        "High School",
                        "Others",
                        "Unknown",
                    ],
                    key="customer_education",
                )

            with c2:
                st.number_input(
                    "Annual Income ($)",
                    min_value=0,
                    max_value=10000000,
                    value=75000,
                    step=1000,
                    help="Customer's annual income in dollars",
                    key="annual_income",
                )

                age = st.number_input(
                    "Age (Years)",
                    min_value=21,
                    max_value=100,
                    value=35,
                    step=1,
                    help="Customer's age in years",
                )

                marriage_label = st.selectbox(
                    "Marital Status",
                    ["Married", "Single", "Others", "Unknown"],
                    key="customer_marital_status",
                )

            sex = 1 if sex_label == "Male" else 2

            education_map = {
                "Graduate School": 1,
                "University": 2,
                "High School": 3,
                "Others": 4,
                "Unknown": 0,
            }

            marriage_map = {
                "Married": 1,
                "Single": 2,
                "Others": 3,
                "Unknown": 0,
            }

            education = education_map[education_label]
            marriage = marriage_map[marriage_label]

    # 02. REPAYMENT HISTORY
    with repayment_col:
        with st.container(border=True):
            st.markdown(
                """
<div class="section-title">
    02. Repayment History
    <div class="section-caption">Most recent to oldest monthly status</div>
</div>
""",
                unsafe_allow_html=True,
            )

            repayment_labels = {
                -2: "No Consumption",
                -1: "Paid Duly",
                0: "No Delay",
                1: "One Month Delay",
                2: "Two Months Delay",
                3: "Three Months Delay",
                4: "Four Months Delay",
                5: "Five Months Delay",
                6: "Six Months Delay",
                7: "Seven Months Delay",
                8: "Eight or More Months Delay",
            }

            repayment_data = {}
            repayment_fields = {
                "PAY_0": "Latest Month",
                "PAY_2": "1 Month Ago",
                "PAY_3": "2 Months Ago",
                "PAY_4": "3 Months Ago",
                "PAY_5": "4 Months Ago",
                "PAY_6": "5 Months Ago",
            }

            repayment_cols = st.columns(2, gap="medium")

            for i, (field, label) in enumerate(repayment_fields.items()):
                with repayment_cols[i % 2]:
                    repayment_data[field] = st.selectbox(
                        label,
                        list(repayment_labels.keys()),
                        index=2,
                        format_func=lambda x, r=repayment_labels: r[x],
                        key=f"repayment_{field}",
                    )

    # 03. FINANCIAL DETAILS
    with financial_col:
        with st.container(border=True):
            st.markdown(
                """
<div class="section-title">
    03. Financial Details
    <div class="section-caption">Previous billing amounts from latest to oldest</div>
</div>
""",
                unsafe_allow_html=True,
            )

            st.markdown(
                "<div style='color:#526d96;font-size:12px;font-weight:700;margin-bottom:6px;'>"
                "Previous Billing Amounts"
                "</div>",
                unsafe_allow_html=True,
            )

            billing_labels = {
                "BILL_AMT1": "Latest Bill",
                "BILL_AMT2": "Previous Bill",
                "BILL_AMT3": "Third Previous Bill",
                "BILL_AMT4": "Fourth Previous Bill",
                "BILL_AMT5": "Fifth Previous Bill",
                "BILL_AMT6": "Oldest Bill",
            }

            billing_data = {}
            billing_cols = st.columns(2, gap="medium")

            for i, (field, label) in enumerate(billing_labels.items()):
                with billing_cols[i % 2]:
                    billing_data[field] = st.number_input(
                        label,
                        min_value=-1000000,
                        max_value=10000000,
                        value=0,
                        step=1000,
                        key=f"billing_{field}",
                        help=f"Amount billed for {label.lower()}",
                    )

    # Hidden payment features required by the trained model
    payment_data = {
        f"PAY_AMT{i}": 0
        for i in range(1, 7)
    }

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container():
        submitted = st.form_submit_button(
            "Analyze Customer Risk  →",
            use_container_width=True,
        )


# ==================================================
# PREDICTION
# ==================================================

if submitted:
    input_data = {
        "LIMIT_BAL": credit_limit,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        **repayment_data,
        **billing_data,
        **payment_data,
    }

    missing_features = set(feature_names) - set(input_data.keys())

    if missing_features:
        st.error(f"Missing model features: {sorted(missing_features)}")
        st.stop()

    ordered_features = feature_names
    input_df = pd.DataFrame([input_data], columns=ordered_features)

    try:
        probability = float(model.predict_proba(input_df)[0][1])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    threshold = 0.30
    prediction = int(probability >= threshold)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            """
<div class="result-heading">04. Prediction Output</div>
<p style="color:#526d96;margin:0 0 14px 0;font-size:13px;">
    Model prediction result
</p>
""",
            unsafe_allow_html=True,
        )

        result_col, probability_col, risk_col = st.columns(
            [1.05, 1, 1],
            gap="medium",
        )

        with result_col:
            st.markdown(
                """
<div class="output-card">
    <div class="result-label">Decision Summary</div>
    <div style="color:#18365f;font-size:18px;font-weight:800;">Credit default</div>
    <div class="result-kicker">At the 30% classification threshold</div>
</div>
""",
                unsafe_allow_html=True,
            )

        with probability_col:
            st.markdown(
                f"""
<div class="output-card">
    <div class="result-label">Default Probability</div>
    <div class="result-number">{probability * 100:.2f}%</div>
</div>
""",
                unsafe_allow_html=True,
            )
            st.progress(min(max(probability, 0.0), 1.0))

        with risk_col:
            if prediction == 1:
                st.markdown(
                    """
<div class="output-card">
    <div class="result-label">Risk Assessment</div>
    <div class="risk-high">▲ &nbsp;Higher Risk</div>
    <div class="result-kicker">Higher predicted default risk</div>
</div>
""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
<div class="output-card">
    <div class="result-label">Risk Assessment</div>
    <div class="risk-low">● &nbsp;Lower Risk</div>
    <div class="result-kicker">Lower predicted default risk</div>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.caption(
            "Classification threshold: 30%. "
            "Educational demonstration only, not a real lending decision."
        )


# ==================================================
# FOOTER
# ==================================================

st.markdown(
    """
<div class="footer-text">
    CREDIT DEFAULT PREDICTION
    &nbsp; • &nbsp;
    MACHINE LEARNING PROJECT
    &nbsp; • &nbsp;
    EDUCATIONAL USE ONLY
</div>
""",
    unsafe_allow_html=True,
)
