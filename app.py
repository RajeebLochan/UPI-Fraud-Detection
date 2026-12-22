import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import datetime
from datetime import datetime as dt
import time
import base64
import pickle 
# import subprocess
# subprocess.check_call(["pip", "install", "xgboost"])
from xgboost import XGBClassifier

"""
# Welcome to your own UPI Transaction Fraud Detector!

You have the option of inspecting a single transaction by adjusting the parameters below OR you can even check 
multiple transactions at once by uploading a .csv file in the specified format
"""

pickle_file_path = "UPI Fraud Detection updated.pkl"
# Load the saved XGBoost model from the pickle file
loaded_model = pickle.load(open(pickle_file_path, 'rb'))

# Category values as they appear in the training data (main.ipynb, Sample_DATA.csv).
# The notebook one-hot encodes them with pd.get_dummies(drop_first=True), so the
# first (alphabetical) value of each list has no column of its own: it is the
# case where every dummy column of that group is 0.
tt = ["Bank Transfer", "Bill Payment", "Investment", "Other", "Purchase", "Refund", "Subscription"]
pg = ["Alpha Bank", "Bank of Data", "CReditPAY", "Dummy Bank", "Gamma Bank", "Other", "SamplePay", "Sigma Bank", "UPI Pay"]
ts = ['Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland', 'Odisha', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu', 'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal']
mc = ['Brand Vouchers and OTT', 'Donations and Devotion', 'Financial services and Taxes', 'Home delivery', 'Investment', 'More Services', 'Other', 'Purchases', 'Travel bookings', 'Utilities']

# The notebook turns Year and Month into numbers with LabelEncoder: years are
# numbered in sorted order and months are encoded from their 3-letter names in
# alphabetical order (Apr=0, Aug=1, ..., Sep=11), not as 1-12.
TRAINED_YEARS = [2023, 2024]
MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
MONTH_CODES = {i + 1: sorted(MONTH_NAMES).index(name) for i, name in enumerate(MONTH_NAMES)}

# Column names, in the order the model was trained on (read from the model itself).
FEATURE_NAMES = loaded_model.get_booster().feature_names


def encode_year(year):
    """LabelEncoder code of the year; years outside the training data use the nearest one."""
    nearest = min(max(year, TRAINED_YEARS[0]), TRAINED_YEARS[-1])
    return TRAINED_YEARS.index(nearest)


def build_features(amount, year, month, tran_type, gateway, state, category):
    """One model input row, with every column named and placed as in training."""
    row = dict.fromkeys(FEATURE_NAMES, 0)
    row['amount'] = amount
    row['Year'] = encode_year(year)
    row['Month'] = MONTH_CODES[month]
    for prefix, value in (('Transaction_Type', tran_type), ('Payment_Gateway', gateway),
                          ('Transaction_State', state), ('Merchant_Category', category)):
        column = f"{prefix}_{value}"
        if column in row:  # the first value of each group has no column (all zeros)
            row[column] = 1
    return row


tran_date = st.date_input("Select the date of your transaction", datetime.date.today())
if tran_date:
    selected_date = dt.combine(tran_date, dt.min.time())
    month = selected_date.month
    year = selected_date.year
    if year not in TRAINED_YEARS:
        st.warning(f"The model was trained on transactions from {TRAINED_YEARS[0]}-{TRAINED_YEARS[-1]} only; "
                   f"{year} is treated as {min(max(year, TRAINED_YEARS[0]), TRAINED_YEARS[-1])}.")

tran_type = st.selectbox("Select transaction type", tt)
pmt_gateway = st.selectbox("Select payment gateway", pg)
tran_state=st.selectbox("Select transaction state",ts)
merch_cat = st.selectbox("Select merchant category", mc)

amt = st.number_input("Enter transaction amount", min_value=0.0, step=0.1)

st.write("OR")

df = pd.read_csv("Sample_DATA.csv")
st.write("CSV Format:", df)

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Uploaded CSV:", df)

button_clicked = st.button("Check transaction(s)")
st.markdown(
    """
    <style>
    .stButton>button {
        display: block;
        margin: 0 auto;
        padding: 5px 10px;
        font-size: 12px;
        height: auto;
        width: auto;
        min-width: 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)
if button_clicked:
    if uploaded_file is not None:
        with st.spinner("Checking transactions..."):
            def download_csv(out):
                csv = out.to_csv(index=False,header=True)
                b64 = base64.b64encode(csv.encode()).decode()
                href = f'<a href="data:file/csv;base64,{b64}" download="output.csv">Download Output CSV</a>'
                return href
            data = df.rename(columns={'Amount': 'amount'})
            required = ['Date', 'amount', 'Transaction_Type', 'Payment_Gateway', 'Transaction_State', 'Merchant_Category']
            missing = [c for c in required if c not in data.columns]
            if missing:
                st.error("The CSV is missing these columns: " + ", ".join(missing))
                st.stop()
            # Dates are DD/MM/YY as in Sample_DATA.csv; other day-first formats are accepted too.
            dates = pd.to_datetime(data['Date'], format='%d/%m/%y', errors='coerce')
            retry = dates.isna()
            if retry.any():
                dates[retry] = pd.to_datetime(data.loc[retry, 'Date'], dayfirst=True, errors='coerce')
            amounts = pd.to_numeric(data['amount'], errors='coerce')
            problems = []
            if dates.isna().any():
                problems.append(f"{int(dates.isna().sum())} row(s) have a date that could not be read")
            if amounts.isna().any():
                problems.append(f"{int(amounts.isna().sum())} row(s) have an amount that is not a number")
            for col, allowed in (('Transaction_Type', tt), ('Payment_Gateway', pg),
                                 ('Transaction_State', ts), ('Merchant_Category', mc)):
                unknown = sorted(set(data[col].astype(str)) - set(allowed))
                if unknown:
                    problems.append(f"unknown {col} value(s): " + ", ".join(unknown))
            if problems:
                st.error("Could not check the CSV: " + "; ".join(problems) + ".")
                st.stop()
            rows = [
                build_features(amounts[i], dates[i].year, dates[i].month, data.at[i, 'Transaction_Type'],
                               data.at[i, 'Payment_Gateway'], data.at[i, 'Transaction_State'],
                               data.at[i, 'Merchant_Category'])
                for i in data.index
            ]
            features = pd.DataFrame(rows, columns=FEATURE_NAMES)
            out = df.copy()
            out['predicted_fraud'] = loaded_model.predict(features)
            st.success("Checked transactions!")
            st.markdown(download_csv(out), unsafe_allow_html=True)

    else:
        with st.spinner("Checking transaction(s)..."):
            features = pd.DataFrame([build_features(amt, year, month, tran_type, pmt_gateway, tran_state, merch_cat)],
                                    columns=FEATURE_NAMES)
            result = loaded_model.predict(features)[0]
            st.success("Checked transaction!")
            if(result==0):
                st.write("Congratulations! Not a fraudulent transaction.")
            else:
                st.write("Oh no! This transaction is fraudulent.")
