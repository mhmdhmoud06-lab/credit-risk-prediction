import streamlit as st
import pandas as pd
import joblib

# Load files
model = joblib.load('final_credit_model.pkl')
ct = joblib.load('preprocessor.pkl')
sc = joblib.load('scaler.pkl')

st.title("🏦 AI Credit Risk Assessor")
st.write("Enter applicant details to calculate default probability.")

# Create the inputs in a sidebar or main page
age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Annual Income ($)", min_value=0, value=50000)
home = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN"])
emp_length = st.slider("Years of Employment", 0, 40, 5)
intent = st.selectbox("Loan Purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE"])
grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E"])
amount = st.number_input("Loan Amount Requested", min_value=0, value=10000)
rate = st.number_input("Interest Rate (%)", value=10.0)
default = st.selectbox("Has Prior Default?", ["N", "Y"])
cred_hist = st.number_input("Credit History Length (Years)", value=5)

# Calculate the ratio automatically so the user doesn't have to
loan_inc_ratio = amount / income if income > 0 else 0

if st.button("Calculate Risk Score"):
    # Arrange data exactly like training
    input_df = pd.DataFrame([[age, income, home, emp_length, intent, grade, 
                              amount, rate, loan_inc_ratio, default, cred_hist]], 
                            columns=['person_age', 'person_income', 'person_home_ownership', 
                                     'person_emp_length', 'loan_intent', 'loan_grade', 
                                     'loan_amnt', 'loan_int_rate', 'loan_percent_income', 
                                     'cb_person_default_on_file', 'cb_person_cred_hist_length'])
    
    # Process
    processed = sc.transform(ct.transform(input_df))
    prob = model.predict_proba(processed)[0][1]
    
    # Show results
    st.subheader(f"Risk Probability: {prob*100:.2f}%")
    if prob > 0.5:
        st.error("Decision: REJECTED")
    else:
        st.success("Decision: APPROVED")