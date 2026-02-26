import pandas as pd
import joblib
import os
import sys

# 1. Setup paths and load the "Brain"
base_path = os.path.dirname(os.path.abspath(__file__))

def load_resources():
    try:
        model = joblib.load(os.path.join(base_path, 'final_credit_model.pkl'))
        ct = joblib.load(os.path.join(base_path, 'preprocessor.pkl'))
        sc = joblib.load(os.path.join(base_path, 'scaler.pkl'))
        return model, ct, sc
    except FileNotFoundError as e:
        print(f"❌ Error: Missing file {e.filename}. Run training first!")
        sys.exit()

model, ct, sc = load_resources()

def run_predictor():
    print("\n" + "="*40)
    print("   WELCOME TO THE CREDIT RISK ASSESSOR")
    print("="*40)
    print("Please enter the applicant's details below:\n")

    try:
        # We add .strip() to remove accidental spaces/tabs
        age = int(input("1. Age: ").strip())
        income = float(input("2. Annual Income ($): ").strip())
        home = input("3. Home Ownership (RENT, MORTGAGE, OWN): ").strip().upper()
        emp_length = float(input("4. Years of Employment: ").strip())
        intent = input("5. Loan Intent: ").strip().upper()
        grade = input("6. Loan Grade (A, B, C, D, E): ").strip().upper()
        amount = float(input("7. Loan Amount Requested ($): ").strip())
        rate = float(input("8. Interest Rate (%): ").strip())
        default = input("9. Prior Default on File? (Y/N): ").strip().upper()
        cred_hist = int(input("10. Credit History Length (Years): ").strip())

        loan_inc_ratio = amount / income if income > 0 else 0

        user_data = pd.DataFrame([[
            age, income, home, emp_length, intent, grade, 
            amount, rate, loan_inc_ratio, default, cred_hist
        ]], columns=[
            'person_age', 'person_income', 'person_home_ownership', 
            'person_emp_length', 'loan_intent', 'loan_grade', 
            'loan_amnt', 'loan_int_rate', 'loan_percent_income', 
            'cb_person_default_on_file', 'cb_person_cred_hist_length'
        ])

        processed = ct.transform(user_data)
        final_input = sc.transform(processed)
        probability = model.predict_proba(final_input)[0][1]
        
        print("\n" + "-"*30)
        print(f"RESULT FOR APPLICANT:")
        print(f"Probability of Default: {probability * 100:.2f}%")
        print(f"DECISION: {'❌ REJECTED' if probability > 0.5 else '✅ APPROVED'}")
        print("-"*30)

    except ValueError as e:
        print(f"\n❌ Input Error: One of your numbers was typed incorrectly. Details: {e}")

# This triggers the code to start asking questions immediately
if __name__ == "__main__":
    while True:
        run_predictor()
        choice = input("\nAssess another applicant? (y/n): ").lower()
        if choice != 'y':
            print("Goodbye!")
            break