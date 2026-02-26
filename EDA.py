import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

dataset = pd.read_csv('data/raw/credit_risk.csv')

# Remove unrealistic age and employment length
dataset = dataset[dataset['person_age'] <= 100]
dataset = dataset[dataset['person_emp_length'] <= 60]

X = dataset.drop("loan_status", axis=1)
Y = dataset["loan_status"]

from sklearn.impute import SimpleImputer
# Numeric
num_cols = X.select_dtypes(include=['int64','float64']).columns
X[num_cols] = SimpleImputer(strategy='mean').fit_transform(X[num_cols])
# Categorical
cat_cols = X.select_dtypes(include=['object']).columns
X[cat_cols] = SimpleImputer(strategy='most_frequent').fit_transform(X[cat_cols])

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer

# Define which columns get which treatment
one_hot_cols = ['person_home_ownership', 'loan_intent', 'cb_person_default_on_file']
ordinal_cols = ['loan_grade']

# Update your transformer
ct = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(drop='first'), one_hot_cols),
        ('ordinal', OrdinalEncoder(categories=[['A', 'B', 'C', 'D', 'E', 'F', 'G']]), ordinal_cols)
    ], 
    remainder='passthrough'
)

X = ct.fit_transform(X)

#Splitting of Dataset into training and testing
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 0)

from sklearn.preprocessing import StandardScaler

# 1. Initialize the StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Optional: Check the first row to see the result
print(X_train[0])

from sklearn.ensemble import RandomForestClassifier
# 1. Initialize the Random Forest
# We use 100 trees and a max_depth to ensure it generalizes well (Andrew Ng style)
classifier = RandomForestClassifier(n_estimators=100, 
                                    criterion='entropy', 
                                    max_depth=15, # Allow full growth
                                    class_weight={0: 1, 1: 4}, 
                                    random_state=0)

# 2. Train the model
classifier.fit(X_train, Y_train)

# 3. Predict the Test set result
y_pred = classifier.predict(X_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(Y_test, y_pred)
# USED  for summarizing the performance of classification models
#Performance metrics
# Accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(Y_test, y_pred)
print('Accuracy is ', accuracy)

#Precision
from sklearn.metrics import precision_score
precision = precision_score(Y_test, y_pred)
print('Precision is ', precision)
 
# Recall
from sklearn.metrics import recall_score
recall = recall_score(Y_test, y_pred)
print('Recall is ', recall)
# TEST OVERFITIING
print(f"Training Accuracy: {classifier.score(X_train, Y_train):.4f}")
print(f"Test Accuracy: {classifier.score(X_test, Y_test):.4f}")

# 9. Visualize Feature Importance (The "Why")
feature_names = ct.get_feature_names_out()
importances = classifier.feature_importances_
features_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=features_df.head(10))
plt.title('Top 10 Drivers of Credit Risk')
plt.show()

import joblib

# This saves your trained forest and your preprocessing (ct)
joblib.dump(classifier, 'final_credit_model.pkl')
joblib.dump(ct, 'preprocessor.pkl')
joblib.dump(sc, 'scaler.pkl')

print("Model and Preprocessor and scaler saved successfully!")

import pandas as pd
import numpy as np

# 1. Define the scenarios
# Note: Ensure these column names match your original 'dataset' exactly!
scenarios = pd.DataFrame([
    {
        # Test A: The "Safe" Borrower
        'person_age': 35,
        'person_income': 100000,
        'person_home_ownership': 'MORTGAGE',
        'person_emp_length': 10.0,
        'loan_intent': 'PERSONAL',
        'loan_grade': 'A',
        'loan_amnt': 5000,
        'loan_int_rate': 7.5,
        'loan_percent_income': 0.05,
        'cb_person_default_on_file': 'N',
        'cb_person_cred_hist_length': 12
    },
    {
        # Test B: The "Risky" Borrower (with huge income jump test)
        'person_age': 21,
        'person_income': 500, # Testing if $500k changes the outcome
        'person_home_ownership': 'RENT',
        'person_emp_length': 0.5,
        'loan_intent': 'DEBTCONSOLIDATION',
        'loan_grade': 'D',
        'loan_amnt': 120000,
        'loan_int_rate': 16.0,
        'loan_percent_income': 0.02, # Updated because income is now huge
        'cb_person_default_on_file': 'Y',
        'cb_person_cred_hist_length': 2
    }
])

# STEP 1: Transform categories (OneHot and Ordinal)
# This uses the 'ct' object from your training code
test_ct = ct.transform(scenarios)

# STEP 2: Scale the numbers (THE MISSING LINK)
# This uses the 'sc' (StandardScaler) object from your training code
test_final = sc.transform(test_ct)

# STEP 3: Predict using your trained Random Forest
predictions = classifier.predict(test_final)
probabilities = classifier.predict_proba(test_final)

# 4. Display Results
print("--- Final Validation ---")
for i, label in enumerate(['Test A (Safe)', 'Test B (Rich Defaulter)']):
    verdict = "REJECTED" if predictions[i] == 1 else "APPROVED"
    risk_score = probabilities[i][1] * 100
    
    print(f"{label}:")
    print(f"   Verdict: {verdict}")
    print(f"   Risk Probability: {risk_score:.2f}%")
    print("-" * 25)
    
import matplotlib.pyplot as plt
import seaborn as sns

# Get the feature names after they were transformed (One-Hot, etc.)
# This ensures we see "RENT" or "EDUCATION" instead of just "Column 1"
feature_names = ct.get_feature_names_out()

# Get the importance scores from the Random Forest
importances = classifier.feature_importances_

#Create a DataFrame for easy sorting and plotting
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, palette='viridis')
plt.title('Random Forest Feature Importance: Credit Risk Drivers', fontsize=15)
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.show()

feature_importance_df.to_csv('feature_importances.csv', index=False)
print("Feature importance exported to 'feature_importances.csv'")