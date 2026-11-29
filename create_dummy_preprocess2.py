import joblib
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

os.makedirs("preprocessing", exist_ok=True)

# Dummy label encoders
for name in ["encoder_Credit_Mix", "encoder_Payment_Behaviour", "encoder_Payment_of_Min_Amount", "encoder_target"]:
    encoder = LabelEncoder()
    encoder.fit(["Good", "Standard", "Poor"])  # contoh label
    joblib.dump(encoder, f"preprocessing/{name}.joblib")

# Dummy scalers
scaler_names = [
    "scaler_Age", "scaler_Amount_invested_monthly", "scaler_Changed_Credit_Limit",
    "scaler_Credit_History_Age", "scaler_Delay_from_due_date", "scaler_Interest_Rate",
    "scaler_Monthly_Balance", "scaler_Monthly_Inhand_Salary", "scaler_Num_Bank_Accounts",
    "scaler_Num_Credit_Card", "scaler_Num_Credit_Inquiries", "scaler_Num_of_Delayed_Payment",
    "scaler_Num_of_Loan", "scaler_Outstanding_Debt", "scaler_Total_EMI_per_month"
]
for name in scaler_names:
    scaler = StandardScaler()
    scaler.fit([[0], [1], [2]])
    joblib.dump(scaler, f"preprocessing/{name}.joblib")

# Dummy PCA
pca_1 = PCA(n_components=5)
pca_1.fit([[1,2,3,4,5,6,7,8,9,10],[2,3,4,5,6,7,8,9,10,11]])
joblib.dump(pca_1, "preprocessing/pca_1.joblib")

pca_2 = PCA(n_components=2)
pca_2.fit([[1,2,3,4],[2,3,4,5]])
joblib.dump(pca_2, "preprocessing/pca_2.joblib")

print("✅ Dummy preprocessing files created successfully in 'preprocessing/' folder!")
