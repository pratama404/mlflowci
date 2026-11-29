import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

# ============== LABEL ENCODERS ==============
# Buat label encoder untuk kategori yang diketahui
label_encoders = {
    "encoder_Credit_Mix": ["Good", "Standard", "Bad"],
    "encoder_Payment_of_Min_Amount": ["Yes", "No", "NM"],
    "encoder_Payment_Behaviour": [
        "High_spent_Small_value_payments",
        "Low_spent_Large_value_payments",
        "High_spent_Large_value_payments",
        "Low_spent_Small_value_payments",
        "High_spent_Medium_value_payments",
        "Low_spent_Medium_value_payments"
    ],
    "encoder_target": ["Good", "Standard", "Poor"]
}

# Simpan semua encoder
for name, categories in label_encoders.items():
    le = LabelEncoder()
    le.fit(categories)
    joblib.dump(le, f"./preprocessing/{name}.joblib")

print("✅ Semua LabelEncoder berhasil dibuat dan disimpan di folder preprocessing/")


# ============== SCALERS ==============
scaler_names = [
    "Age",
    "Amount_invested_monthly",
    "Changed_Credit_Limit",
    "Credit_History_Age",
    "Delay_from_due_date",
    "Interest_Rate",
    "Monthly_Balance",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Num_Credit_Inquiries",
    "Num_of_Delayed_Payment",
    "Num_of_Loan",
    "Outstanding_Debt",
    "Total_EMI_per_month"
]

for name in scaler_names:
    scaler = StandardScaler()
    # Fit scaler pakai dummy data supaya bisa langsung dipakai
    scaler.fit([[0], [1], [2]])
    joblib.dump(scaler, f"./preprocessing/scaler_{name}.joblib")

print("✅ Semua StandardScaler berhasil dibuat dan disimpan di folder preprocessing/")


# ============== PCA MODELS ==============
# PCA 1 untuk 10 fitur numerik
pca_1 = PCA(n_components=5)
# dummy data 10 fitur × 10 sampel
import numpy as np
dummy_data_1 = np.random.rand(10, 10)
pca_1.fit(dummy_data_1)
joblib.dump(pca_1, "./preprocessing/pca_1.joblib")

# PCA 2 untuk 4 fitur numerik
pca_2 = PCA(n_components=2)
dummy_data_2 = np.random.rand(10, 4)
pca_2.fit(dummy_data_2)
joblib.dump(pca_2, "./preprocessing/pca_2.joblib")

print("✅ Semua PCA model berhasil dibuat dan disimpan di folder preprocessing/")
print("🎉 Selesai! Semua file preprocessing siap digunakan.")
