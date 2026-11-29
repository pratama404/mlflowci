# Credit Scoring MLOps — MLflow, CI & Streamlit

Proyek **Credit Scoring** berbasis Machine Learning (`RandomForestClassifier`) yang mencakup eksperimen & hyperparameter tuning menggunakan **MLflow**, eksekusi reproducible melalui **MLflow Project** (siap untuk CI), pipeline preprocessing berbasis **StandardScaler + LabelEncoder + PCA**, serta antarmuka prediksi interaktif menggunakan **Streamlit**.

---

## Daftar Isi

- [Ringkasan Proyek](#ringkasan-proyek)
- [Arsitektur & Flowchart Alur Proses](#arsitektur--flowchart-alur-proses)
  - [1. Alur End-to-End MLOps (Training hingga Serving)](#1-alur-end-to-end-mlops-training-hingga-serving)
  - [2. Alur Pipeline Preprocessing & Reduksi Dimensi (PCA)](#2-alur-pipeline-preprocessing--reduksi-dimensi-pca)
  - [3. Sequence Diagram Inferensi Aplikasi Streamlit](#3-sequence-diagram-inferensi-aplikasi-streamlit)
- [Struktur Repositori](#struktur-repositori)
- [Spesifikasi Fitur & Dataset](#spesifikasi-fitur--dataset)
- [Panduan Instalasi & Menjalankan Proyek](#panduan-instalasi--menjalankan-proyek)
  - [1. Instalasi Dependensi](#1-instalasi-dependensi)
  - [2. Menjalankan MLflow Tracking Server](#2-menjalankan-mlflow-tracking-server)
  - [3. Melatih Model (Baseline & Hyperparameter Tuning)](#3-melatih-model-baseline--hyperparameter-tuning)
  - [4. Menjalankan MLflow Project (CI / Reproducible Run)](#4-menjalankan-mlflow-project-ci--reproducible-run)
  - [5. Menyiapkan Artefak Preprocessing & Model](#5-menyiapkan-artefak-preprocessing--model)
  - [6. Menjalankan Aplikasi Web Streamlit](#6-menjalankan-aplikasi-web-streamlit)
  - [7. Uji Prediksi via MLflow Model Serving (`input.json`)](#7-uji-prediksi-via-mlflow-model-serving-inputjson)
- [Catatan Penting & Manajemen File Besar](#catatan-penting--manajemen-file-besar)

---

## Ringkasan Proyek

| Komponen | Teknologi / Detail |
| :--- | :--- |
| **Algoritma** | `RandomForestClassifier` (`scikit-learn 1.7.2`) |
| **Target Klasifikasi** | `Credit_Score` (`Good`, `Standard`, `Poor`) |
| **Experiment Tracking** | MLflow `3.5.1` (`http://127.0.0.1:5000/`) |
| **Reproducible Packaging** | MLflow Project (`Latihan-CI/MLproject/MLproject` + `conda.yaml`) |
| **Feature Engineering** | 3 `LabelEncoder`, 15 `StandardScaler`, 2 `PCA` (`pca_1`: 10 -> 5 fitur, `pca_2`: 4 -> 2 fitur) |
| **Aplikasi Inferensi** | Streamlit (`app.py`) + modul preprocessing & prediksi (`preprocessAPI.py`) |
| **Runtime Python** | Python `3.12.7` |

---

## Arsitektur & Flowchart Alur Proses

### 1. Alur End-to-End MLOps (Training hingga Serving)

Diagram berikut menggambarkan keseluruhan siklus hidup model dari dataset hingga prediksi oleh pengguna akhir:

```mermaid
flowchart TD
    subgraph DATA["1. Data & Persiapan"]
        D1["Dataset Terproses PCA\ntrain_pca.csv & test_pca.csv"]
        D2["Generator Artefak Preprocessing\ncreate_preprocessing_files.py"]
    end

    subgraph TRAIN["2. Training & Eksperimen (MLflow)"]
        T1["Baseline Training\ncreditscoring/modelling.py\n(n_estimators=505, max_depth=37)"]
        T2["Hyperparameter Grid Search\ncreditscoring/modellingopt.py\n(5x5 = 25 kombinasi)"]
        T3["CI / Reproducible Run\nLatihan-CI/MLproject\n(mlflow run)"]
    end

    subgraph TRACK["3. MLflow Tracking Server"]
        M1["MLflow Server\nhttp://127.0.0.1:5000"]
        M2["Logging Otomatis & Manual\nParameters, Metrics (accuracy), Model Artifacts"]
        M3["Model Terbaik\nmodel.pkl"]
    end

    subgraph SERVE["4. Inferensi & Aplikasi"]
        S1["Artefak Preprocessing\npreprocessing/*.joblib"]
        S2["Aplikasi Web Streamlit\napp.py -> preprocessAPI.py"]
        S3["MLflow Model Serving REST API\nUji payload: input.json"]
        OUT["Hasil Prediksi Credit Score\nGood / Standard / Poor"]
    end

    D1 --> T1
    D1 --> T2
    D1 --> T3

    T1 --> M1
    T2 --> M1
    T3 --> M1
    M1 --> M2 --> M3

    D2 --> S1
    S1 --> S2
    M3 -- "Salin ke ./model/model.pkl" --> S2
    M3 -- "mlflow models serve" --> S3
    S2 --> OUT
    S3 --> OUT
```

---

### 2. Alur Pipeline Preprocessing & Reduksi Dimensi (PCA)

Ketika pengguna memasukkan 18 fitur mentah melalui `app.py`, fungsi `data_preprocessing()` di `preprocessAPI.py` mengubahnya menjadi 11 fitur final sebelum masuk ke model:

```mermaid
flowchart LR
    RAW["Input Mentah (18 Fitur)"]

    subgraph CAT["Fitur Kategorikal (3 Fitur)"]
        C1["Credit_Mix\nPayment_of_Min_Amount\nPayment_Behaviour"]
        C2["3x LabelEncoder\n(encoder_*.joblib)"]
    end

    subgraph AGE["Fitur Usia (1 Fitur)"]
        A1["Age"]
        A2["StandardScaler\n(scaler_Age.joblib)"]
    end

    subgraph PCA1["Grup Numerik Kredit (10 Fitur)"]
        P1A["Num_Bank_Accounts, Num_Credit_Card,\nInterest_Rate, Num_of_Loan,\nDelay_from_due_date, Num_of_Delayed_Payment,\nChanged_Credit_Limit, Num_Credit_Inquiries,\nOutstanding_Debt, Credit_History_Age"]
        P1B["10x StandardScaler"]
        P1C["PCA 1 (pca_1.joblib)\n10 fitur -> 5 komponen\npc1_1 .. pc1_5"]
    end

    subgraph PCA2["Grup Finansial Bulanan (4 Fitur)"]
        P2A["Monthly_Inhand_Salary,\nMonthly_Balance,\nAmount_invested_monthly,\nTotal_EMI_per_month"]
        P2B["4x StandardScaler"]
        P2C["PCA 2 (pca_2.joblib)\n4 fitur -> 2 komponen\npc2_1, pc2_2"]
    end

    MERGE["DataFrame Final (11 Fitur)\nAge, Credit_Mix, Payment_of_Min_Amount,\nPayment_Behaviour, pc1_1..pc1_5, pc2_1..pc2_2"]
    MODEL["RandomForestClassifier\n(./model/model.pkl)"]
    INV["Inverse Transform\n(encoder_target.joblib)"]
    RES["Prediksi: Good / Standard / Poor"]

    RAW --> C1 --> C2 --> MERGE
    RAW --> A1 --> A2 --> MERGE
    RAW --> P1A --> P1B --> P1C --> MERGE
    RAW --> P2A --> P2B --> P2C --> MERGE

    MERGE --> MODEL --> INV --> RES
```

---

### 3. Sequence Diagram Inferensi Aplikasi Streamlit

```mermaid
sequenceDiagram
    actor User as Pengguna
    participant UI as app.py (Streamlit UI)
    participant API as preprocessAPI.py
    participant PREP as preprocessing/*.joblib
    participant MDL as model/model.pkl

    User->>UI: Isi 18 fitur kredit & klik "Simpan & Tampilkan Data"
    UI->>UI: Susun input menjadi pandas.DataFrame
    UI->>API: data_preprocessing(data)
    API->>PREP: Transform Age, 3 fitur kategori, 10 fitur (PCA 1), 4 fitur (PCA 2)
    PREP-->>API: DataFrame 11 fitur terproses
    API-->>UI: Kembalikan new_data (ditampilkan di tabel UI)
    UI->>API: prediction(new_data)
    API->>MDL: model.predict(new_data)
    MDL-->>API: Label numerik hasil prediksi
    API->>PREP: encoder_target.inverse_transform(response)
    PREP-->>API: Label kelas (Good / Standard / Poor)
    API-->>UI: Kembalikan final_result
    UI-->>User: Tampilkan hasil prediksi Credit Score
```

---

## Struktur Repositori

```text
mlflowci/
├── app.py                              # Aplikasi web Streamlit untuk input data & prediksi
├── preprocessAPI.py                    # Pipeline preprocessing (scaler, encoder, PCA) & fungsi prediksi
├── input.json                          # Contoh payload JSON (format dataframe_split) untuk uji MLflow Serving
├── create_preprocessing_files.py       # Skrip pembuat artefak LabelEncoder, StandardScaler, dan PCA ke preprocessing/
├── create_dummy_preprocess.py          # Skrip helper pembuat artefak preprocessing dummy di model/
├── create_dummy_preprocess2.py         # Skrip helper alternatif pembuat artefak dummy di preprocessing/
├── creditscoring/
│   ├── modelling.py                    # Training baseline RandomForestClassifier + MLflow autolog
│   ├── modellingopt.py                 # Hyperparameter optimization (grid search 25 runs) + log model terbaik
│   ├── train_pca.csv                   # Dataset training terproses PCA (~50.808 baris)
│   └── test_pca.csv                    # Dataset pengujian terproses PCA (~5.000 baris)
├── Latihan-CI/
│   └── MLproject/
│       ├── MLproject                   # Definisi entry point & parameter default MLflow Project
│       ├── conda.yaml                  # Spesifikasi environment Python 3.12.7 & dependensi MLflow
│       ├── modelling.py                # Skrip training berparameter CLI (n_estimators, max_depth, dataset)
│       ├── train_pca.csv               # Dataset training untuk eksekusi MLflow Project / CI
│       └── test_pca.csv                # Dataset testing untuk eksekusi MLflow Project / CI
├── preprocessing/                      # Artefak aktif yang dimuat oleh preprocessAPI.py (*.joblib)
│   ├── encoder_*.joblib                # 4 LabelEncoder (3 fitur kategorikal + 1 target)
│   ├── scaler_*.joblib                 # 15 StandardScaler untuk fitur numerik
│   ├── pca_1.joblib                    # Model PCA grup 1 (10 -> 5 komponen)
│   └── pca_2.joblib                    # Model PCA grup 2 (4 -> 2 komponen)
├── model/                              # Direktori model inferensi (salin model.pkl hasil training ke sini)
├── .gitignore                          # Mengecualikan mlartifacts/, mlruns/, *.pkl, __pycache__/, *.pdf
└── .gitattributes                      # Aturan Git LFS untuk *.pkl
```

---

## Spesifikasi Fitur & Dataset

### Input Mentah pada Aplikasi (`app.py`)

| Grup | Fitur Input | Tipe | Transformasi |
| :--- | :--- | :--- | :--- |
| **Kategorikal** | `Credit_Mix` (`Good`, `Bad`, `Standard`) | Kategori | `encoder_Credit_Mix.joblib` |
| **Kategorikal** | `Payment_of_Min_Amount` (`Yes`, `No`) | Kategori | `encoder_Payment_of_Min_Amount.joblib` |
| **Kategorikal** | `Payment_Behaviour` | Kategori | `encoder_Payment_Behaviour.joblib` |
| **Numerik Tunggal** | `Age` | Numerik | `scaler_Age.joblib` |
| **Grup PCA 1 (10 -> 5)** | `Num_Bank_Accounts`, `Num_Credit_Card`, `Interest_Rate`, `Num_of_Loan`, `Delay_from_due_date`, `Num_of_Delayed_Payment`, `Changed_Credit_Limit`, `Num_Credit_Inquiries`, `Outstanding_Debt`, `Credit_History_Age` | Numerik | 10 `StandardScaler` -> `pca_1.joblib` (`pc1_1`..`pc1_5`) |
| **Grup PCA 2 (4 -> 2)** | `Monthly_Inhand_Salary`, `Monthly_Balance`, `Amount_invested_monthly`, `Total_EMI_per_month` | Numerik | 4 `StandardScaler` -> `pca_2.joblib` (`pc2_1`, `pc2_2`) |

### Kolom Dataset Terproses (`train_pca.csv` & `test_pca.csv`)

- **11 Fitur:** `Age`, `Credit_Mix`, `Payment_of_Min_Amount`, `Payment_Behaviour`, `pc1_1`, `pc1_2`, `pc1_3`, `pc1_4`, `pc1_5`, `pc2_1`, `pc2_2`
- **1 Target:** `Credit_Score` (`0`, `1`, `2` -> di-decode melalui `encoder_target.joblib` menjadi `Good`, `Standard`, atau `Poor`)
- **Split Training/Validasi:** `80%` train / `20%` test (`random_state=42`)

---

## Panduan Instalasi & Menjalankan Proyek

### 1. Instalasi Dependensi

Disarankan menggunakan **Python 3.12** dan virtual environment:

```bash
# Clone repositori
git clone https://github.com/pratama404/mlflowci.git
cd mlflowci

# Buat dan aktifkan virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install dependensi
pip install mlflow==3.5.1 scikit-learn==1.7.2 pandas==2.3.3 numpy==2.3.4 scipy==1.16.2 joblib streamlit requests
```

> Alternatifnya, untuk menjalankan MLflow Project dengan Conda, gunakan definisi environment pada `Latihan-CI/MLproject/conda.yaml`.

---

### 2. Menjalankan MLflow Tracking Server

Skrip di dalam folder `creditscoring/` mengirim log eksperimen ke `http://127.0.0.1:5000/`. Jalankan server MLflow terlebih dahulu di terminal terpisah:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Buka UI MLflow di browser: `http://127.0.0.1:5000`

---

### 3. Melatih Model (Baseline & Hyperparameter Tuning)

**A. Training Baseline** (`n_estimators=505`, `max_depth=37`, eksperimen `Latihan Credit Scoring`):

```bash
cd creditscoring
python modelling.py
```

**B. Hyperparameter Optimization** (eksperimen `Latihan Credit Scoring - Hyperparameter Optimization`):

Skrip `modellingopt.py` melakukan grid search sebanyak **25 kombinasi** (`n_estimators` dalam `np.linspace(10, 1000, 5)` dan `max_depth` dalam `np.linspace(1, 50, 5)`) serta otomatis menyimpan model dengan `accuracy` terbaik:

```bash
cd creditscoring
python modellingopt.py
```

---

### 4. Menjalankan MLflow Project (CI / Reproducible Run)

Folder `Latihan-CI/MLproject/` berisi konfigurasi `MLproject` yang menerima parameter `n_estimators`, `max_depth`, dan `dataset` untuk kebutuhan otomatisasi/CI:

```bash
# Menjalankan menggunakan environment Conda sesuai conda.yaml
mlflow run Latihan-CI/MLproject -P n_estimators=505 -P max_depth=35 -P dataset=train_pca.csv

# Atau menggunakan environment Python lokal yang sedang aktif (tanpa membuat env Conda baru)
mlflow run Latihan-CI/MLproject --env-manager=local -P n_estimators=505 -P max_depth=35 -P dataset=train_pca.csv
```

---

### 5. Menyiapkan Artefak Preprocessing & Model

1. **Artefak Preprocessing (`preprocessing/*.joblib`)** sudah tersedia di repositori. Jika ingin membuat ulang artefak dummy untuk pengujian cepat:
   ```bash
   python create_preprocessing_files.py
   ```
2. **Model Terlatih (`model/model.pkl`)**:
   File `*.pkl` tidak disimpan di GitHub karena ukurannya dapat mencapai ratusan MB. Setelah menjalankan training pada Langkah 3 atau 4, salin file `model.pkl` dari folder artefak MLflow (`mlartifacts/.../artifacts/model.pkl`) ke:
   ```text
   ./model/model.pkl
   ```

---

### 6. Menjalankan Aplikasi Web Streamlit

Pastikan `./model/model.pkl` sudah tersedia, lalu jalankan:

```bash
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit (default: `http://localhost:8501`), isi form 18 fitur kredit, dan klik **Simpan & Tampilkan Data** untuk melihat:
1. Tabel data input mentah
2. Tabel hasil preprocessing (11 fitur termasuk `pc1_1`–`pc1_5` dan `pc2_1`–`pc2_2`)
3. Hasil prediksi `Credit_Score`

---

### 7. Uji Prediksi via MLflow Model Serving (`input.json`)

Repositori menyertakan `input.json` dengan 5 sampel data terproses dalam format `dataframe_split` untuk menguji endpoint MLflow Model Serving:

```bash
# 1. Jalankan model serving dari Run ID / Model URI hasil training
mlflow models serve -m "runs:/<RUN_ID>/model" -p 5001 --no-conda

# 2. Kirim request prediksi menggunakan input.json
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d @input.json
```

---

## Catatan Penting & Manajemen File Besar

- **Mengapa `mlartifacts/`, `mlruns/`, dan `*.pkl` di-ignore?**
  Model `RandomForestClassifier` dengan `n_estimators` tinggi dapat menghasilkan file `model.pkl` berukuran 150–600 MB per run, melebihi batas file 100 MB di GitHub. Oleh karena itu, `.gitignore` secara eksplisit mengecualikan `mlartifacts/`, `mlruns/`, dan `*.pkl` agar repositori tetap ringan dan mudah di-clone.
- **Catatan Artefak Preprocessing:**
  Skrip `create_preprocessing_files.py` membuat `StandardScaler` dan `PCA` yang di-fit dengan data dummy untuk kebutuhan uji jalan pipeline. Untuk akurasi produksi yang optimal, pastikan seluruh file `preprocessing/*.joblib` diganti dengan scaler, encoder, dan PCA yang di-fit langsung pada dataset training mentah yang sama dengan saat pembuatan `train_pca.csv`.
