"""Model ve uygulamanın ortak kullandığı özellik tanımları.

Hem eğitim betiği (train_model.py) hem de web uygulaması (app.py) bu dosyayı
kullanır. Böylece eğitimde ve tahminde birebir aynı dönüşümler uygulanır.
"""

import numpy as np
import pandas as pd

TARGET = "Loan_Status"

# Kullanıcının arayüzden gireceği ham özellikler (veri setindeki sütun adları)
CATEGORICAL = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Credit_History",
    "Property_Area",
]
NUMERIC = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
]
RAW_FEATURES = CATEGORICAL + NUMERIC

# Ham özelliklerden türetilen ek sayısal özellikler
ENGINEERED = [
    "TotalIncome_log",
    "LoanAmount_log",
    "EMI_to_Income",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ham veriye türetilmiş özellikleri ekler.

    - TotalIncome_log: başvuran + eş/ortak gelirinin logaritması (gelir dağılımı çok çarpık)
    - LoanAmount_log: kredi tutarının logaritması
    - EMI_to_Income: aylık taksitin (tutar / vade) toplam aylık gelire oranı
    """
    df = df.copy()
    total_income = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["TotalIncome_log"] = np.log1p(total_income)
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])
    # LoanAmount veri setinde "bin" cinsinden verilmiş
    monthly_installment = df["LoanAmount"] * 1000 / df["Loan_Amount_Term"]
    df["EMI_to_Income"] = monthly_installment / total_income.replace(0, np.nan)
    # Credit_History 1/0 olarak geliyor; kategorik olarak ele alınması için metne çevir
    df["Credit_History"] = df["Credit_History"].map({1: "1", 0: "0", 1.0: "1", 0.0: "0"})
    df["Dependents"] = df["Dependents"].astype("object")
    return df
