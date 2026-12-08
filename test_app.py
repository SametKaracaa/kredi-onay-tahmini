"""Girdi kontrolleri ve modelin uçtan uca testi.

Çalıştırmak için:  python test_app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from features import RAW_FEATURES
from validation import validate_inputs

BASE = Path(__file__).resolve().parent
RANGES = json.loads((BASE / "model" / "metrics.json").read_text(encoding="utf-8"))["numeric_ranges"]

VALID = {
    "Gender": "Kadın",
    "Married": "Bekâr",
    "Dependents": "0",
    "Education": "Üniversite mezunu",
    "Self_Employed": "Hayır",
    "Credit_History": "Var, ödemeler düzenli",
    "Property_Area": "Kentsel",
    "ApplicantIncome": 5000,
    "CoapplicantIncome": 0,
    "LoanAmount": 120,
    "Loan_Amount_Term": 360,
}


def case(name, overrides, expect_ok, expect_text=None, expect_warning=False):
    raw = {**VALID, **overrides}
    res = validate_inputs(raw, RANGES)
    assert res.ok == expect_ok, f"{name}: ok={res.ok}, hatalar={res.errors}"
    if expect_text:
        joined = " ".join(res.errors)
        assert expect_text in joined, f"{name}: '{expect_text}' bulunamadı -> {res.errors}"
    if expect_warning:
        assert res.warnings, f"{name}: uyarı bekleniyordu"
    print(f"  OK  {name}: {res.errors[0] if res.errors else (res.warnings[0] if res.warnings else 'geçerli')}")
    return res


print("Girdi kontrolleri:")
case("geçerli girdi", {}, True)
case("cinsiyet boş", {"Gender": None}, False, "seçilmedi")
case("geçersiz seçenek", {"Property_Area": "Mars"}, False, "geçersiz değer")
case("gelir boş", {"ApplicantIncome": None}, False, "boş bırakılamaz")
case("ortak gelir boş", {"CoapplicantIncome": None}, False, "0 yazın")
case("gelir metin", {"ApplicantIncome": "beş bin"}, False, "sayı olmalıdır")
case("negatif gelir", {"ApplicantIncome": -100}, False, "negatif olamaz")
case("toplam gelir 0", {"ApplicantIncome": 0, "CoapplicantIncome": 0}, False, "toplamı 0")
case("kredi tutarı 0", {"LoanAmount": 0}, False, "0'dan büyük")
case("vade çok uzun", {"Loan_Amount_Term": 600}, False, "12 ile 480")
case("vade kesirli", {"Loan_Amount_Term": 36.5}, False, "tam sayı")
case("aralık dışı gelir -> uyarı", {"ApplicantIncome": 200000}, True, expect_warning=True)
many = validate_inputs({}, RANGES)
assert len(many.errors) == 11, many.errors
print(f"  OK  tamamen boş form: {len(many.errors)} hata mesajı")

print("\nModel tahminleri:")
model = joblib.load(BASE / "model" / "loan_model.joblib")
good = validate_inputs(VALID, RANGES).record
bad = validate_inputs({**VALID, "Credit_History": "Yok ya da ödemeler düzensiz"}, RANGES).record
p_good = model.predict_proba(pd.DataFrame([good], columns=RAW_FEATURES))[0, 1]
p_bad = model.predict_proba(pd.DataFrame([bad], columns=RAW_FEATURES))[0, 1]
print(f"  kredi geçmişi var : onay olasılığı %{p_good * 100:.1f}")
print(f"  kredi geçmişi yok : onay olasılığı %{p_bad * 100:.1f}")
assert 0 <= p_bad < p_good <= 1
print("\nTüm testler geçti.")
