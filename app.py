"""Kredi Onay Tahmini - Streamlit web uygulaması.

Çalıştırmak için:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import RAW_FEATURES
from validation import CHOICES, LABELS, MAX_TERM, MIN_TERM, _fmt, validate_inputs

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "loan_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

st.set_page_config(page_title="Kredi Onay Tahmini", page_icon="🏦", layout="centered")


# --------------------------------------------------------------------------- model
@st.cache_resource(show_spinner="Model yükleniyor...")
def load_model():
    """Kayıtlı modeli yükler; yüklenemezse (dosya yok / sürüm uyumsuz) veriden yeniden eğitir."""
    try:
        model = joblib.load(MODEL_PATH)
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return model, metrics
    except Exception:
        from train_model import train

        return train(verbose=False)


try:
    model, metrics = load_model()
except Exception as exc:  # veri dosyası da yoksa uygulama anlamlı bir mesajla durur
    st.error(
        "Model yüklenemedi ve yeniden eğitilemedi. `model/` ve `data/` klasörlerinin "
        f"uygulamayla aynı yerde olduğundan emin olun.\n\nAyrıntı: {exc}"
    )
    st.stop()


def pct(p: float) -> str:
    return "%" + f"{p * 100:.1f}".replace(".", ",")


# --------------------------------------------------------------------------- örnek / temizle
EXAMPLE = {
    "Gender": "Erkek",
    "Married": "Evli",
    "Dependents": "1",
    "Education": "Üniversite mezunu",
    "Self_Employed": "Hayır",
    "Credit_History": "Var, ödemeler düzenli",
    "Property_Area": "Yarı kentsel",
    "ApplicantIncome": 4500.0,
    "CoapplicantIncome": 1500.0,
    "LoanAmount": 130.0,
    "Loan_Amount_Term": 360,
}


def fill_example():
    for key, value in EXAMPLE.items():
        st.session_state[key] = value


def clear_form():
    for key in EXAMPLE:
        st.session_state[key] = None
    st.session_state.pop("last_result", None)


# --------------------------------------------------------------------------- yan panel
with st.sidebar:
    st.header("Model hakkında")
    test = metrics["test"]
    st.markdown(
        f"""
- **Model:** {metrics['selected_model']}
- **Veri seti:** Loan Prediction (Kaggle), {metrics['n_rows']} başvuru
- **Test doğruluğu:** {pct(test['accuracy'])}
- **ROC-AUC:** {test['roc_auc']:.2f}
"""
    )
    st.caption(
        "Model geçmiş başvurulardan öğrenilmiş istatistiksel bir tahmin üretir. "
        "Eğitim amaçlıdır; gerçek bir kredi kararı yerine geçmez."
    )

# --------------------------------------------------------------------------- başlık
st.title("🏦 Kredi Onay Tahmini")
st.write(
    "Başvuru bilgilerini girin; makine öğrenmesi modeli konut kredisinin onaylanma "
    "olasılığını hesaplasın. Tüm alanlar zorunludur."
)

c1, c2, _ = st.columns([1, 1, 2])
c1.button("Örnek doldur", on_click=fill_example, width="stretch")
c2.button("Formu temizle", on_click=clear_form, width="stretch")

# --------------------------------------------------------------------------- form
PLACEHOLDER = "Seçiniz..."

with st.form("loan_form"):
    st.subheader("Kişisel bilgiler")
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox(LABELS["Gender"], list(CHOICES["Gender"]), index=None,
                     placeholder=PLACEHOLDER, key="Gender")
        st.selectbox(LABELS["Dependents"], list(CHOICES["Dependents"]), index=None,
                     placeholder=PLACEHOLDER, key="Dependents")
        st.selectbox(LABELS["Self_Employed"], list(CHOICES["Self_Employed"]), index=None,
                     placeholder=PLACEHOLDER, key="Self_Employed")
    with col2:
        st.selectbox(LABELS["Married"], list(CHOICES["Married"]), index=None,
                     placeholder=PLACEHOLDER, key="Married")
        st.selectbox(LABELS["Education"], list(CHOICES["Education"]), index=None,
                     placeholder=PLACEHOLDER, key="Education")
        st.selectbox(LABELS["Property_Area"], list(CHOICES["Property_Area"]), index=None,
                     placeholder=PLACEHOLDER, key="Property_Area")

    st.subheader("Gelir ve kredi bilgileri")
    col3, col4 = st.columns(2)
    with col3:
        st.number_input(LABELS["ApplicantIncome"], value=None, step=100.0, format="%.0f",
                        placeholder="ör. 4500", key="ApplicantIncome")
        st.number_input(LABELS["LoanAmount"], value=None, step=10.0, format="%.0f",
                        placeholder="ör. 130 (= 130.000)", key="LoanAmount",
                        help="Veri setindeki gibi bin cinsinden girin: 130 → 130.000")
    with col4:
        st.number_input(LABELS["CoapplicantIncome"], value=None, step=100.0, format="%.0f",
                        placeholder="yoksa 0", key="CoapplicantIncome")
        st.number_input(LABELS["Loan_Amount_Term"], value=None, step=12,
                        placeholder="ör. 360 (30 yıl)", key="Loan_Amount_Term",
                        help=f"{MIN_TERM} ile {MAX_TERM} ay arasında olmalıdır.")

    st.selectbox(
        LABELS["Credit_History"], list(CHOICES["Credit_History"]), index=None,
        placeholder=PLACEHOLDER, key="Credit_History",
        help="Daha önce kullanılan kredilerin bankanın kriterlerine uygun ödenip ödenmediği.",
    )

    submitted = st.form_submit_button("Tahmin et", type="primary", width="stretch")

# --------------------------------------------------------------------------- tahmin
if submitted:
    raw = {col: st.session_state.get(col) for col in RAW_FEATURES}
    check = validate_inputs(raw, metrics.get("numeric_ranges"))

    if not check.ok:
        st.session_state.pop("last_result", None)
        st.error(
            "**Tahmin yapılamadı, lütfen aşağıdaki alanları düzeltin:**\n\n"
            + "\n".join(f"- {msg}" for msg in check.errors)
        )
    else:
        try:
            row = pd.DataFrame([check.record], columns=RAW_FEATURES)
            proba = float(model.predict_proba(row)[0, 1])
            st.session_state["last_result"] = {
                "proba": proba,
                "record": check.record,
                "warnings": check.warnings,
                "raw": raw,
            }
        except Exception as exc:
            st.session_state.pop("last_result", None)
            st.error(f"Tahmin sırasında beklenmeyen bir hata oluştu: {exc}")

result = st.session_state.get("last_result")
if result:
    proba = result["proba"]
    approved = proba >= 0.5
    rec = result["record"]

    st.divider()
    st.subheader("Sonuç")
    if approved:
        st.success(f"### ✅ Kredi büyük olasılıkla ONAYLANIR\nOnay olasılığı: **{pct(proba)}**")
    else:
        st.error(f"### ❌ Kredi büyük olasılıkla REDDEDİLİR\nOnay olasılığı: **{pct(proba)}**")

    m1, m2, m3 = st.columns(3)
    m1.metric("Onay olasılığı", pct(proba))
    m2.metric("Ret olasılığı", pct(1 - proba))
    confidence = abs(proba - 0.5) * 2
    level = "Yüksek" if confidence >= 0.6 else "Orta" if confidence >= 0.3 else "Düşük"
    m3.metric("Modelin eminliği", level)
    st.progress(proba, text=f"Onay olasılığı {pct(proba)}  (eşik: %50)")

    total_income = rec["ApplicantIncome"] + rec["CoapplicantIncome"]
    installment = rec["LoanAmount"] * 1000 / rec["Loan_Amount_Term"]
    st.caption(
        f"Toplam aylık gelir: {_fmt(total_income)} · Tahmini aylık taksit (faizsiz): "
        f"{_fmt(round(installment))} · Taksit / gelir oranı: {pct(installment / total_income)}"
    )
    if rec["Credit_History"] == 0:
        st.info(
            "Bu veri setinde kredi kararını en çok etkileyen alan **kredi geçmişidir**. "
            "Kredi geçmişi olmayan başvuruların çok büyük kısmı reddedilmiştir."
        )

    for warning in result["warnings"]:
        st.warning(warning)

    with st.expander("Girilen bilgiler"):
        summary = pd.DataFrame(
            {"Alan": [LABELS[c] for c in RAW_FEATURES],
             "Değer": [str(result["raw"][c]) for c in RAW_FEATURES]}
        )
        st.dataframe(summary, hide_index=True, width="stretch")
