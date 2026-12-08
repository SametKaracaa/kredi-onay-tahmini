"""Kullanıcı girdilerinin kontrolü.

Arayüzden gelen değerleri kontrol eder ve sorunları Türkçe, anlaşılır
mesajlarla döndürür. Streamlit'e bağımlı değildir, bu yüzden ayrıca test edilebilir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Arayüzde gösterilen Türkçe seçenek -> veri setindeki karşılığı
CHOICES = {
    "Gender": {"Erkek": "Male", "Kadın": "Female"},
    "Married": {"Evli": "Yes", "Bekâr": "No"},
    "Dependents": {"0": "0", "1": "1", "2": "2", "3 veya daha fazla": "3+"},
    "Education": {"Üniversite mezunu": "Graduate", "Üniversite mezunu değil": "Not Graduate"},
    "Self_Employed": {"Evet": "Yes", "Hayır": "No"},
    "Credit_History": {
        "Var, ödemeler düzenli": 1,
        "Yok ya da ödemeler düzensiz": 0,
    },
    "Property_Area": {"Kentsel": "Urban", "Yarı kentsel": "Semiurban", "Kırsal": "Rural"},
}

LABELS = {
    "Gender": "Cinsiyet",
    "Married": "Medeni durum",
    "Dependents": "Bakmakla yükümlü olunan kişi sayısı",
    "Education": "Eğitim durumu",
    "Self_Employed": "Serbest meslek",
    "Credit_History": "Kredi geçmişi",
    "Property_Area": "Mülkün bulunduğu bölge",
    "ApplicantIncome": "Başvuranın aylık geliri",
    "CoapplicantIncome": "Eş / ortak başvuranın aylık geliri",
    "LoanAmount": "Kredi tutarı (bin)",
    "Loan_Amount_Term": "Vade (ay)",
}

MIN_TERM, MAX_TERM = 12, 480


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    record: dict | None = None  # modele verilecek, veri setiyle aynı biçimde kayıt

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def _fmt(x: float) -> str:
    """1234.5 -> '1.234,5' (Türkçe sayı biçimi)."""
    text = f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def validate_inputs(raw: dict, numeric_ranges: dict | None = None) -> ValidationResult:
    """Arayüz değerlerini kontrol eder.

    raw: alan adı -> arayüzden gelen değer (seçenekler Türkçe metin, sayılar float/int/None)
    numeric_ranges: eğitim verisindeki min/max değerler; dışına çıkılırsa uyarı verilir.
    """
    result = ValidationResult()
    record: dict = {}

    # 1) Seçim alanları: boş mu, geçerli bir seçenek mi?
    for col, mapping in CHOICES.items():
        value = raw.get(col)
        if _is_missing(value):
            result.errors.append(f"«{LABELS[col]}» seçilmedi. Lütfen listeden bir seçenek seçin.")
        elif value not in mapping:
            result.errors.append(
                f"«{LABELS[col]}» için geçersiz değer: '{value}'. "
                f"Geçerli seçenekler: {', '.join(mapping)}."
            )
        else:
            record[col] = mapping[value]

    # 2) Sayısal alanlar: boş mu, sayı mı?
    numbers: dict[str, float] = {}
    for col in ("ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"):
        value = raw.get(col)
        if _is_missing(value):
            hint = " Eş / ortak başvuran yoksa 0 yazın." if col == "CoapplicantIncome" else ""
            result.errors.append(f"«{LABELS[col]}» boş bırakılamaz.{hint}")
            continue
        try:
            number = float(str(value).replace(",", ".")) if isinstance(value, str) else float(value)
        except (TypeError, ValueError):
            result.errors.append(f"«{LABELS[col]}» bir sayı olmalıdır (girilen: '{value}').")
            continue
        if math.isnan(number) or math.isinf(number):
            result.errors.append(f"«{LABELS[col]}» geçerli bir sayı değil.")
            continue
        numbers[col] = number

    # 3) Mantıksal kurallar
    for col in ("ApplicantIncome", "CoapplicantIncome"):
        if col in numbers and numbers[col] < 0:
            result.errors.append(f"«{LABELS[col]}» negatif olamaz.")

    if (
        "ApplicantIncome" in numbers
        and "CoapplicantIncome" in numbers
        and numbers["ApplicantIncome"] >= 0
        and numbers["CoapplicantIncome"] >= 0
        and numbers["ApplicantIncome"] + numbers["CoapplicantIncome"] == 0
    ):
        result.errors.append(
            "Başvuranın ve eş / ortak başvuranın gelirlerinin toplamı 0 olamaz. "
            "Kredi değerlendirmesi için en az birinin geliri olmalıdır."
        )

    if "LoanAmount" in numbers and numbers["LoanAmount"] <= 0:
        result.errors.append(f"«{LABELS['LoanAmount']}» 0'dan büyük olmalıdır.")

    if "Loan_Amount_Term" in numbers:
        term = numbers["Loan_Amount_Term"]
        if not term.is_integer():
            result.errors.append(f"«{LABELS['Loan_Amount_Term']}» tam sayı olmalıdır (ör. 360).")
        elif not MIN_TERM <= term <= MAX_TERM:
            result.errors.append(
                f"«{LABELS['Loan_Amount_Term']}» {MIN_TERM} ile {MAX_TERM} ay arasında olmalıdır "
                f"(girilen: {_fmt(term)})."
            )

    if result.errors:
        return result

    record.update(numbers)

    # 4) Eğitim verisinin dışında kalan değerler için uyarı (hata değil)
    if numeric_ranges:
        for col, rng in numeric_ranges.items():
            if col in record and not rng["min"] <= record[col] <= rng["max"]:
                result.warnings.append(
                    f"«{LABELS[col]}» değeri ({_fmt(record[col])}) modelin eğitildiği verideki "
                    f"aralığın ({_fmt(rng['min'])} – {_fmt(rng['max'])}) dışında. "
                    "Tahmin daha az güvenilir olabilir."
                )

    result.record = record
    return result
