# Kredi Onay Tahmini – Streamlit Web Uygulaması

Kaggle'daki **Loan Prediction Problem Dataset** ile eğitilmiş bir Random Forest modeli, konut kredisi başvurusunun onaylanma olasılığını tahmin eder. Model, Streamlit ile web uygulamasına dönüştürülmüştür.

## Dosyalar

| Dosya | Ne işe yarar |
|---|---|
| `app.py` | Streamlit web uygulaması (form, tahmin, hata mesajları) |
| `validation.py` | Girdi kontrolleri ve Türkçe hata mesajları |
| `features.py` | Eğitimde ve uygulamada ortak kullanılan özellik dönüşümleri |
| `train_model.py` | Modelleri karşılaştırır, en iyisini eğitip kaydeder |
| `test_app.py` | Girdi kontrolleri ve model için testler |
| `data/loan_train.csv` | Veri seti (614 başvuru) |
| `model/loan_model.joblib` | Eğitilmiş model |
| `model/metrics.json` | Model karşılaştırması ve test sonuçları |
| `Rapor_Kredi_Onay_Tahmini.docx` | Ödev raporu (2 sayfa) |

## Sonuçlar

| Model | CV doğruluk | CV ROC-AUC |
|---|---|---|
| Lojistik Regresyon | %79,4 | 0,72 |
| **Random Forest** (seçilen) | %79,8 | 0,77 |
| Gradient Boosting | %78,2 | 0,74 |

Test kümesindeki 123 başvuruda doğruluk %85,4 ve ROC-AUC 0,85 oldu. Her başvuruya "onay" diyen basit bir model %69,1 alıyor. Modelin kararını en çok etkileyen alan kredi geçmişidir.

## Bilgisayarda çalıştırma

Proje klasöründe PowerShell açın ve sırayla çalıştırın:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır.

İsteğe bağlı olarak:

```powershell
.\.venv\Scripts\python train_model.py
```

```powershell
.\.venv\Scripts\python test_app.py
```

İlki modeli yeniden eğitir, ikincisi testleri çalıştırır.

## Canlı demo linki almak (Streamlit Community Cloud, ücretsiz)

1. <https://share.streamlit.io> adresine GitHub hesabınızla giriş yapın.
2. **Create app → Deploy a public app from GitHub** seçin.
3. Bu depoyu ve `main` dalını seçin. **Main file path** alanına `app.py` yazın.
4. **Advanced settings** bölümünden Python sürümünü **3.12** veya **3.13** seçin.
5. **Deploy** düğmesine basın. 1–2 dakika sonra `https://<uygulama-adı>.streamlit.app` gibi bir link oluşur. Bu linki raporun 7. bölümüne yazın.

> Model dosyası sunucudaki kütüphane sürümüyle yüklenemezse uygulama modeli `data/loan_train.csv` dosyasından birkaç saniyede yeniden eğitir.

## Video için öneri (en fazla 3 dk)

Windows'ta **Ekran Alıntısı Aracı → Kaydet** (Win+Shift+R) ya da **Xbox Game Bar** (Win+G) ile ekran kaydı alabilirsiniz.

| Süre | Gösterilecek |
|---|---|
| 0:00–0:20 | Uygulamanın amacı, yan paneldeki model bilgileri |
| 0:20–0:50 | Boş formla "Tahmin et": her alan için hata mesajı |
| 0:50–1:20 | Negatif gelir ve 600 aylık vade girilince çıkan hata mesajları |
| 1:20–2:00 | "Örnek doldur" ve tahmin: ONAYLANIR, olasılık yüzdesi, eminlik |
| 2:00–2:40 | Kredi geçmişini "Yok" yapıp tekrar tahmin: REDDEDİLİR |
| 2:40–3:00 | Kısa özet: kullanılan model, veri seti ve Streamlit |
