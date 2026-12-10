# Kredi Riski Tahmin Sistemi (MBU1 Dönem Projesi)

Bu proje, kredi başvurularının temerrüt (ödenmeme) riskini makine öğrenmesi modelleriyle tahmin etmek ve yazılım mühendisliği ilkelerine uygun modüler bir Python mimarisi kurmak amacıyla geliştirilmiştir.

## Proje Yapısı

```text
mbu1-kredi-riski/
├── README.md            # Proje açıklaması ve kullanım kılavuzu
├── requirements.txt     # Bağımlı Python kütüphaneleri
├── .gitignore           # GitHub'a gönderilmeyecek büyük/geçici dosyalar
├── main.py              # İnce giriş noktası (modülleri çağırır)
├── data/
│   └── ornek.csv        # Toplu tahmin testi için 20 kayıtlık örnek veri
├── src/
│   ├── __init__.py      # Paket tanımlayıcı
│   ├── veri.py          # Veri yükleme, aykırı/eksik temizliği ve kodlama
│   ├── model.py         # KrediRiskModelleyici sınıfı (eğitim, kıyas, tahmin)
│   └── utils.py         # Zamanlayıcı dekoratörü ve güvenli girdi fonksiyonları
├── tests/
│   └── test_veri.py     # pytest birim testleri
└── notebooks/
    └── kesif.ipynb      # Keşifsel Veri Analizi (EDA) defteri
```

## Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri kurun:
```bash
py -m pip install -r requirements.txt
```

2. Otomatik birim testlerini çalıştırın:
```bash
py -m pytest -v
```

3. Uygulamayı başlatın:
```bash
py main.py
```

> **Veri Seti Notu:** Ham veri seti (`data/credit_risk_dataset.csv`, 32.581 kayıt) dosya boyutu nedeniyle `.gitignore` ile depo dışında tutulmuştur. Toplu analiz testi için 20 kayıtlık `data/ornek.csv` dosyası depoda yer almaktadır.

## Model Karşılaştırma Özeti

5 sınıflandırma algoritması (%80 eğitim / %20 test, `stratify=y`) ROC-AUC metriğine göre kıyaslanmıştır:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8639 | 0.7681 | 0.5384 | 0.6330 | 0.8622 |
| Random Forest | 0.9291 | 0.9571 | 0.7065 | 0.8130 | 0.9268 |
| **XGBoost (Seçilen)** | **0.9323** | **0.9520** | **0.7262** | **0.8240** | **0.9485** |
| XGBoost (Dengesiz Veri Ayarlı) | 0.9165 | 0.8125 | 0.8023 | 0.8074 | 0.9484 |
| Neural Network (MLP) | 0.9099 | 0.8534 | 0.7087 | 0.7743 | 0.8984 |