"""Veri yükleme, temizleme ve özellik hazırlama fonksiyonları."""

import pandas as pd
from sklearn.model_selection import train_test_split


def veri_yukle(dosya_yolu):
    """CSV dosyasını okuyup DataFrame olarak döndürür."""
    return pd.read_csv(dosya_yolu)


def aykiri_deger_temizle(df):
    """Yaşı 100'den büyük veya çalışma süresi 60 yıldan uzun hatalı kayıtları temizler."""
    kosul = (
        (df["person_age"] <= 100)
        & ((df["person_emp_length"] <= 60) | (df["person_emp_length"].isna()))
    )
    return df[kosul].copy()


def eksik_verileri_doldur(df, emp_medyan=None, int_medyan=None):
    """Çalışma süresi ve faiz oranındaki boş hücreleri medyan ile doldurur."""
    temiz = df.copy()
    if emp_medyan is None:
        emp_medyan = float(temiz["person_emp_length"].median())
    if int_medyan is None:
        int_medyan = float(temiz["loan_int_rate"].median())

    if "person_emp_length" in temiz.columns:
        temiz["person_emp_length"] = temiz["person_emp_length"].fillna(emp_medyan)
    if "loan_int_rate" in temiz.columns:
        temiz["loan_int_rate"] = temiz["loan_int_rate"].fillna(int_medyan)

    return temiz, emp_medyan, int_medyan


def ozellikleri_hazirla(df, hedef_sutun="loan_status"):
    """Girdi (X) ve hedef (y) değişkenlerini ayırır, kategorikleri sayısallaştırır."""
    X = df.drop(columns=[hedef_sutun])
    y = df[hedef_sutun]
    X_kodlu = pd.get_dummies(X, drop_first=True, dtype=int)
    return X_kodlu, y


def veriyi_bol(X, y, test_orani=0.2, rastgele_durum=42):
    """Veriyi sınıf dengesini koruyarak (stratify) eğitim ve test olarak böler."""
    return train_test_split(
        X, y, test_size=test_orani, random_state=rastgele_durum, stratify=y
    )


def toplu_veri_hazirla(df, sutunlar, emp_medyan, int_medyan):
    """Dışarıdan gelen toplu başvuru CSV'sini modelin beklediği 22 sütuna hizalar."""
    islem = df.drop(columns=["loan_status"], errors="ignore").copy()
    islem, _, _ = eksik_verileri_doldur(islem, emp_medyan=emp_medyan, int_medyan=int_medyan)

    if "loan_percent_income" not in islem.columns and {"loan_amnt", "person_income"}.issubset(islem.columns):
        islem["loan_percent_income"] = (islem["loan_amnt"] / islem["person_income"]).round(2)

    X_toplu = pd.get_dummies(islem, drop_first=False, dtype=int)
    return X_toplu.reindex(columns=sutunlar, fill_value=0)


def tekil_girdi_hazirla(musteri_bilgisi, sutunlar):
    """Tek bir müşteri sözlüğünü modelin beklediği tek satırlık DataFrame'e çevirir."""
    girdi = pd.DataFrame(0, index=[0], columns=sutunlar)

    sayisal_alanlar = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]
    for alan in sayisal_alanlar:
        if alan in musteri_bilgisi and alan in girdi.columns:
            girdi[alan] = musteri_bilgisi[alan]

    kategorik_alanlar = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]
    for alan in kategorik_alanlar:
        if alan in musteri_bilgisi:
            sutun_adi = f"{alan}_{musteri_bilgisi[alan]}"
            if sutun_adi in girdi.columns:
                girdi[sutun_adi] = 1

    return girdi