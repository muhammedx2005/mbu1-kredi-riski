"""Kredi Riski Tahmin Sistemi - Ana giriş noktası (ince katman)."""

from pathlib import Path

from src.model import KrediRiskModelleyici
from src.utils import bolum_basligi, sayi_al, secim_al
from src.veri import (
    aykiri_deger_temizle,
    eksik_verileri_doldur,
    ozellikleri_hazirla,
    tekil_girdi_hazirla,
    toplu_veri_hazirla,
    veri_yukle,
    veriyi_bol,
)

HAM_VERI_YOLU = Path("data/credit_risk_dataset.csv")
ORNEK_VERI_YOLU = Path("data/ornek.csv")
MODEL_YOLU = Path("en_iyi_model.pkl")


def egitim_akisini_calistir():
    """Veriyi temizler, 5 modeli yarıştırır ve en iyi modeli kaydeder."""
    bolum_basligi("1. VERİ HAZIRLAMA VE MODEL EĞİTİMİ")
    df_ham = veri_yukle(HAM_VERI_YOLU)
    df_temiz = aykiri_deger_temizle(df_ham)
    df_hazir, emp_medyan, int_medyan = eksik_verileri_doldur(df_temiz)
    print(f"Ham kayıt: {len(df_ham)} | Temizlenen aykırı: {len(df_ham) - len(df_temiz)} | Kalan: {len(df_hazir)}")

    X, y = ozellikleri_hazirla(df_hazir)
    X_train, X_test, y_train, y_test = veriyi_bol(X, y)

    modelleyici = KrediRiskModelleyici()
    sonuc_tablosu = modelleyici.egit_ve_karsilastir(X_train, X_test, y_train, y_test)

    print("\n=== MODEL KARŞILAŞTIRMA SONUÇLARI ===")
    print(sonuc_tablosu.to_string(index=False))
    print(f"\nSeçilen en iyi model: {modelleyici.en_iyi_model_adi} (ROC-AUC: {modelleyici.en_iyi_auc:.4f})")

    ek_bilgiler = {"emp_medyan": emp_medyan, "int_medyan": int_medyan}
    modelleyici.kaydet(MODEL_YOLU, ek_bilgiler=ek_bilgiler)
    print(f"Model paketi '{MODEL_YOLU}' olarak kaydedildi.")
    return modelleyici, ek_bilgiler


def toplu_tahmin_calistir(modelleyici, ek_bilgiler):
    """data/ornek.csv dosyasındaki başvuruları seçilen risk eşiğine göre değerlendirir."""
    bolum_basligi("TOPLU BAŞVURU ANALİZİ (data/ornek.csv)")
    esik_yuzde = sayi_al("Karar risk eşiği (%10 - %90, önerilen 50): ", minimum=10, maksimum=90)
    esik = esik_yuzde / 100.0

    df_ornek = veri_yukle(ORNEK_VERI_YOLU)
    X_toplu = toplu_veri_hazirla(
        df_ornek, modelleyici.sutunlar, ek_bilgiler["emp_medyan"], ek_bilgiler["int_medyan"]
    )
    olasiliklar, kararlar = modelleyici.karar_ver(X_toplu, esik=esik)

    sonuc = df_ornek[["person_age", "person_income", "loan_amnt", "loan_grade"]].copy()
    sonuc["Risk (%)"] = (olasiliklar * 100).round(1)
    sonuc["Karar"] = kararlar

    onay_sayisi = int((olasiliklar < esik).sum())
    ret_sayisi = len(sonuc) - onay_sayisi
    print(sonuc.to_string(index=False))
    print(f"\nÖzet -> Toplam: {len(sonuc)} | Onay: {onay_sayisi} | Ret: {ret_sayisi} | Ortalama Risk: %{olasiliklar.mean() * 100:.1f}")


def tekil_tahmin_calistir(modelleyici):
    """Kullanıcıdan tek bir müşterinin bilgilerini alıp risk analizi yapar."""
    bolum_basligi("TEKİL MÜŞTERİ RİSK ANALİZİ")
    yas = sayi_al("Yaş (18-100): ", minimum=18, maksimum=100)
    gelir = sayi_al("Yıllık Gelir ($): ", minimum=1000, maksimum=10000000)
    calisma_suresi = sayi_al("Çalışma Süresi (yıl, 0-60): ", minimum=0, maksimum=60, ondalikli=True)
    ev_durumu = secim_al("Ev Sahipliği", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    kredi_amaci = secim_al("Kredi Amacı", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    kredi_notu = secim_al("Kredi Notu", ["A", "B", "C", "D", "E", "F", "G"])
    kredi_tutari = sayi_al("Kredi Tutarı ($): ", minimum=500, maksimum=1000000)
    faiz_orani = sayi_al("Faiz Oranı (%): ", minimum=1.0, maksimum=40.0, ondalikli=True)
    kredi_gecmisi = sayi_al("Kredi Geçmişi (yıl): ", minimum=0, maksimum=50)
    gecmis_temerrut = secim_al("Geçmiş Temerrüt Kaydı", ["Y", "N"])
    esik_yuzde = sayi_al("Karar Risk Eşiği (%10 - %90): ", minimum=10, maksimum=90)

    musteri = {
        "person_age": yas,
        "person_income": gelir,
        "person_emp_length": calisma_suresi,
        "person_home_ownership": ev_durumu,
        "loan_intent": kredi_amaci,
        "loan_grade": kredi_notu,
        "loan_amnt": kredi_tutari,
        "loan_int_rate": faiz_orani,
        "loan_percent_income": round(kredi_tutari / gelir, 2),
        "cb_person_cred_hist_length": kredi_gecmisi,
        "cb_person_default_on_file": gecmis_temerrut,
    }

    girdi = tekil_girdi_hazirla(musteri, modelleyici.sutunlar)
    olasiliklar, kararlar = modelleyici.karar_ver(girdi, esik=esik_yuzde / 100.0)
    print(f"\nTemerrüt Riski: %{olasiliklar[0] * 100:.1f} | Karar: {kararlar[0]}")


def main():
    if MODEL_YOLU.exists():
        modelleyici, ek_bilgiler = KrediRiskModelleyici.yukle(MODEL_YOLU)
        print(f"Hazır model yüklendi: {modelleyici.en_iyi_model_adi} (ROC-AUC: {modelleyici.en_iyi_auc:.4f})")
    else:
        modelleyici, ek_bilgiler = egitim_akisini_calistir()

    while True:
        bolum_basligi("KREDİ RİSKİ TAHMİN SİSTEMİ - MENÜ")
        print("1 - Modelleri yeniden eğit ve kıyasla")
        print("2 - Örnek toplu başvuruları analiz et (data/ornek.csv)")
        print("3 - Tekil müşteri için canlı risk tahmini yap")
        print("0 - Çıkış")

        secim = input("\nSeçiminiz: ").strip()
        if secim == "1":
            modelleyici, ek_bilgiler = egitim_akisini_calistir()
        elif secim == "2":
            toplu_tahmin_calistir(modelleyici, ek_bilgiler)
        elif secim == "3":
            tekil_tahmin_calistir(modelleyici)
        elif secim == "0":
            print("Çıkış yapıldı.")
            break
        else:
            print("Geçersiz seçim, lütfen 0-3 arasında bir değer girin.")


if __name__ == "__main__":
    main()