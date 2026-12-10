"""Kredi Riski Tahmin Sistemi - Karar Destek Web Arayüzü."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import shap
except ImportError:
    shap = None

from src.model import KrediRiskModelleyici
from src.veri import tekil_girdi_hazirla, toplu_veri_hazirla, veri_yukle

MODEL_YOLU = Path("en_iyi_model.pkl")
ORNEK_VERI_YOLU = Path("data/ornek.csv")

EV_SECENEKLERI = {
    "Kira (RENT)": "RENT",
    "İpotekli (MORTGAGE)": "MORTGAGE",
    "Ev Sahibi (OWN)": "OWN",
    "Diğer (OTHER)": "OTHER",
}

AMAC_SECENEKLERI = {
    "Eğitim": "EDUCATION",
    "Sağlık": "MEDICAL",
    "Girişim / İş": "VENTURE",
    "Kişisel": "PERSONAL",
    "Ev Tadilatı": "HOMEIMPROVEMENT",
    "Borç Birleştirme": "DEBTCONSOLIDATION",
}

TEMERRUT_SECENEKLERI = {
    "Hayır (Temiz)": "N",
    "Evet (Temerrüt Var)": "Y",
}

OZELLIK_ADLARI = {
    "person_age": "Yaş",
    "person_income": "Yıllık Gelir",
    "person_emp_length": "Çalışma Süresi",
    "loan_amnt": "Kredi Tutarı",
    "loan_int_rate": "Faiz Oranı (%)",
    "loan_percent_income": "Kredi / Gelir Oranı",
    "cb_person_cred_hist_length": "Kredi Geçmişi (Yıl)",
    "person_home_ownership_RENT": "Ev Durumu: Kira",
    "person_home_ownership_OWN": "Ev Durumu: Ev Sahibi",
    "person_home_ownership_OTHER": "Ev Durumu: Diğer",
    "loan_intent_EDUCATION": "Amaç: Eğitim",
    "loan_intent_HOMEIMPROVEMENT": "Amaç: Ev Tadilatı",
    "loan_intent_MEDICAL": "Amaç: Sağlık",
    "loan_intent_PERSONAL": "Amaç: Kişisel",
    "loan_intent_VENTURE": "Amaç: Girişim",
    "loan_grade_B": "Kredi Notu: B",
    "loan_grade_C": "Kredi Notu: C",
    "loan_grade_D": "Kredi Notu: D",
    "loan_grade_E": "Kredi Notu: E",
    "loan_grade_F": "Kredi Notu: F",
    "loan_grade_G": "Kredi Notu: G",
    "cb_person_default_on_file_Y": "Geçmiş Temerrüt Kaydı",
}

st.set_page_config(
    page_title="Kredi Riski Karar Destek Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .karar-karti {
        padding: 16px 20px;
        border-radius: 10px;
        margin: 14px 0 18px 0;
        border-left: 5px solid;
        line-height: 1.55;
    }
    .karar-onay {
        background-color: rgba(34, 197, 94, 0.10);
        border-color: #22c55e;
        color: #dcfce7;
    }
    .karar-ret {
        background-color: rgba(239, 68, 68, 0.12);
        border-color: #ef4444;
        color: #fee2e2;
    }
    .risk-kapsayici {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 12px 0 22px 0;
    }
    .risk-ust-satir {
        display: flex;
        justify-content: space-between;
        color: #e6edf3;
        font-size: 0.95rem;
        margin-bottom: 12px;
    }
    .risk-ray {
        position: relative;
        width: 100%;
        height: 22px;
        background-color: #21262d;
        border-radius: 999px;
        overflow: visible;
    }
    .risk-dolgu {
        height: 100%;
        border-radius: 999px;
        transition: width 0.25s ease;
    }
    .risk-esik-cizgi {
        position: absolute;
        top: -6px;
        bottom: -6px;
        width: 3px;
        background-color: #f8fafc;
        border-radius: 2px;
    }
    .risk-eksen {
        display: flex;
        justify-content: space-between;
        color: #8b949e;
        font-size: 0.8rem;
        margin-top: 10px;
    }
    .bos-alan {
        background-color: #161b22;
        border: 1px dashed #30363d;
        border-radius: 10px;
        padding: 32px 24px;
        text-align: center;
        color: #94a3b8;
        margin-top: 16px;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def koyu_tema_uygula(fig, ax):
    """Matplotlib grafiklerini koyu arayüz ile uyumlu hale getirir."""
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#161B22")
    ax.tick_params(colors="#E6EDF3", labelsize=9)
    ax.xaxis.label.set_color("#E6EDF3")
    ax.yaxis.label.set_color("#E6EDF3")
    ax.title.set_color("#FFFFFF")
    for kenar in ax.spines.values():
        kenar.set_color("#30363D")


def sutun_turkcelestir(ad):
    return OZELLIK_ADLARI.get(ad, ad)


@st.cache_resource
def modeli_getir():
    return KrediRiskModelleyici.yukle(MODEL_YOLU)


@st.cache_data
def kalibreli_profilleri_hazirla(_modelleyici):
    """Düşük, sınırda (~%50) ve yüksek riskli örnek profilleri hazırlar."""
    dusuk = {
        "yas": 36,
        "gelir": 92000,
        "calisma": 9.0,
        "ev": "Ev Sahibi (OWN)",
        "amac": "Eğitim",
        "not": "A",
        "tutar": 7500,
        "faiz": 7.2,
        "gecmis": 11,
        "temerrut": "Hayır (Temiz)",
    }
    yuksek = {
        "yas": 22,
        "gelir": 18000,
        "calisma": 1.0,
        "ev": "Kira (RENT)",
        "amac": "Sağlık",
        "not": "E",
        "tutar": 12000,
        "faiz": 17.8,
        "gecmis": 2,
        "temerrut": "Evet (Temerrüt Var)",
    }

    adaylar = []
    for gelir in [28000, 36000, 46000, 58000]:
        for oran in [0.18, 0.24, 0.30, 0.35]:
            for kredi_notu, faiz in [("B", 11.0), ("C", 13.5), ("D", 15.4)]:
                for ev_etiket, ev_kod in [("Kira (RENT)", "RENT"), ("İpotekli (MORTGAGE)", "MORTGAGE")]:
                    for amac_etiket, amac_kod in [
                        ("Borç Birleştirme", "DEBTCONSOLIDATION"),
                        ("Sağlık", "MEDICAL"),
                        ("Kişisel", "PERSONAL"),
                    ]:
                        tutar = int(round((gelir * oran) / 500.0) * 500)
                        adaylar.append(
                            {
                                "form": {
                                    "yas": 29,
                                    "gelir": gelir,
                                    "calisma": 3.0,
                                    "ev": ev_etiket,
                                    "amac": amac_etiket,
                                    "not": kredi_notu,
                                    "tutar": tutar,
                                    "faiz": faiz,
                                    "gecmis": 5,
                                    "temerrut": "Hayır (Temiz)",
                                },
                                "model_girdi": {
                                    "person_age": 29,
                                    "person_income": gelir,
                                    "person_emp_length": 3.0,
                                    "person_home_ownership": ev_kod,
                                    "loan_intent": amac_kod,
                                    "loan_grade": kredi_notu,
                                    "loan_amnt": tutar,
                                    "loan_int_rate": faiz,
                                    "loan_percent_income": round(tutar / gelir, 2),
                                    "cb_person_cred_hist_length": 5,
                                    "cb_person_default_on_file": "N",
                                },
                            }
                        )

    satirlar = [tekil_girdi_hazirla(a["model_girdi"], _modelleyici.sutunlar) for a in adaylar]
    X_aday = pd.concat(satirlar, ignore_index=True)
    olasiliklar = _modelleyici.olasilik_tahmin_et(X_aday)
    en_yakin_idx = int(np.argmin(np.abs(olasiliklar - 0.50)))
    sinir = adaylar[en_yakin_idx]["form"]

    return {"dusuk": dusuk, "sinir": sinir, "yuksek": yuksek}


def risk_cubugu_html(risk_yuzde, esik_yuzde):
    """Temiz yatay risk ve banka eşiği göstergesi üretir."""
    renk = "#ef4444" if risk_yuzde >= esik_yuzde else "#22c55e"
    genislik = min(max(risk_yuzde, 0.0), 100.0)
    esik_konum = min(max(esik_yuzde, 3.0), 97.0)
    return f"""
    <div class="risk-kapsayici">
        <div class="risk-ust-satir">
            <div><strong>Temerrüt Riski:</strong> %{risk_yuzde:.1f}</div>
            <div><strong>Banka Karar Eşiği:</strong> %{esik_yuzde}</div>
        </div>
        <div class="risk-ray">
            <div class="risk-dolgu" style="width: {genislik:.1f}%; background-color: {renk};"></div>
            <div class="risk-esik-cizgi" style="left: {esik_konum:.1f}%;"></div>
        </div>
        <div class="risk-eksen">
            <div>%0</div>
            <div>%25</div>
            <div>%50</div>
            <div>%75</div>
            <div>%100</div>
        </div>
    </div>
    """


def shap_hesapla(modelleyici, girdi):
    """Tekil müşteri tahmini için SHAP etki değerlerini hesaplar."""
    if shap is None or modelleyici.en_iyi_olcekli_mi:
        return None
    try:
        explainer = shap.TreeExplainer(modelleyici.en_iyi_model)
        degerler = explainer.shap_values(girdi)
        if isinstance(degerler, list):
            vektor = np.asarray(degerler[-1])[0]
        else:
            dizi = np.asarray(degerler)
            vektor = dizi[0, :, 1] if dizi.ndim == 3 else dizi[0]
        return pd.Series(vektor, index=girdi.columns)
    except Exception:
        return None


def profil_uygula(profil_verisi, profil_etiketi):
    """Hızlı test profili seçildiğinde tüm sol panel alanlarını anında günceller."""
    for anahtar, deger in profil_verisi.items():
        st.session_state[f"form_{anahtar}"] = deger
    st.session_state["aktif_profil"] = profil_etiketi


def ozel_giris_isaretle():
    st.session_state["aktif_profil"] = "Özel Müşteri Girişi"


if not MODEL_YOLU.exists():
    st.error("Eğitilmiş model (en_iyi_model.pkl) bulunamadı. Önce terminalde 'py main.py' çalıştırın.")
    st.stop()

modelleyici, ek_bilgiler = modeli_getir()
profiller = kalibreli_profilleri_hazirla(modelleyici)

# Açılışta varsayılan olarak Düşük Riskli Müşteri yüklenir
if "form_yas" not in st.session_state:
    profil_uygula(profiller["dusuk"], "Düşük Riskli Müşteri")

if "toplu_df" not in st.session_state:
    st.session_state["toplu_df"] = None
if "toplu_kaynak_adi" not in st.session_state:
    st.session_state["toplu_kaynak_adi"] = ""

# ======================== SOL PANEL (MÜŞTERİ & EŞİK GİRDİLERİ) ========================
st.sidebar.title("Müşteri & Karar Paneli")

esik_yuzde = st.sidebar.slider(
    "Banka Risk Eşiği (%)",
    min_value=10,
    max_value=90,
    value=50,
    help="Hesaplanan temerrüt olasılığı bu değerin üzerindeyse başvuru reddedilir.",
)
esik = esik_yuzde / 100.0

st.sidebar.markdown("---")
st.sidebar.subheader("Hızlı Test Profilleri")
st.sidebar.button(
    "Düşük Riskli Müşteri",
    width="stretch",
    on_click=profil_uygula,
    args=(profiller["dusuk"], "Düşük Riskli Müşteri"),
)
st.sidebar.button(
    "Sınırda Müşteri (~%50)",
    width="stretch",
    on_click=profil_uygula,
    args=(profiller["sinir"], "Sınırda Müşteri (~%50)"),
)
st.sidebar.button(
    "Yüksek Riskli Müşteri",
    width="stretch",
    on_click=profil_uygula,
    args=(profiller["yuksek"], "Yüksek Riskli Müşteri"),
)
st.sidebar.caption(f"Seçili profil: {st.session_state.get('aktif_profil', 'Özel Müşteri Girişi')}")

st.sidebar.markdown("---")
st.sidebar.subheader("Tekil Müşteri Bilgileri")

yas = st.sidebar.slider("Yaş", min_value=18, max_value=100, step=1, key="form_yas", on_change=ozel_giris_isaretle)
gelir = st.sidebar.number_input("Yıllık Gelir ($)", min_value=1000, max_value=10000000, step=1000, key="form_gelir", on_change=ozel_giris_isaretle)
calisma = st.sidebar.slider("Çalışma Süresi (Yıl)", min_value=0.0, max_value=40.0, step=0.5, key="form_calisma", on_change=ozel_giris_isaretle)
ev_etiket = st.sidebar.selectbox("Ev Sahipliği", list(EV_SECENEKLERI.keys()), key="form_ev", on_change=ozel_giris_isaretle)
amac_etiket = st.sidebar.selectbox("Kredi Amacı", list(AMAC_SECENEKLERI.keys()), key="form_amac", on_change=ozel_giris_isaretle)
tutar = st.sidebar.number_input("Talep Edilen Kredi ($)", min_value=500, max_value=1000000, step=500, key="form_tutar", on_change=ozel_giris_isaretle)
faiz = st.sidebar.slider("Faiz Oranı (%)", min_value=4.0, max_value=25.0, step=0.1, key="form_faiz", on_change=ozel_giris_isaretle)
kredi_notu = st.sidebar.selectbox("Kredi Notu", ["A", "B", "C", "D", "E", "F", "G"], key="form_not", on_change=ozel_giris_isaretle)
gecmis = st.sidebar.slider("Kredi Geçmişi (Yıl)", min_value=0, max_value=30, step=1, key="form_gecmis", on_change=ozel_giris_isaretle)
temerrut_etiket = st.sidebar.selectbox("Geçmiş Temerrüt", list(TEMERRUT_SECENEKLERI.keys()), key="form_temerrut", on_change=ozel_giris_isaretle)

gelir_orani = round(tutar / gelir, 2) if gelir > 0 else 0.0

musteri = {
    "person_age": yas,
    "person_income": gelir,
    "person_emp_length": calisma,
    "person_home_ownership": EV_SECENEKLERI[ev_etiket],
    "loan_intent": AMAC_SECENEKLERI[amac_etiket],
    "loan_grade": kredi_notu,
    "loan_amnt": tutar,
    "loan_int_rate": faiz,
    "loan_percent_income": gelir_orani,
    "cb_person_cred_hist_length": gecmis,
    "cb_person_default_on_file": TEMERRUT_SECENEKLERI[temerrut_etiket],
}
girdi = tekil_girdi_hazirla(musteri, modelleyici.sutunlar)
olasiliklar, kararlar = modelleyici.karar_ver(girdi, esik=esik)
risk_orani = float(olasiliklar[0])
risk_yuzde = risk_orani * 100.0
yuksek_risk = risk_orani >= esik

# ======================== ANA BAŞLIK & YAN YANA 4 SEKME ========================
en_iyi_satir = modelleyici.sonuc_tablosu[
    modelleyici.sonuc_tablosu["Model"] == modelleyici.en_iyi_model_adi
].iloc[0]

st.title("Kredi Riski Tahmin ve Karar Destek Sistemi")
st.caption(
    f"Aktif Model: {modelleyici.en_iyi_model_adi}  |  "
    f"ROC-AUC: {modelleyici.en_iyi_auc:.4f}  |  "
    f"Doğruluk: %{en_iyi_satir['Accuracy'] * 100:.2f}  |  "
    f"Banka Eşiği: %{esik_yuzde}"
)

sekme1, sekme2, sekme3, sekme4 = st.tabs(
    [
        "Tekil Müşteri Analizi",
        "Karar Açıklaması (SHAP)",
        "Toplu Başvuru Analizi",
        "Model Karşılaştırması",
    ]
)

# ======================== SEKME 1: TEKİL MÜŞTERİ ANALİZİ ========================
with sekme1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temerrüt Riski", f"%{risk_yuzde:.1f}")
    c2.metric("Banka Karar Eşiği", f"%{esik_yuzde}")
    c3.metric("Kredi / Gelir Oranı", f"%{gelir_orani * 100:.1f}")
    c4.metric("Karar", "RET" if yuksek_risk else "ONAY")

    kart_sinifi = "karar-ret" if yuksek_risk else "karar-onay"
    fark = abs(risk_yuzde - esik_yuzde)
    aciklama = (
        f"Hesaplanan temerrüt olasılığı (%{risk_yuzde:.1f}), belirlenen banka eşiğinin (%{esik_yuzde}) "
        f"%{fark:.1f} puan üzerinde olduğu için kredi başvurusu RED olarak değerlendirildi."
        if yuksek_risk
        else f"Hesaplanan temerrüt olasılığı (%{risk_yuzde:.1f}), belirlenen banka eşiğinin (%{esik_yuzde}) "
        f"%{fark:.1f} puan altında olduğu için kredi başvurusu ONAY için uygun bulundu."
    )
    st.markdown(
        f'<div class="karar-karti {kart_sinifi}"><strong>{kararlar[0]}</strong><br>{aciklama}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(risk_cubugu_html(risk_yuzde, esik_yuzde), unsafe_allow_html=True)

    st.subheader("Başvuru Özeti")
    ozet_col1, ozet_col2 = st.columns(2, gap="large")

    with ozet_col1:
        kisisel_df = pd.DataFrame(
            {
                "Kişisel & Gelir Bilgisi": ["Yaş", "Yıllık Gelir", "Aylık Tahmini Gelir", "Çalışma Süresi", "Ev Sahipliği"],
                "Değer": [
                    f"{yas}",
                    f"${gelir:,}",
                    f"${gelir / 12:,.0f}",
                    f"{calisma:.1f} yıl",
                    ev_etiket,
                ],
            }
        )
        st.dataframe(kisisel_df, width="stretch", hide_index=True)

    with ozet_col2:
        kredi_df = pd.DataFrame(
            {
                "Kredi & Geçmiş Bilgisi": ["Talep Edilen Kredi", "Kredi Amacı", "Kredi Notu", "Faiz Oranı", "Kredi Geçmişi / Temerrüt"],
                "Değer": [
                    f"${tutar:,}",
                    amac_etiket,
                    kredi_notu,
                    f"%{faiz:.1f}",
                    f"{gecmis} yıl  |  {temerrut_etiket}",
                ],
            }
        )
        st.dataframe(kredi_df, width="stretch", hide_index=True)

# ======================== SEKME 2: KARAR AÇIKLAMASI (SHAP) ========================
with sekme2:
    k1, k2, k3 = st.columns(3)
    k1.metric("İncelenen Profil", st.session_state.get("aktif_profil", "Özel Müşteri Girişi"))
    k2.metric("Temerrüt Riski", f"%{risk_yuzde:.1f}")
    k3.metric("Model Kararı", kararlar[0])

    shap_serisi = shap_hesapla(modelleyici, girdi)

    if shap_serisi is not None:
        en_etkili = shap_serisi.reindex(shap_serisi.abs().sort_values(ascending=False).index).head(10)
        en_etkili_sirali = en_etkili.iloc[::-1]

        fig_s, ax_s = plt.subplots(figsize=(10, 4.6))
        koyu_tema_uygula(fig_s, ax_s)
        renkler = ["#ef4444" if v > 0 else "#22c55e" for v in en_etkili_sirali.values]
        etiketler = [sutun_turkcelestir(ad) for ad in en_etkili_sirali.index]

        ax_s.barh(etiketler, en_etkili_sirali.values, color=renkler, height=0.62)
        ax_s.axvline(0, color="#8B949E", linewidth=1, linestyle="--")
        ax_s.set_xlabel("SHAP Etki Değeri (Yeşil: Riski Azaltır  |  Kırmızı: Riski Artırır)")
        ax_s.set_title("Müşteri Kararını En Çok Etkileyen 10 Faktör", pad=10)
        ax_s.grid(axis="x", color="#30363D", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

        st.divider()
        artiranlar = shap_serisi[shap_serisi > 0].sort_values(ascending=False).head(4)
        azaltanlar = shap_serisi[shap_serisi < 0].sort_values(ascending=True).head(4)

        col_r, col_g = st.columns(2, gap="large")
        with col_r:
            st.subheader("Riski Artıran Başlıca Etkenler")
            if len(artiranlar) == 0:
                st.write("Riski belirgin şekilde artıran faktör bulunmadı.")
            else:
                for ad, val in artiranlar.items():
                    st.write(f"- **{sutun_turkcelestir(ad)}** (`+{val:.3f}`)")

        with col_g:
            st.subheader("Riski Azaltan Başlıca Etkenler")
            if len(azaltanlar) == 0:
                st.write("Riski belirgin şekilde azaltan faktör bulunmadı.")
            else:
                for ad, val in azaltanlar.items():
                    st.write(f"- **{sutun_turkcelestir(ad)}** (`{val:.3f}`)")
    else:
        st.warning("SHAP paketi kurulu değil. Terminalde 'py -m pip install shap' komutunu çalıştırıp sayfayı yenileyin.")

# ======================== SEKME 3: TOPLU BAŞVURU ANALİZİ ========================
with sekme3:
    st.subheader("Toplu Kredi Başvurusu Değerlendirme")
    st.caption("Kendi CSV başvuru listenizi yükleyip analiz başlatabilir veya hazır 20 kayıtlık örnek veriyle test edebilirsiniz.")

    u_col1, u_col2 = st.columns([1.4, 1.0], gap="large")

    with u_col1:
        yuklenen = st.file_uploader("Başvuru CSV Dosyası Yükleyin", type="csv")
        if yuklenen is not None:
            if st.button("Yüklenen Dosyayı Analiz Et", type="primary", width="stretch"):
                st.session_state["toplu_df"] = pd.read_csv(yuklenen)
                st.session_state["toplu_kaynak_adi"] = yuklenen.name

    with u_col2:
        st.write("Test ve Kontrol İşlemleri")
        if st.button("Örnek 20 Başvuru ile Test Et", width="stretch"):
            st.session_state["toplu_df"] = veri_yukle(ORNEK_VERI_YOLU)
            st.session_state["toplu_kaynak_adi"] = "data/ornek.csv"

        alt_b1, alt_b2 = st.columns(2)
        if ORNEK_VERI_YOLU.exists():
            alt_b1.download_button(
                "Örnek CSV İndir",
                data=ORNEK_VERI_YOLU.read_bytes(),
                file_name="ornek_basvurular.csv",
                mime="text/csv",
                width="stretch",
            )
        if alt_b2.button("Temizle", width="stretch"):
            st.session_state["toplu_df"] = None
            st.session_state["toplu_kaynak_adi"] = ""

    if st.session_state["toplu_df"] is None:
        st.markdown(
            """
            <div class="bos-alan">
                <strong>Henüz bir toplu analiz başlatılmadı.</strong><br>
                Soldan kendi CSV dosyanızı yükleyip <strong>Yüklenen Dosyayı Analiz Et</strong> butonuna basabilir
                veya sağdan <strong>Örnek 20 Başvuru ile Test Et</strong> seçeneğini kullanabilirsiniz.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        df_toplu = st.session_state["toplu_df"]
        X_toplu = toplu_veri_hazirla(
            df_toplu, modelleyici.sutunlar, ek_bilgiler["emp_medyan"], ek_bilgiler["int_medyan"]
        )
        olasiliklar_t, kararlar_t = modelleyici.karar_ver(X_toplu, esik=esik)

        sonuc_df = df_toplu.copy()
        sonuc_df["Risk (%)"] = (olasiliklar_t * 100).round(1)
        sonuc_df["Karar"] = kararlar_t

        onay_sayisi = int((olasiliklar_t < esik).sum())
        ret_sayisi = len(sonuc_df) - onay_sayisi

        st.divider()
        st.success(f"Analiz tamamlandı: {st.session_state['toplu_kaynak_adi']} ({len(sonuc_df)} başvuru)")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Toplam Başvuru", len(sonuc_df))
        c2.metric("Onaylanan", onay_sayisi)
        c3.metric("Reddedilen", ret_sayisi)
        c4.metric("Ortalama Risk", f"%{olasiliklar_t.mean() * 100:.1f}")

        g_col1, g_col2 = st.columns([1.8, 1.0])

        with g_col1:
            fig_hist, ax_hist = plt.subplots(figsize=(7, 3.4))
            koyu_tema_uygula(fig_hist, ax_hist)
            ax_hist.hist(olasiliklar_t * 100, bins=10, color="#3b82f6", edgecolor="#0E1117", alpha=0.88)
            ax_hist.axvline(esik_yuzde, color="#ef4444", linestyle="--", linewidth=2, label=f"Eşik (%{esik_yuzde})")
            ax_hist.set_xlabel("Temerrüt Riski (%)")
            ax_hist.set_ylabel("Başvuru Sayısı")
            ax_hist.set_title("Başvuruların Risk Dağılımı")
            ax_hist.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3")
            plt.tight_layout()
            st.pyplot(fig_hist)
            plt.close(fig_hist)

        with g_col2:
            fig_pie, ax_pie = plt.subplots(figsize=(4, 3.4))
            fig_pie.patch.set_facecolor("#0E1117")
            ax_pie.set_facecolor("#0E1117")
            ax_pie.pie(
                [onay_sayisi, ret_sayisi],
                labels=["Onay", "Ret"],
                colors=["#22c55e", "#ef4444"],
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"width": 0.45, "edgecolor": "#0E1117"},
                textprops={"color": "#E6EDF3", "fontsize": 10},
            )
            ax_pie.set_title("Onay / Ret Oranı", color="#FFFFFF")
            plt.tight_layout()
            st.pyplot(fig_pie)
            plt.close(fig_pie)

        filtre = st.radio("Tabloyu Filtrele", ["Tümü", "Sadece Onaylananlar", "Sadece Reddedilenler"], horizontal=True)
        if filtre == "Sadece Onaylananlar":
            gosterilecek = sonuc_df[sonuc_df["Karar"].str.contains("ONAY")]
        elif filtre == "Sadece Reddedilenler":
            gosterilecek = sonuc_df[sonuc_df["Karar"].str.contains("RET")]
        else:
            gosterilecek = sonuc_df

        st.dataframe(gosterilecek, width="stretch")

        csv_veri = gosterilecek.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Analiz Sonuçlarını CSV Olarak İndir",
            data=csv_veri,
            file_name="kredi_risk_analiz_sonuclari.csv",
            mime="text/csv",
        )

# ======================== SEKME 4: MODEL KARŞILAŞTIRMASI ========================
with sekme4:
    st.subheader("5 Makine Öğrenmesi Modelinin Kıyaslaması")
    tablo = modelleyici.sonuc_tablosu
    st.dataframe(tablo, width="stretch", hide_index=True)

    fig_m, ax_m = plt.subplots(figsize=(10, 4.2))
    koyu_tema_uygula(fig_m, ax_m)

    x = np.arange(len(tablo))
    genislik = 0.25
    b_acc = ax_m.bar(x - genislik, tablo["Accuracy"], width=genislik, label="Accuracy", color="#38bdf8")
    b_f1 = ax_m.bar(x, tablo["F1-Score"], width=genislik, label="F1-Score", color="#f59e0b")
    b_auc = ax_m.bar(x + genislik, tablo["ROC-AUC"], width=genislik, label="ROC-AUC", color="#22c55e")

    for grup in (b_acc, b_f1, b_auc):
        for cubuk in grup:
            yukseklik = cubuk.get_height()
            ax_m.text(
                cubuk.get_x() + cubuk.get_width() / 2.0,
                yukseklik + 0.015,
                f"{yukseklik:.2f}",
                ha="center",
                va="bottom",
                color="#cbd5e1",
                fontsize=7.8,
            )

    ax_m.set_xticks(x)
    ax_m.set_xticklabels(tablo["Model"], rotation=10, ha="right")
    ax_m.set_ylim(0, 1.12)
    ax_m.set_ylabel("Skor (0 - 1)")
    ax_m.set_title("Modellerin Accuracy, F1-Score ve ROC-AUC Karşılaştırması")
    ax_m.grid(axis="y", color="#30363D", linestyle=":", alpha=0.5)
    ax_m.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3", loc="lower right")
    plt.tight_layout()
    st.pyplot(fig_m)
    plt.close(fig_m)

    st.divider()
    alt1, alt2 = st.columns(2, gap="large")

    with alt1:
        st.subheader("Karmaşıklık Matrisi (Confusion Matrix)")
        if modelleyici.en_iyi_cm is not None:
            cm = modelleyici.en_iyi_cm
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4.2))
            koyu_tema_uygula(fig_cm, ax_cm)
            ax_cm.imshow(cm, cmap="Blues")
            ax_cm.set_xticks([0, 1])
            ax_cm.set_yticks([0, 1])
            ax_cm.set_xticklabels(["Tahmin: Öder (0)", "Tahmin: Batık (1)"])
            ax_cm.set_yticklabels(["Gerçek: Öder (0)", "Gerçek: Batık (1)"])
            ax_cm.set_title(f"{modelleyici.en_iyi_model_adi} Test Matrisi")

            esik_renk = cm.max() / 2.0
            for i in range(2):
                for j in range(2):
                    yazi_rengi = "#0E1117" if cm[i, j] > esik_renk else "#FFFFFF"
                    ax_cm.text(
                        j,
                        i,
                        f"{cm[i, j]:,}",
                        ha="center",
                        va="center",
                        color=yazi_rengi,
                        fontsize=13,
                        fontweight="bold",
                    )
            plt.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

    with alt2:
        st.subheader("Genel Özellik Önem Sıralaması (Top 10)")
        if hasattr(modelleyici.en_iyi_model, "feature_importances_"):
            onem = pd.Series(modelleyici.en_iyi_model.feature_importances_, index=modelleyici.sutunlar)
            top10 = onem.sort_values(ascending=False).head(10).iloc[::-1]

            fig_imp, ax_imp = plt.subplots(figsize=(6, 4.2))
            koyu_tema_uygula(fig_imp, ax_imp)
            ax_imp.barh([sutun_turkcelestir(ad) for ad in top10.index], top10.values, color="#6366f1", height=0.62)
            ax_imp.set_xlabel("Önem Ağırlığı")
            ax_imp.set_title("Modelin En Çok Dikkate Aldığı 10 Değişken")
            ax_imp.grid(axis="x", color="#30363D", linestyle=":", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)