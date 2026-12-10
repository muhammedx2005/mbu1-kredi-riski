"""Makine öğrenmesi modellerini eğiten, kıyaslayan ve tahmin üreten sınıf."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.utils import zamanlayici


class KrediRiskModelleyici:
    """5 farklı sınıflandırma algoritmasını eğitir, kıyaslar ve en iyisiyle tahmin yapar."""

    def __init__(self, rastgele_durum=42):
        self.rastgele_durum = rastgele_durum
        self.scaler = StandardScaler()
        self.en_iyi_model = None
        self.en_iyi_model_adi = ""
        self.en_iyi_olcekli_mi = False
        self.en_iyi_auc = 0.0
        self.en_iyi_cm = None
        self.sonuc_tablosu = None
        self.sutunlar = []

    def _modelleri_olustur(self, denge_orani):
        return {
            "Logistic Regression": (
                LogisticRegression(max_iter=1000, random_state=self.rastgele_durum),
                True,
            ),
            "Random Forest": (
                RandomForestClassifier(n_estimators=100, random_state=self.rastgele_durum),
                False,
            ),
            "XGBoost": (
                XGBClassifier(eval_metric="logloss", random_state=self.rastgele_durum),
                False,
            ),
            "XGBoost (Dengesiz Veri Ayarlı)": (
                XGBClassifier(
                    eval_metric="logloss",
                    scale_pos_weight=denge_orani,
                    random_state=self.rastgele_durum,
                ),
                False,
            ),
            "Neural Network (MLP)": (
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=300,
                    random_state=self.rastgele_durum,
                ),
                True,
            ),
        }

    @zamanlayici
    def egit_ve_karsilastir(self, X_train, X_test, y_train, y_test):
        """Tüm modelleri eğitir, metrikleri hesaplar ve en yüksek ROC-AUC'lu modeli seçer."""
        self.sutunlar = list(X_train.columns)
        denge_orani = float((y_train == 0).sum() / (y_train == 1).sum())

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        modeller = self._modelleri_olustur(denge_orani)
        sonuclar = []

        for ad, (model, olcekli_mi) in modeller.items():
            if olcekli_mi:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_prob = model.predict_proba(X_test_scaled)[:, 1]
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]

            auc = roc_auc_score(y_test, y_prob)
            sonuclar.append(
                {
                    "Model": ad,
                    "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                    "Precision": round(precision_score(y_test, y_pred), 4),
                    "Recall": round(recall_score(y_test, y_pred), 4),
                    "F1-Score": round(f1_score(y_test, y_pred), 4),
                    "ROC-AUC": round(auc, 4),
                }
            )

            if auc > self.en_iyi_auc:
                self.en_iyi_auc = auc
                self.en_iyi_model = model
                self.en_iyi_model_adi = ad
                self.en_iyi_olcekli_mi = olcekli_mi
                self.en_iyi_cm = confusion_matrix(y_test, y_pred)

        self.sonuc_tablosu = pd.DataFrame(sonuclar)
        return self.sonuc_tablosu

    def olasilik_tahmin_et(self, X_girdi):
        """Seçilen en iyi model ile temerrüt olasılıklarını (0-1 arası) döndürür."""
        if self.en_iyi_model is None:
            raise ValueError("Önce model eğitilmeli veya yüklenmelidir.")
        veri = self.scaler.transform(X_girdi) if self.en_iyi_olcekli_mi else X_girdi
        return self.en_iyi_model.predict_proba(veri)[:, 1]

    def karar_ver(self, X_girdi, esik=0.50):
        """Olasılıkları verilen banka risk eşiğine göre Onay/Ret kararına çevirir."""
        olasiliklar = self.olasilik_tahmin_et(X_girdi)
        kararlar = np.where(olasiliklar >= esik, "YÜKSEK RİSKLİ (RET)", "DÜŞÜK RİSKLİ (ONAY)")
        return olasiliklar, kararlar

    def kaydet(self, dosya_yolu, ek_bilgiler=None):
        """Modeli ve yardımcı bilgileri joblib ile tek pakette diske kaydeder."""
        paket = {
            "model": self.en_iyi_model,
            "model_adi": self.en_iyi_model_adi,
            "olcekli_mi": self.en_iyi_olcekli_mi,
            "auc": self.en_iyi_auc,
            "cm": self.en_iyi_cm,
            "scaler": self.scaler if self.en_iyi_olcekli_mi else None,
            "sonuc_tablosu": self.sonuc_tablosu,
            "sutunlar": self.sutunlar,
            "ek_bilgiler": ek_bilgiler or {},
        }
        joblib.dump(paket, dosya_yolu)

    @classmethod
    def yukle(cls, dosya_yolu):
        """Kaydedilmiş model paketini diskten geri yükler."""
        paket = joblib.load(dosya_yolu)
        nesne = cls()
        nesne.en_iyi_model = paket["model"]
        nesne.en_iyi_model_adi = paket["model_adi"]
        nesne.en_iyi_olcekli_mi = paket["olcekli_mi"]
        nesne.en_iyi_auc = paket["auc"]
        nesne.en_iyi_cm = paket["cm"]
        nesne.scaler = paket["scaler"]
        nesne.sonuc_tablosu = paket["sonuc_tablosu"]
        nesne.sutunlar = paket["sutunlar"]
        return nesne, paket.get("ek_bilgiler", {})