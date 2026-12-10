"""Veri yükleme, temizleme ve dönüştürme fonksiyonları için pytest birim testleri."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.veri import (
    aykiri_deger_temizle,
    eksik_verileri_doldur,
    ozellikleri_hazirla,
    tekil_girdi_hazirla,
    toplu_veri_hazirla,
    veri_yukle,
)


def test_aykiri_deger_temizle():
    df = pd.DataFrame(
        {
            "person_age": [25, 144, 30, 40],
            "person_emp_length": [3.0, 5.0, 123.0, np.nan],
        }
    )
    temiz = aykiri_deger_temizle(df)
    assert len(temiz) == 2
    assert list(temiz["person_age"]) == [25, 40]


def test_eksik_verileri_doldur():
    df = pd.DataFrame(
        {
            "person_emp_length": [2.0, 4.0, np.nan, 6.0],
            "loan_int_rate": [10.0, np.nan, 12.0, 14.0],
        }
    )
    temiz, emp_medyan, int_medyan = eksik_verileri_doldur(df)
    assert emp_medyan == 4.0
    assert int_medyan == 12.0
    assert temiz.isna().sum().sum() == 0


def test_ozellikleri_hazirla():
    df = pd.DataFrame(
        {
            "person_age": [25, 35],
            "person_home_ownership": ["RENT", "OWN"],
            "loan_status": [0, 1],
        }
    )
    X, y = ozellikleri_hazirla(df)
    assert "loan_status" not in X.columns
    assert len(y) == 2
    assert all(pd.api.types.is_numeric_dtype(X[sutun]) for sutun in X.columns)


def test_tekil_girdi_hazirla():
    sutunlar = ["person_age", "person_income", "person_home_ownership_RENT", "loan_grade_B"]
    musteri = {
        "person_age": 28,
        "person_income": 55000,
        "person_home_ownership": "RENT",
        "loan_grade": "A",
    }
    girdi = tekil_girdi_hazirla(musteri, sutunlar)
    assert list(girdi.columns) == sutunlar
    assert girdi.loc[0, "person_home_ownership_RENT"] == 1
    assert girdi.loc[0, "loan_grade_B"] == 0


def test_toplu_veri_hazirla_sutun_hizalama():
    sutunlar = ["person_age", "person_emp_length", "loan_int_rate", "loan_grade_B", "loan_grade_G"]
    df = pd.DataFrame(
        {
            "person_age": [24, 32],
            "person_emp_length": [np.nan, 5.0],
            "loan_int_rate": [11.5, np.nan],
            "loan_grade": ["B", "B"],
        }
    )
    X_toplu = toplu_veri_hazirla(df, sutunlar, emp_medyan=4.0, int_medyan=11.0)
    assert list(X_toplu.columns) == sutunlar
    assert (X_toplu["loan_grade_G"] == 0).all()
    assert X_toplu.isna().sum().sum() == 0


def test_ornek_csv_okunabiliyor():
    df = veri_yukle("data/ornek.csv")
    assert len(df) == 20