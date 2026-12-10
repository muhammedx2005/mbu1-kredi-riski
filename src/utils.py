"""Yardımcı fonksiyonlar: zamanlayıcı, güvenli kullanıcı girişi ve ekran biçimlendirme."""

import time
from functools import wraps


def zamanlayici(fonksiyon):
    """Çalıştırılan fonksiyonun süresini saniye cinsinden ölçer ve yazdırır."""
    @wraps(fonksiyon)
    def sarmalayici(*args, **kwargs):
        baslangic = time.perf_counter()
        sonuc = fonksiyon(*args, **kwargs)
        sure = time.perf_counter() - baslangic
        print(f"[Zamanlayıcı] '{fonksiyon.__name__}' işlemi {sure:.2f} saniyede tamamlandı.")
        return sonuc
    return sarmalayici


def sayi_al(mesaj, minimum=None, maksimum=None, ondalikli=False):
    """Kullanıcıdan belirli aralıkta güvenli sayısal girdi alır."""
    while True:
        girdi = input(mesaj).strip().replace(",", ".")
        try:
            deger = float(girdi) if ondalikli else int(girdi)
        except ValueError:
            print("Hata: Lütfen geçerli bir sayı girin.")
            continue

        if minimum is not None and deger < minimum:
            print(f"Hata: Değer en az {minimum} olmalıdır.")
            continue
        if maksimum is not None and deger > maksimum:
            print(f"Hata: Değer en fazla {maksimum} olmalıdır.")
            continue
        return deger


def secim_al(mesaj, secenekler):
    """Kullanıcıdan geçerli kategorik seçeneklerden birini alır."""
    secenekler_metni = "/".join(secenekler)
    while True:
        girdi = input(f"{mesaj} ({secenekler_metni}): ").strip().upper()
        if girdi in secenekler:
            return girdi
        print(f"Hata: Geçersiz seçim. Lütfen şunlardan birini yazın: {secenekler_metni}")


def bolum_basligi(metin):
    """Terminal çıktısını düzenli ayırmak için başlık yazdırır."""
    cizgi = "=" * 60
    print(f"\n{cizgi}\n{metin}\n{cizgi}")