# Yerel Ölçüm (Faz 1 prototipi)

Ön ve yan fotoğraftan vücut çevre ölçümlerini **tamamen bilgisayarınızda**, internete veri göndermeden hesaplayan araştırma prototipi.

> ⚠️ **Araştırma prototipi.** Ölçümler valide edilmemiştir; klinik karar için kullanılmamalıdır. Araştırmada sonuç ölçütü olarak kullanmadan önce mezura/DXA'ya karşı validasyon (Faz 4) gereklidir.

## Ne ölçer?

| Ölçüm | Yöntem |
|---|---|
| Boyun, bel, kalça çevresi | Ön görüntüden genişlik + yan görüntüden derinlik → elips çevresi (Ramanujan) |
| Uyluk, baldır çevresi (sağ/sol) | Aynı yöntem, uzuv eksenine dik genişlik |
| Üst kol çevresi (sağ/sol) | Yalnızca ön görüntü, dairesel kesit varsayımı |
| VKİ, bel/kalça, bel/boy oranı | Standart formüller |
| Vücut yağ % (**tahmin**) | RFM (Woolcott & Bergman, *Sci Rep* 2018; [doi:10.1038/s41598-018-29362-1](https://doi.org/10.1038/s41598-018-29362-1)) ve US Navy çevre denklemi (Hodgdon & Beckett, NHRC Rapor 84-11, 1984) |

Piksel→cm ölçeği girilen boydan hesaplanır; boyu **stadiometre ile** ölçün.

## Kurulum (Mac, Apple Silicon)

Terminal'de, bir kez:

```bash
git clone https://github.com/mdsedrik/yerel-olcum.git ~/yerel-olcum
cd ~/yerel-olcum
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/model_indir.sh
```

Kurulumdan sonra internet gerekmez.

## Kullanım

```bash
cd ~/yerel-olcum
source .venv/bin/activate
python -m yerelolcum --on on.jpg --yan yan.jpg --boy 172 --kilo 81 --cinsiyet K --hasta H001
```

- `--hasta`: Yalnızca **kod** (ör. H001). Ad, TC kimlik no vb. yazmayın; kod–kimlik listesini ayrı ve şifreli tutun.
- `--tarih`: Vizit tarihi (varsayılan: bugün).
- Çıktılar `veri/` klasörüne yazılır:
  - `veri/olcumler.csv`: tüm vizitler (zaman serisi / SPSS-R için)
  - `veri/<hasta>/<tarih>/sonuc.json`: ayrıntılı sonuç, uyarılar
  - `kontrol_on.png`, `kontrol_yan.png`: ölçüm seviyelerinin çizildiği kontrol görselleri — **her ölçümde göz ile kontrol edin**.

Fotoğraf uygun değilse program ölçümü **geçersiz** sayar ve nedenini yazar. Teknik günlük satırlarını görmek için komutun başına `YERELOLCUM_AYRINTI=1` ekleyin.

## Çekim kuralları (tekrarlanabilirlik için kritik)

1. Telefon dikey, göbek hizasında, sabit (tripod ideal); kişiye ~2,5–3 m mesafe.
2. Düz, sade, vücuttan farklı renkte arka plan; iyi ve eşit ışık.
3. Dar ve ince kıyafet (tayt + atlet); bol giysi, kemer, ayakkabı yok; uzun saç toplanmış.
4. **Ön:** Yüz kameraya, ayaklar omuz genişliğinde açık (**uyluklar birbirine değmemeli**), kollar gövdeden ~30° açık (A-duruşu), kollar gövdeye **değmemeli**.
5. **Yan:** Tam profil (sağ yan), ayaklar birleşik ve dizler düz, **kollar öne doğru omuz hizasında uzatılmış** (aşağıdaki kollar bel/kalça derinliğini bozar).
6. Baştan ayağa tüm vücut kadrajda, üstte ve altta boşluk olmalı; karede başka kişi olmamalı.
7. Normal soluk verme sonunda çekim.

## Veri güvenliği

- Program ağ bağlantısı kurmaz; fotoğraflar Mac'ten çıkmaz.
- Mac'te **FileVault** açık olmalı (Sistem Ayarları → Gizlilik ve Güvenlik).
- `.gitignore` fotoğraf, CSV ve `veri/` klasörünü depodan dışlar; **hasta verisini asla GitHub'a yüklemeyin**.
- Yerel işleme yurt dışı aktarımını ortadan kaldırır, ancak KVKK md. 6 açık rıza ve etik kurul yükümlülükleri sürer.

## Kalibrasyon

Validasyon sonrası her ölçüm için doğrusal düzeltme (`düzeltilmiş = a + b × ham`) `kalibrasyon.json` dosyasına yazılır (örnek: `kalibrasyon.ornek.json`). Ölçüm seviyesi oranları `yerelolcum/measure.py` içindeki `LEVELS` sözlüğündedir.

## Bilinen sınırlar

- Torso kesiti gerçekte elips değildir; ham değerlerde sistematik sapma beklenir → kalibrasyon gerekir.
- Bel seviyesi iskelet noktalarından **yaklaşık** belirlenir (alt kosta–iliak krest ortası yaklaşımı).
- Boyun, omuz–ağız arasındaki en dar seviyede ölçülür; uzun saç veya yaka sonucu bozar.
- Uylukları birbirine değen kişilerde (ör. yüksek VKİ) uyluk/baldır ölçülemez; program bunu uyarı olarak bildirir.
- Uzun saç boyun ölçümünü, bol kıyafet tüm ölçümleri bozar.
- Yağ yüzdesi denklemleri mezura ölçümleri için geliştirilmiştir; fotoğraf ölçümleriyle geçerliliği bilinmemektedir. US Navy denklem katsayıları orijinal rapordan teyit edilmelidir.
- Gerçek fotoğraflarla henüz test edilmemiştir; testler ölçüleri bilinen yapay silüetlerle yapılmıştır (`pytest`).

## Yol haritası

- [x] **Faz 1:** Komut satırı ölçüm aracı, kalite kontrol, CSV/JSON çıktı
- [ ] **Faz 2:** Tarayıcı arayüzü (localhost), hasta veritabanı, zaman serisi grafikleri
- [ ] **Faz 3:** Ev çekimi akışı, 3D vücut modeli (SMPL-X; akademik lisans) ve görüntüleyici, anonim dışa aktarım
- [ ] **Faz 4:** Validasyon modülü (Bland–Altman, ICC, LSC) ve kalibrasyon

## Testler

```bash
source .venv/bin/activate
python -m pytest -q
```
