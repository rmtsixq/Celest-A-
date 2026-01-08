# Celest-A API Deployment Guide

Bu rehber, Celest-A Exoplanet Classification API'sini public sunucuya deploy etmek için adım adım talimatlar içerir.

## 🚀 Hızlı Deploy Seçenekleri

### 1. Render.com (Önerilen - Ücretsiz)

**Avantajlar:**
- ✅ Ücretsiz tier mevcut
- ✅ Kolay setup
- ✅ GitHub entegrasyonu
- ✅ Otomatik deploy
- ✅ HTTPS otomatik

**Adımlar:**

1. **GitHub'a Push Yapın:**
   ```bash
   git add .
   git commit -m "API deployment ready"
   git push origin main
   ```

2. **Render.com'a Giriş Yapın:**
   - https://render.com adresine gidin
   - GitHub hesabınızla giriş yapın

3. **Yeni Web Service Oluşturun:**
   - Dashboard'da "New +" butonuna tıklayın
   - "Web Service" seçin
   - GitHub repository'nizi seçin

4. **Ayarları Yapın:**
   - **Name:** `celest-a-api` (veya istediğiniz isim)
   - **Environment:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn api.index:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
   - **Plan:** Free (veya istediğiniz plan)

5. **Environment Variables (Opsiyonel):**
   - `PORT`: Render otomatik ayarlar (gerekmez)
   - `PYTHON_VERSION`: `3.11.0` (opsiyonel)

6. **Deploy:**
   - "Create Web Service" butonuna tıklayın
   - İlk deploy 5-10 dakika sürebilir (modeller yüklenirken)

7. **URL:**
   - Deploy tamamlandıktan sonra: `https://celest-a-api.onrender.com` (veya verilen URL)

---

### 2. Railway.app (Alternatif - Ücretsiz)

**Avantajlar:**
- ✅ Ücretsiz tier ($5 kredi/ay)
- ✅ Çok hızlı deploy
- ✅ Kolay setup

**Adımlar:**

1. **GitHub'a Push Yapın** (yukarıdaki gibi)

2. **Railway.app'a Giriş:**
   - https://railway.app adresine gidin
   - GitHub hesabınızla giriş yapın

3. **Yeni Project:**
   - "New Project" → "Deploy from GitHub repo"
   - Repository'nizi seçin

4. **Otomatik Deploy:**
   - Railway `railway.json` dosyasını otomatik algılar
   - Deploy otomatik başlar

5. **URL:**
   - Deploy tamamlandıktan sonra verilen URL'i kullanın

---

### 3. Fly.io (Alternatif)

**Adımlar:**

1. **Fly.io CLI Kurulumu:**
   ```bash
   # Windows
   powershell -Command "iwr https://fly.io/install.ps1 -useb | iex"
   ```

2. **Login:**
   ```bash
   fly auth login
   ```

3. **Deploy:**
   ```bash
   fly launch
   ```

---

## 📋 Deploy Öncesi Kontrol Listesi

- [x] `requirements.txt` güncel
- [x] `Procfile` oluşturuldu
- [x] `render.yaml` oluşturuldu (Render için)
- [x] `railway.json` oluşturuldu (Railway için)
- [x] `runtime.txt` mevcut
- [x] Model dosyaları repository'de (`models/` klasörü)
- [x] Preprocessor artifacts mevcut (`artifacts/` klasörü)
- [x] API port'u environment variable'dan alıyor

## ⚠️ Önemli Notlar

### Model Dosyaları Boyutu

Model dosyaları büyük olabilir. Eğer GitHub'a push ederken sorun yaşarsanız:

1. **Git LFS Kullanın:**
   ```bash
   git lfs install
   git lfs track "*.cbm"
   git lfs track "*.pkl"
   git add .gitattributes
   git commit -m "Add Git LFS tracking"
   ```

2. **Veya Model Dosyalarını Cloud Storage'a Yükleyin:**
   - AWS S3, Google Cloud Storage, veya benzeri
   - API'de model dosyalarını runtime'da indirin

### Memory Limitleri

Ücretsiz tier'lerde memory limiti olabilir:
- **Render Free:** 512 MB RAM
- **Railway Free:** 512 MB RAM

Eğer modeller çok büyükse:
- Model dosyalarını optimize edin
- Daha küçük model kullanın
- Paid plan'a geçin

### Cold Start

Ücretsiz tier'lerde "cold start" olabilir:
- İlk istek 30-60 saniye sürebilir (modeller yüklenirken)
- Sonraki istekler hızlı olur
- Paid plan'larda bu sorun yok

## 🧪 Deploy Sonrası Test

Deploy tamamlandıktan sonra:

```bash
# Health check
curl https://your-api-url.onrender.com/api/health

# Test script (URL'yi güncelleyin)
python api/test_api.py
```

`test_api.py` dosyasını güncelleyin:
```python
API_BASE_URL = "https://your-api-url.onrender.com"  # URL'nizi buraya yazın
```

## 📝 API Kullanımı

Deploy edildikten sonra:

```python
import requests

# API URL'inizi buraya yazın
API_URL = "https://your-api-url.onrender.com"

# Health check
response = requests.get(f"{API_URL}/api/health")
print(response.json())

# Prediction
data = {
    "Orbital Period": 10.5,
    "Transit Duration": 2.3,
    "Transit Depth": 500.0,
    "Planet Radius": 2.5,
    "Star Eff. Temp": 5500.0,
    "Stellar log": 4.5,
    "Star Radius": 1.0
}

response = requests.post(f"{API_URL}/api/predict", json=data)
print(response.json())
```

## 🔧 Troubleshooting

### Deploy Başarısız Olursa

1. **Logları Kontrol Edin:**
   - Render/Railway dashboard'da logs sekmesine bakın
   - Hata mesajlarını okuyun

2. **Yaygın Hatalar:**
   - Model dosyaları bulunamıyor → Dosyaları kontrol edin
   - Memory limit aşıldı → Daha küçük model kullanın
   - Port hatası → `$PORT` environment variable kontrol edin
   - Import hatası → `requirements.txt` kontrol edin

3. **Manuel Test:**
   ```bash
   # Local'de test edin
   python api/index.py
   ```

### Model Yükleme Hatası

Eğer modeller yüklenemiyorsa:
- Model dosya yollarını kontrol edin
- `load_models()` fonksiyonunda fallback mekanizması var
- Logları kontrol edin hangi model yüklendiğini görmek için

## 🎯 Önerilen Platform

**Render.com** önerilir çünkü:
- En kolay setup
- Ücretsiz tier güvenilir
- GitHub entegrasyonu mükemmel
- Otomatik HTTPS
- İyi dokümantasyon

## 📞 Destek

Sorun yaşarsanız:
1. Platform'un dokümantasyonuna bakın
2. Logları kontrol edin
3. GitHub Issues'da sorun açın

---

**Başarılar! 🚀**

