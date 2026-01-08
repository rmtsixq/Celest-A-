# 🚀 Hızlı Deploy - Render.com

## 1. GitHub'a Push

```bash
git add .
git commit -m "API deployment ready"
git push origin main
```

## 2. Render.com'a Git

1. https://render.com → Sign in with GitHub
2. "New +" → "Web Service"
3. Repository seç
4. Ayarlar:
   - **Name:** `celest-a-api`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn api.index:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
   - **Plan:** Free
5. "Create Web Service"

## 3. Bekle (5-10 dakika)

İlk deploy sırasında modeller yüklenecek.

## 4. Test Et

```bash
# URL'yi değiştir
curl https://celest-a-api.onrender.com/api/health
```

## ✅ Hazır!

API artık public'te: `https://your-app-name.onrender.com`

---

**Detaylı rehber için:** `DEPLOY.md` dosyasına bakın.


