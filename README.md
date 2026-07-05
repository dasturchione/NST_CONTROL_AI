# OCRAI — Water Meter Reading AI Service

Telefon orqali olingan suv hisoblagichi rasmidan ko'rsatkichni AI bilan o'qib,
JSON qaytaruvchi FastAPI mikroservis. AdonisJS backend HTTP orqali chaqiradi.

```json
POST /api/v1/vision/read-meter  →  { "meterFound": true, "reading": "001234.56", "confidence": 0.98, "status": "ok" }
```

To'liq texnik hujjat: **[DOCS.md](DOCS.md)**.

---

## Tez ishga tushirish (Docker — tavsiya etilgan)

```bash
git clone <repo-url> ocrai && cd ocrai
# (ixtiyoriy) trenirovka qilingan modelni joylang:
#   models/weights/meter_yolo.pt
docker compose up -d --build
curl http://localhost:8000/api/v1/vision/health
```

Model hali yo'q bo'lsa konteyner baribir ishlaydi; `/read-meter` `503` JSON
qaytaradi. OCR-only sinash uchun `.env.docker` da `DETECTOR_BACKEND=passthrough`.

## Server'ga deploy (GitHub → server)

**Bir martalik sozlash (serverda):**
```bash
git clone <repo-url> ocrai && cd ocrai
mkdir -p models/weights
cp /path/to/meter_yolo.pt models/weights/     # model faylini joylang
# kerak bo'lsa .env.docker ni tahrirlang (masalan passthrough rejimi)
```

**Har safar yangilash:**
```bash
./deploy.sh          # git pull + docker compose up -d --build + healthcheck
```

`deploy.sh` kodni tortadi, image'ni qayta quradi, konteynerni yangilaydi va
sog'ligini tekshiradi. Model va yuklangan fayllar volume'da saqlanadi —
qayta build ularni o'chirmaydi.

## Lokal dev (Docker'siz)

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ml.txt
# Windows non-ASCII yo'l uchun -X utf8 SHART:
.venv\Scripts\python.exe -X utf8 -m uvicorn app.main:app --port 8000
```

Dev annotation/training dashboard: `.env` da `DEV_MODE=true` → `/api/v1/dev`.

---

## Nima git'ga tushadi / tushmaydi

| Git'da | Git'da EMAS (`.gitignore`) |
|---|---|
| Barcha kod, Docker fayllar, config namunalar | `.venv/`, `__pycache__/` |
| `.env.docker` (maxfiy ma'lumotsiz) | `.env` (lokal, maxfiy) |
| Dataset labellari, `data.yaml` | Model weights (`*.pt`, `*.onnx`) |
| `.env.example`, `.env.production.example` | `uploads/`, `logs/` mazmuni |

**Muhim:** Model weights (`meter_yolo.pt`) git'ga qo'yilmaydi (katta binary).
U serverda `models/weights/` ga qo'lda joylanadi va Docker volume orqali
konteynerga ulanadi.

## Loyiha holati

Batafsil: [DOCS.md → §7](DOCS.md). Qisqacha: pipeline, validatsiya, dev
dashboard, Docker — tayyor. Keyingi qadam: **dataset yig'ish + YOLO training**
(`scripts/train_yolo.py`), keyin `meter_yolo.pt` ni serverga joylash.
