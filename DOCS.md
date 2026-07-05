# OCRAI — Suv hisoblagichini AI bilan o'qish xizmati

Texnik qo'llanma. Bu hujjat loyihaga yangi qo'shilgan dasturchi uchun: **nima
qilingan**, **qanday ishlaydi**, **nima qilish kerak** va **qanday ishga
tushiriladi** — hammasini bir joyda beradi.

---

## 1. Loyiha haqida

**Maqsad:** Telefon orqali olingan suv hisoblagichi rasmidan ko'rsatkichni
avtomatik o'qib, quyidagi JSON'ni qaytarish:

```json
{ "meterFound": true, "reading": "001234.56", "confidence": 0.98 }
```

**O'rni:** Bu — mustaqil **Python FastAPI mikroservis**. Asosiy backend
(AdonisJS / Node.js) unga HTTP orqali rasm yuboradi va natijani oladi.

**Kelajakdagi modullar** (hali yo'q): Forecasting (Prophet), LLM (Ollama),
Image Validation, AI Analytics. Arxitektura shularni qo'shishga tayyor.

### To'liq pipeline (maqsad)

```
Mobile App → AdonisJS Backend → Python AI Service
                                      │
        ┌─────────────────────────────┘
        ▼
   OpenCV (load) → YOLO (detect display) → Crop → Preprocess
        → RapidOCR (read digits) → Business Validation → JSON
```

---

## 2. Texnologiyalar

| Qatlam | Texnologiya |
|---|---|
| Web framework | FastAPI + Uvicorn |
| Validatsiya / config | Pydantic v2, pydantic-settings |
| Computer Vision | OpenCV (opencv-python) |
| Detection | Ultralytics YOLO (torch, CPU build) |
| OCR | **RapidOCR** (onnxruntime) — PaddleOCR o'rniga (pastga qarang) |
| Logging | Loguru |

### ⚠️ Muhim muhit cheklovlari

1. **Python 3.14** ishlatilyapti. `paddlepaddle`/`paddleocr` uchun 3.14 da
   wheel **yo'q**. Shuning uchun OCR backend sifatida **RapidOCR**
   (`rapidocr-onnxruntime`) ishlatiladi — u xuddi shu PP-OCR modellarini
   `onnxruntime` da yuritadi, paddlepaddle'siz. `torch`+`ultralytics` esa
   3.14 da o'rnatiladi.
2. **Non-ASCII loyiha yo'li** (`.../Рабочий стол/OCRAI`). Buning oqibatida:
   - `cv2.imread` non-ASCII yo'lda ishlamaydi → kod `np.fromfile` +
     `cv2.imdecode` ishlatadi (`ImageLoader`).
   - Python'ni **`-X utf8`** (yoki `PYTHONUTF8=1`) bilan ishga tushirish
     **shart**, aks holda `__file__`/cwd buziladi va fayl I/O yiqiladi.
   - Test/ishga tushirishni **PowerShell** orqali qiling (Git Bash argv
     kodlashini buzadi).

---

## 3. Arxitektura

Clean Architecture. Qoida: **Router → Service → Module → Response**. Biznes
mantiq hech qachon router ichida yozilmaydi. Har modul bitta vazifa bajaradi.

### Papka tuzilmasi

```
app/
├── main.py                     # App factory + lifespan (modellar shu yerda yuklanadi)
├── api/v1/
│   ├── vision.py               # Public: POST /read-meter, GET /health
│   ├── annotation.py           # Dev-only dashboard (DEV_MODE=true bo'lsa)
│   └── dependencies.py         # DI: pipeline'ni configdan yig'ish (factory)
├── core/
│   ├── config.py               # Pydantic Settings (.env dan)
│   ├── exceptions.py           # AppError + global JSON handler'lar
│   └── logger.py               # Loguru sozlamasi
├── schemas/
│   ├── common.py               # ApiResponse (bir xil javob konverti)
│   ├── vision.py               # MeterReadingResult (asosiy kontrakt)
│   └── annotation.py           # Dev dashboard schema'lari
├── services/
│   ├── upload_service.py       # Xavfsiz fayl yuklash (validatsiya, limit)
│   ├── dataset_service.py      # Dataset yozish/o'qish (dev)
│   └── training_service.py     # YOLO training subprocess (dev)
├── vision/
│   ├── meter_reading_service.py# ORKESTRATOR: butun pipeline
│   ├── vision_service.py        # (eski, oddiy inspect)
│   ├── image/
│   │   ├── image_loader.py     # non-ASCII-safe rasm yuklash
│   │   └── image_info.py       # o'lcham/kanal metadata
│   ├── detection/
│   │   ├── base.py             # MeterDetector ABC + BoundingBox/Detection
│   │   ├── passthrough_detector.py # butun kadr (deteksiyasiz)
│   │   └── yolo_detector.py    # real YOLO
│   ├── preprocessing/
│   │   ├── base.py             # PreprocessStep + Pipeline
│   │   └── steps.py            # ToGrayscale, Denoise
│   ├── ocr/
│   │   ├── base.py             # OcrEngine ABC + OcrResult
│   │   ├── stub_ocr.py         # bo'sh (skelet test)
│   │   ├── rapid_ocr.py        # RapidOCR (asosiy)
│   │   └── paddle_ocr.py       # PaddleOCR (faqat Py 3.11/3.12)
│   └── validation/
│       └── reading_validator.py# OCR matnini ko'rsatkichga normallashtirish
└── web/
    └── dashboard.html          # Dev dashboard UI (bitta fayl)

scripts/
├── train_yolo.py               # YOLO training (→ models/weights/meter_yolo.pt)
└── annotate_helper.py          # piksel burchak → YOLO label + preview

datasets/meter/                 # YOLO dataset (data.yaml, images/, labels/)
models/weights/                 # meter_yolo.pt shu yerda bo'lishi kerak
```

### Asosiy dizayn printsipi — backend'ni almashtirish

Pipeline **interfeyslar** ortida qurilgan (`MeterDetector`, `OcrEngine`). Qaysi
implementatsiya ishlatilishi **`.env`** orqali tanlanadi. Real modelga o'tish
uchun **faqat bitta joy** — `dependencies.build_meter_reading_service()` —
configni o'qiydi, boshqa hech narsa o'zgarmaydi (Dependency Inversion).

| `.env` o'zgaruvchi | Qiymatlar | Ma'nosi |
|---|---|---|
| `DETECTOR_BACKEND` | `passthrough` \| `yolo` | detektor |
| `OCR_BACKEND` | `stub` \| `rapid` \| `paddle` | OCR dvigateli |
| `DEV_MODE` | `true` \| `false` | dev dashboard yoqilishi |

Uch tipik rejim:

```
passthrough + stub    → skelet test (AI yo'q)
passthrough + rapid   → OCR-only (butun rasmni o'qiydi, aniqligi past)
yolo + rapid          → to'liq production
```

---

## 4. Ma'lumot oqimi (read-meter)

```
POST /api/v1/vision/read-meter  (multipart: image)
  │
  ├─ UploadService.save()          # tur/hajm validatsiya, UUID nom
  │
  └─ MeterReadingService.read()    # threadpool'da (bloklovchi CV)
        ├─ ImageLoader.load()      # np.fromfile + imdecode
        ├─ detector.detect()       # BoundingBox yoki None
        │     └─ None bo'lsa → {meterFound:false, reading:null, confidence:0}
        ├─ _crop()                 # chegaralarni clamp qiladi
        ├─ preprocessing.run()     # grayscale + denoise
        ├─ ocr.read()              # matn + confidence
        ├─ validator.validate()    # "1 234,5" → "1234.5", pattern tekshiruvi
        └─ confidence = det × ocr
  │
  ▼
ApiResponse { success, message, data: {meterFound, reading, confidence} }
```

---

## 5. API endpointlari

### Public (`app/api/v1/vision.py`)

| Metod | Yo'l | Tavsif |
|---|---|---|
| POST | `/api/v1/vision/read-meter` | Rasm → ko'rsatkich JSON |
| GET | `/api/v1/vision/health` | Readiness: `model_ready`, backend'lar |

**read-meter javobi:**
```json
{ "success": true, "message": "Meter image processed successfully.",
  "data": { "meterFound": true, "reading": "001234.56", "confidence": 0.98, "status": "ok" } }
```

`reading` faqat `status == "ok"` bo'lganda to'ldiriladi. Boshqa holatlarda
`null` — tizim **taxmin qilmaydi**, rad etadi:

| `status` | Ma'nosi |
|---|---|
| `ok` | Ishonchli, tasdiqlangan ko'rsatkich |
| `no_meter` | Rasmda hisoblagich topilmadi |
| `low_quality` | Rasm juda xira (blur) |
| `unreadable` | Hisoblagich bor, lekin raqamlar o'qilmadi |
| `low_confidence` | Ko'rsatkich topildi, lekin ishonch chegaradan past |

Rad etish darvozalari (`MeterReadingService`): **A** rasm sifati (blur) →
**B** deteksiya → **C** OCR ishonchi → **D** ko'rsatkich validatsiyasi
(raqam patterni, oraliq, noaniq token rad etiladi) → **E** yakuniy ishonch
(`CONFIDENCE_THRESHOLD`). Istalgan darvoza yiqilsa — rad etiladi. Chegaralar
`.env` dan sozlanadi (`CONFIDENCE_THRESHOLD`, `OCR_MIN_CONFIDENCE`,
`BLUR_THRESHOLD`).

**Model yo'q bo'lsa (503):** ilova qulamaydi, quyidagi JSON qaytadi:
```json
{ "success": false,
  "message": "AI model is not available: YOLO weights not found: ...",
  "data": null }
```

### Dev dashboard (`app/api/v1/annotation.py`) — faqat `DEV_MODE=true`

| Metod | Yo'l | Tavsif |
|---|---|---|
| GET | `/api/v1/dev` | Dashboard UI (Annotate / Dataset / Training) |
| POST | `/api/v1/dev/upload` | Rasmni staging'ga |
| POST | `/api/v1/dev/save` | Label + rasmni datasetga |
| GET | `/api/v1/dev/samples` | Namunalar ro'yxati + boxes + counts |
| GET | `/api/v1/dev/image/{split}/{name}` | Rasm (preview) |
| DELETE | `/api/v1/dev/sample/{split}/{name}` | Namunani o'chirish |
| POST | `/api/v1/dev/train` | Training boshlash |
| GET/DELETE | `/api/v1/dev/train` | Status / to'xtatish |

---

## 6. Ishga tushirish

### O'rnatish

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Real AI backend uchun (ixtiyoriy, og'ir):
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

### Dev rejimda (dashboard bilan)

`.env`:
```
DEV_MODE=true
DETECTOR_BACKEND=passthrough
OCR_BACKEND=rapid
```
```bash
.venv\Scripts\python.exe -X utf8 -m uvicorn app.main:app --port 8000
```
Dashboard: **http://127.0.0.1:8000/api/v1/dev**
(⚠️ IDE preview panelidan emas, shu manzildan oching.)

### Production rejimda

`.env` (`.env.production.example` dan ko'chiring):
```
DEV_MODE=false
DETECTOR_BACKEND=yolo
OCR_BACKEND=rapid
YOLO_WEIGHTS=models/weights/meter_yolo.pt
```
```bash
python -X utf8 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker bilan (tavsiya etilgan production yo'li)

Konteyner **Python 3.12** (Linux) ishlatadi — bu Windows'dagi non-ASCII yo'l
va `paddlepaddle` muammolarini butunlay yo'q qiladi. `-X utf8` ham shart emas.

```bash
# 1) Model faylini joylang (ixtiyoriy — bo'lmasa /read-meter 503 qaytaradi):
#    models/weights/meter_yolo.pt
# 2) Sozlamalar: .env.docker (yolo+rapid, DEV_MODE=false)
docker compose up -d --build
# 3) Tekshirish:
curl http://localhost:8000/api/v1/vision/health
```

Docker fayllari:

| Fayl | Vazifasi |
|---|---|
| `Dockerfile` | Multi-stage build, CPU-only torch, non-root user, healthcheck |
| `docker-compose.yml` | Servis + volume'lar (`models`, `uploads`, `logs`) + env |
| `.env.docker` | Konteyner env (compose `env_file`) |
| `.dockerignore` | `.venv`, `datasets`, `uploads`, secrets'ni image'dan chiqaradi |

**Muhim:** `meter_yolo.pt` image ichiga qotirilmaydi — `./models` volume
orqali ulanadi, shuning uchun modelni yangilash uchun image qayta qurilmaydi.
RapidOCR modellari paket ichida keladi, ya'ni konteyner **internetsiz** ishlaydi.

---

## 7. Holat: nima qilingan / nima qilinishi kerak

### ✅ Qilingan

- [x] Poydevor: config, exceptions, xavfsiz upload, logging
- [x] To'liq pipeline skeleti (interfeys + DI)
- [x] Config orqali backend almashtirish (passthrough/yolo, stub/rapid/paddle)
- [x] RapidOCR integratsiyasi (real OCR, Py 3.14 da ishlaydi)
- [x] YOLO detektor kodi + training skripti + dataset skeleti
- [x] Dev dashboard: annotate (chizish), dataset (preview+o'chirish), training
- [x] Production: model yo'q bo'lsa 503 JSON, health readiness probe
- [x] Ko'p qatlamli validatsiya (blur, ishonch, token) — taxminiy natija yo'q
- [x] Non-ASCII yo'l va Py 3.14 muammolari hal qilingan
- [x] Docker: Dockerfile + compose + .env.docker (Py 3.12, CPU, non-root)

### ⏳ Qilinishi kerak (keyingi qadamlar)

1. **Dataset yig'ish** — ~150–300 ta har xil hisoblagich rasmi, dev
   dashboard orqali displey hududini belgilash (80% train / 20% val).
2. **YOLO training** — `python scripts/train_yolo.py --epochs 100`. Natija:
   `models/weights/meter_yolo.pt`.
3. **Production'ga o'tkazish** — `.env` da `yolo + rapid`, weights joylash.
4. **Reading extraction'ni yaxshilash** — YOLO displeyni kesgach, RapidOCR faqat
   raqamlarni o'qiydi; kerak bo'lsa `ReadingValidator` ni Kamstrup formatiga
   moslash.
5. **Kelajak modullar** — forecasting, LLM, image validation, analytics.

---

## 8. Muhim fayllar (tez havolalar)

| Nima kerak bo'lsa | Fayl |
|---|---|
| Pipeline orkestratori | `app/vision/meter_reading_service.py` |
| Backend tanlash (real modelga o'tish) | `app/api/v1/dependencies.py` |
| Config / env o'zgaruvchilar | `app/core/config.py` |
| Xato tiplari va JSON handler | `app/core/exceptions.py` |
| Asosiy JSON kontrakt | `app/schemas/vision.py` |
| YOLO training | `scripts/train_yolo.py` |
| Annotatsiya qo'llanmasi | `datasets/meter/README.md` |
| Dev dashboard UI | `app/web/dashboard.html` |
```
