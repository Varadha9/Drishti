<div align="center">

# 🛰️ Drishti — Bharat Multimodal EO AI

**First Bharat-centric Multimodal GPT combining ISRO EO Satellite Vision + Indic NLP**

*Disaster Management · Agriculture Advisory · Climate Monitoring · Urban Growth Analysis*

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange?logo=pytorch)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31%2B-red?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Theme](https://img.shields.io/badge/Theme-Student%20Innovation-purple)](https://github.com/Varadha9/Drishti)

> **Problem Statement:** Enhancing OpenAI's GPT-OSS with Multimodal Vision Capabilities extensible to ISRO EO Data
> **Theme:** Student Innovation — Disaster Management

</div>

---

## 📌 Overview

**Drishti** (Sanskrit: *Vision*) is an open-source, Atmanirbhar AI system that extends GPT-OSS with multimodal vision capabilities to understand ISRO Earth Observation (EO) data — optical, SAR, multispectral, and hyperspectral imagery.

### The Problem
- Existing GPTs are **text-only** — not designed for Indian EO data or regional languages
- ISRO's massive EO datasets remain **under-utilized** due to domain expertise barriers
- India faces frequent disasters (cyclones, floods, droughts, heatwaves) — current systems are **manual, fragmented, and delayed**
- Disaster alerts are not accessible in **local Indian languages**

### Our Solution
```
ISRO EO Data + Natural Language Query (10 Indian Languages)
                    ↓
         Drishti Multimodal AI
                    ↓
    Automated Insights → Alerts → Dashboard
```

---

## 🏗️ Architecture

```
EO Data (ISRO Bhuvan / Sentinel-1,2 / Landsat)
        ↓
  Preprocessing
  ├── Cloud Masking (optical)
  ├── Lee Speckle Filter (SAR)
  ├── NDVI / NDWI computation
  └── 256×256 tile slicing
        ↓
  Vision Encoder                Language Encoder
  (CLIP ViT-B/32)    ←──────→  (MuRIL / IndicBERT)
        ↓                              ↓
        └──────── Cross-Attention ─────┘
                  Multimodal Fusion
                        ↓
          ┌─────────────┴─────────────┐
    Disaster Head              Severity Head
  (flood/drought/              (0–1 regression)
   cyclone/fire/normal)
          └─────────────┬─────────────┘
                  Alert Engine
                        ↓
         ┌──────────────┼──────────────┐
      FastAPI        Dashboard      Mobile/SMS
      REST API      (Streamlit)      Alerts
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🌊 **Flood Detection** | NDWI > 0.3, SAR backscatter change analysis |
| 🌵 **Drought Monitoring** | NDVI < 0.2, soil moisture deficit mapping |
| 🌀 **Cyclone Detection** | Wind pattern + SAR spiral signature |
| 🔥 **Fire Hotspots** | SWIR anomaly + thermal band analysis |
| 🌾 **Agriculture Advisory** | Crop health, stress detection, yield prediction |
| 🌡️ **Climate Monitoring** | Temperature anomaly, rainfall deficit, urban heat islands |
| 🗣️ **10 Indian Languages** | Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Odia, English |
| 🗺️ **Interactive Maps** | Folium-based GIS dashboard with severity overlays |
| 📤 **Export Reports** | JSON/CSV reports for decision-makers |

---

## 🗂️ Project Structure

```
Drishti/
├── api/                        # FastAPI backend
│   ├── main.py                 # App entry point, model loading
│   └── routes/
│       ├── alerts.py           # /alerts endpoints
│       └── export.py           # /export/report endpoint
│
├── models/                     # AI model definitions
│   ├── vision_encoder.py       # CLIP ViT-B/32 for EO imagery
│   ├── language_encoder.py     # MuRIL multilingual encoder
│   ├── sar_encoder.py          # Swin Transformer for SAR (VV/VH)
│   └── fusion.py               # Cross-attention fusion + heads
│
├── data/                       # Data pipeline
│   ├── preprocessing.py        # Cloud mask, SAR filter, tiling
│   ├── ingest.py               # GEE + ISRO Bhuvan downloader
│   └── labeled/                # Training data
│       ├── annotations.json    # Labels: {image, query, label, severity}
│       └── images/             # 200 synthetic EO tiles (5 classes × 40)
│
├── dashboard/                  # Streamlit multi-page app
│   ├── app.py                  # Main page: map + NL query
│   └── pages/
│       ├── 1_Alerts.py         # Live alert checker + risk map
│       ├── 2_Agriculture.py    # NDVI crop health monitoring
│       ├── 3_Climate.py        # Climate trends & anomalies
│       └── 4_Export.py         # Report download
│
├── utils/
│   ├── alerts.py               # Alert generation (rule-based + model)
│   ├── geo.py                  # District lookup, GeoJSON, bbox helpers
│   └── translate.py            # Helsinki-NLP multilingual translation
│
├── scripts/
│   ├── generate_sample_data.py # Synthetic EO training data generator
│   ├── train.py                # Fine-tuning script
│   └── infer.py                # Batch inference script
│
├── configs/
│   └── config.yaml             # All thresholds, model names, settings
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Varadha9/Drishti.git
cd Drishti
pip install -r requirements.txt
```

### 2. Generate Sample Training Data

```bash
python scripts/generate_sample_data.py --n 200 --out data/labeled
```

### 3. Start the API

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
# API docs: http://localhost:8000/docs
```

### 4. Start the Dashboard

```bash
# In a new terminal
streamlit run dashboard/app.py
# Dashboard: http://localhost:8501
```

### 5. Train the Model

```bash
python scripts/train.py --data_dir data/labeled --epochs 10 --device cuda
```

### 6. Run Batch Inference

```bash
python scripts/infer.py --img_dir data/labeled/images --query "flood risk?" --out results.json
```

---

## 🐳 Docker

```bash
# Build and run both API + Dashboard
docker-compose up --build

# API  → http://localhost:8000
# Docs → http://localhost:8000/docs
# Dashboard → http://localhost:8501
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Upload EO image + NL query → disaster analysis |
| `GET` | `/health` | API health + loaded models |
| `POST` | `/alerts/` | Rule-based alert from NDWI/NDVI values |
| `GET` | `/alerts/districts` | All high-risk districts |
| `GET` | `/alerts/district/{name}` | District risk info |
| `POST` | `/export/report` | Download JSON/CSV report |

### Example Query

```bash
curl -X POST http://localhost:8000/query \
  -F "query=Which areas are at flood risk?" \
  -F "location=Puri, Odisha" \
  -F "image=@satellite_tile.png"
```

```json
{
  "query": "Which areas are at flood risk?",
  "detected_language": "en",
  "disaster_type": "flood",
  "severity": 0.78,
  "confidence": 0.91,
  "similarity": 0.84,
  "alert": {
    "alert_type": "flood",
    "message_en": "⚠️ Flood risk detected in Puri, Odisha. Severity: 78%.",
    "message_hi": "⚠️ पुरी, ओडिशा में बाढ़ का खतरा। गंभीरता: 78%।"
  }
}
```

---

## 🗣️ Supported Languages

| Language | Code | Script |
|----------|------|--------|
| English | `en` | Latin |
| Hindi | `hi` | Devanagari |
| Marathi | `mr` | Devanagari |
| Tamil | `ta` | Tamil |
| Telugu | `te` | Telugu |
| Bengali | `bn` | Bengali |
| Gujarati | `gu` | Gujarati |
| Kannada | `kn` | Kannada |
| Malayalam | `ml` | Malayalam |
| Odia | `or` | Odia |

---

## 📡 Data Sources

| Source | Data Type | Access |
|--------|-----------|--------|
| [ISRO Bhuvan](https://bhuvan.nrsc.gov.in) | Land use, flood maps, disaster layers | Free WMS |
| [NRSC Open Data](https://www.nrsc.gov.in) | Satellite imagery archive | Free |
| [Sentinel-1/2 via GEE](https://earthengine.google.com) | SAR + optical | Free (GEE account) |
| [IMD](https://mausam.imd.gov.in) | Temperature, rainfall, wind | Free API |
| [ICAR](https://icar.org.in) | Crop yield, soil quality | Free |

---

## 🧠 Models Used

| Component | Model | Purpose |
|-----------|-------|---------|
| Vision Encoder | `CLIP ViT-B/32` (OpenCLIP) | EO image embeddings |
| Language Encoder | `google/muril-base-cased` | Multilingual Indian query encoding |
| SAR Encoder | `Swin-Tiny` (timm) | SAR VV/VH dual-polarization |
| Translation | `Helsinki-NLP/opus-mt-en-*` | EN → Indian language alerts |
| Fusion | Custom Cross-Attention | Vision-language alignment |

---

## 🎯 Disaster Detection Thresholds

| Disaster | Index | Threshold | Method |
|----------|-------|-----------|--------|
| Flood | NDWI | > 0.3 | Water index + SAR backscatter |
| Drought | NDVI | < 0.2 | Vegetation stress index |
| Cyclone | SAR spiral | Pattern match | Wind + SAR signature |
| Fire | SWIR anomaly | > 2σ | Thermal + shortwave IR |

---

## 🏋️ Training

The fusion model is fine-tuned on labeled EO + query pairs:

```json
{
  "image": "flood_0000.png",
  "query": "बाढ़ प्रभावित क्षेत्र कौन से हैं?",
  "label": "flood",
  "severity": 0.82,
  "location": "Puri, Odisha"
}
```

```bash
python scripts/train.py \
  --data_dir data/labeled \
  --epochs 20 \
  --lr 1e-4 \
  --device cuda
```

---

## 🌍 Impact

### Social
- Faster disaster alerts in local languages → **lives saved**
- Farmer empowerment through personalized crop advisory

### Economic
- Reduced crop loss → **improved farmer income**
- Smarter land use → supports India's $5 trillion economy vision

### Environmental
- Detect deforestation, air pollution, urban sprawl
- Better climate adaptation planning

### Technological
- First **"Bharat Multimodal GPT"** → India builds AI sovereignty
- Reduces reliance on foreign AI models and datasets

---

## 🗺️ Roadmap

- [x] Core multimodal pipeline (Vision + Language + Fusion)
- [x] EO preprocessing (cloud mask, SAR filter, NDVI/NDWI)
- [x] FastAPI backend with alert endpoints
- [x] Streamlit multi-page dashboard
- [x] 10 Indian language support
- [x] Docker deployment
- [ ] Live GEE integration for real-time Sentinel data
- [ ] Fine-tune on real ISRO disaster event datasets
- [ ] Mobile app (React Native)
- [ ] Integration with NDMA/NDRF alert systems
- [ ] IndicTrans2 integration (when publicly available)
- [ ] Kubernetes deployment on NIC MeghRaj Cloud

---

## 🤝 Target Audience

| Sector | Users |
|--------|-------|
| Government | ISRO scientists, NDMA/NDRF, State Disaster Management Authorities |
| Agriculture | ICAR boards, Krishi officers, rural development ministries |
| Academia | Universities, IITs, research institutes |
| Private | AgriTech, GovTech, ClimateTech startups |
| Civil Society | NGOs, rural communities, local governance bodies |

---

## ⚙️ Environment Variables

Copy `.env.example` to `.env` and fill in:

```bash
cp .env.example .env
```

```env
GEE_SERVICE_ACCOUNT=your-service-account@project.iam.gserviceaccount.com
GEE_KEY_FILE=configs/gee_key.json
IMD_API_KEY=your_imd_api_key
DEVICE=cuda
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

## 👥 Team

**Project Drishti** — Student Innovation (Disaster Management)

Built with ❤️ for Bharat 🇮🇳

---

<div align="center">

**🛰️ Drishti — Seeing India from Space, Speaking in Every Language**

[Report Bug](https://github.com/Varadha9/Drishti/issues) · [Request Feature](https://github.com/Varadha9/Drishti/issues) · [Docs](https://github.com/Varadha9/Drishti/wiki)

</div>
