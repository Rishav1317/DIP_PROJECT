# 🛡️ HelmetAI — Full-Stack Helmet Detection System

> **DIP Project** | YOLOv10 + FastAPI + React | Real-time Detection & Analytics

![Tech Stack](https://img.shields.io/badge/AI-YOLOv10-blue) ![Backend](https://img.shields.io/badge/Backend-FastAPI-green) ![Frontend](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-purple) ![DB](https://img.shields.io/badge/Database-SQLite-orange)

---

## 📁 Project Structure

```
DIP_PROJECT/
├── backend/
│   ├── main.py          # FastAPI server — REST API + WebSocket + MJPEG stream
│   ├── detector.py      # YOLOv10 wrapper — inference, annotation, DB writes
│   ├── models.py        # SQLAlchemy ORM — DetectionRecord model + DB init
│   └── requirements.txt # Python dependencies
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Router + Sidebar layout
│   │   ├── index.css            # Full design system (dark mode, glow, animations)
│   │   └── pages/
│   │       ├── Dashboard.jsx    # Analytics, charts, live WS alerts
│   │       ├── ImageDetect.jsx  # Drag & drop image upload + annotated result
│   │       ├── LiveStream.jsx   # Real-time MJPEG stream from webcam/video
│   │       └── History.jsx      # Filterable detection history table
│   ├── index.html
│   └── package.json
│
└── clone_dir/           # Original reference scripts (YOLOv8 basic)
```

---

## 🚀 Quick Start

### Step 1 — Start the Backend

```powershell
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Backend will be available at: **http://localhost:8000**  
Interactive API docs: **http://localhost:8000/docs**

### Step 2 — Start the Frontend

```powershell
cd frontend
npm run dev
```

Dashboard will be available at: **http://localhost:5173**

---

## 🤖 Using a Custom Trained Model

If you have a custom `best.pt` trained specifically for helmet/no-helmet classification:

1. Place it anywhere on your machine.
2. Set the environment variable before starting the backend:

```powershell
$env:YOLO_MODEL_PATH = "C:\path\to\your\best.pt"
python -m uvicorn main:app --reload --port 8000
```

If no model path is set, the system auto-downloads **YOLOv10n** (COCO classes).

---

## 🛠️ API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/api/detect/image` | Upload image → annotated JPEG |
| GET | `/api/stream/video?source=0` | MJPEG webcam/video stream |
| GET | `/api/detections?limit=50` | Detection history from DB |
| GET | `/api/stats` | Analytics stats (compliance rate, hourly breakdown) |
| WS | `/ws/notifications` | Real-time violation push alerts |
| GET | `/docs` | Swagger interactive API documentation |

---

## ⚡ Key Features

| Feature | Details |
|---------|---------|
| 🤖 **YOLOv10** | Latest YOLO — no NMS, faster inference |
| 📡 **Real-time Stream** | MJPEG stream via FastAPI |
| 🔔 **Violation Alerts** | WebSocket push notifications |
| 📊 **Analytics Dashboard** | Area chart, pie chart, compliance rate |
| 🗄️ **SQLite Database** | All detections persisted, queryable |
| 🖼️ **Image Upload** | Drag & drop with annotated result overlay |
| 📋 **History Table** | Filter by violation/safe, adjustable limit |
| 🎨 **Premium UI** | Dark mode, glassmorphism, micro-animations |

---

## 🔧 Technologies

- **AI/CV**: Ultralytics YOLOv10, OpenCV
- **Backend**: Python, FastAPI, Uvicorn, SQLAlchemy, SQLite
- **Frontend**: React 19, Vite, Recharts, React Router, Lucide Icons
- **Communication**: REST API, MJPEG multipart stream, WebSockets

---

## 🎓 DIP Project — Patent-ready Features

1. **Throttled violation logging** — avoids duplicate DB spam
2. **WebSocket notification system** — real-time dashboard alerts
3. **Hourly heatmap analytics** — peak violation hour detection
4. **Compliance rate metric** — percentage of helmet-wearing riders
5. **CORS-enabled API** — ready for mobile app or cloud integration
6. **Modular architecture** — `detector.py` is swappable with any DL model
