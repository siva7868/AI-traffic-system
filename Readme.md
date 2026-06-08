# ◈ FLOW-SYNC AI — Intelligent Traffic Allocation System

Flow-Sync AI is a high-performance, real-time traffic monitoring and routing optimization system. It utilizes computer vision via a lightweight **YOLOv8** model to detect oncoming vehicles from infrastructure CCTV camera footage, categorize traffic density levels, and dynamically allocate transit paths according to structural vehicle priorities (Emergency Services, Mass Public Transit, Freight Logistics, and Private Commuters).

---

## 🛠 Project Architecture

```text
flow-sync-ai/
├── app.py                     # Main Flask Server & Processing Engine
└── templates/
    ├── index.html             # Command Center Monitoring Dashboard
    └── client.html            # Responsive Client Portal & Route Utility
    └── setup.html