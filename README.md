---
title: NabdIQ API
sdk: docker
app_port: 7860
---
NabdIQ

An AI-powered screening support system for Structural Heart Disease (SHD) using 12-lead ECG data.

Key Features

• ECG-based screening
• AI-powered analysis
• Explainable AI using Grad-CAM and SHAP
• Interactive web interface

Technologies

• Python
• HTML, CSS, JavaScript
• Machine Learning & Deep Learning
• FastAPI

Team

Developed by Team SAND as part of the Samsung Innovation Campus program.

Put the 5 `raw1d_resnet_tab_seed*_best.keras` files inside `models/` (next to final_model_config.json).
Run locally: `pip install -r requirements.txt && uvicorn app:app --port 8000`, then open http://localhost:8000/docs
