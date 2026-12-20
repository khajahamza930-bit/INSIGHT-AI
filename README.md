# INSIGHT AI

INSIGHT AI is a web and desktop app i made for analyzing data and training machine learning models without writing code for every step.

## What it does
* Upload CSV/Excel files and clean data (missing values, duplicates, data types, outliers)
* Create charts and check basic stats
* Train, compare, and export classification and regression models
* User login to manage your own datasets and models

## Tech used
* **Backend:** Python, FastAPI, SQLite, Pandas, NumPy, Scikit-learn, Argon2, Joblib
* **Frontend:** React, Vite, Recharts
* **Desktop:** pywebview, PyInstaller (Cloudflare R2 optional for cloud storage)

## How to run

**Backend:**
```bash
git clone https://github.com/khajahamza930-bit/INSIGHT-AI.git
cd INSIGHT-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Frontend (new terminal):**
```bash
cd frontend
npm ci
npm run dev
```
Open the URL Vite shows in your browser and keep both terminals open.

**Windows app:**
Unzip the Windows release folder and run `INSIGHT-AI.exe` (keep it inside its folder). It starts the backend automatically and saves data to `%LOCALAPPDATA%\INSIGHT-AI\data`.

## Tests & Deployment
* Backend tests: `python -m pytest tests -q`
* Frontend (inside `frontend/`): `npm run lint`, `npm run build`, `npm run test:e2e`
* Deployment guide: `docs/DEPLOYMENT.md`
