# INSIGHT AI

An intelligent data analysis and machine learning platform.

## Features
- User registration, login, and session authentication.
- CSV and Excel dataset uploads.
- Dataset preview, summaries, and exploratory analysis.
- Data cleaning and downloadable datasets.
- Classification and regression model training.
- Model comparison, predictions, and evaluation metrics.
- Signed model export and import.
- Per-user dataset and model ownership.

## Technology Stack
- Frontend: React 19 and Vite
- Backend: Python and FastAPI
- Data: Pandas and NumPy
- Machine Learning: Scikit-learn
- Visualization: Recharts and Plotly
- Database: SQLite

## Getting Started

### Backend
Create a virtual environment using: python -m venv .venv
Activate it using: .\.venv\Scripts\Activate.ps1
Install dependencies using: pip install -r requirements.txt
Start from the repository root using:
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

### Frontend
Open another terminal, enter frontend, and run npm ci followed by npm run dev.

## Testing
Backend: python -m pytest tests -q
Frontend: npm run lint and npm run build (from frontend).

## Deployment
Read docs/DEPLOYMENT.md for hosting and production configuration.

## Security
- Use HTTPS in production.
- Keep signing keys and secrets private.
- Use persistent storage for the database, uploads, and models.
- Import model packages only from trusted sources.

## Project Status
INSIGHT AI is an actively developed portfolio project.
