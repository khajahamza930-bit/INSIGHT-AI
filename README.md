# INSIGHT AI

**An Intelligent Data Analysis and Machine Learning Platform**

INSIGHT AI is a project I developed to bring common data analysis and machine learning tasks into one application.

When working with a dataset, we usually need different tools for data cleaning, visualization, model training, and prediction. I wanted to build an application where these tasks could be performed from a single interface without manually writing code for every step.

The application is built using React and FastAPI, with Python libraries handling data processing and machine learning.

## What does it do?

With INSIGHT AI, users can:

- Upload CSV and Excel datasets.
- Preview datasets and explore their contents.
- View statistical summaries and data distributions.
- Find and handle missing values and duplicate records.
- Convert column data types and handle outliers.
- Train classification and regression models.
- Check model performance using evaluation metrics.
- Compare saved models and generate predictions.
- Import and export signed model packages.
- Manage datasets and models through individual user accounts.

The application also includes a Windows desktop version.

## Built With

| Technology | How it is used |
|---|---|
| Python | Backend development |
| FastAPI | API development |
| React | Frontend |
| Vite | Frontend development server and build |
| Pandas and NumPy | Data processing |
| Scikit-learn | Machine learning |
| Recharts | Charts and visualization |
| SQLite | Database |
| Argon2 | Password hashing |
| Joblib | Saving machine learning models |
| pywebview | Desktop interface |
| PyInstaller | Windows packaging |

Cloudflare R2 is also supported as an optional object storage backend.

## Running the Project Locally

If you want to run INSIGHT AI on your computer, follow these steps.

### 1. Clone the repository

```bash
git clone https://github.com/khajahamza930-bit/INSIGHT-AI.git
cd INSIGHT-AI
```

### 2. Start the backend

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the FastAPI server from the main project directory:

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The backend should now be available at `http://127.0.0.1:8000`.

You can check its status at:

`http://127.0.0.1:8000/health`

FastAPI's API documentation is available at:

`http://127.0.0.1:8000/docs`

### 3. Start the frontend

Open another terminal and move into the frontend directory:

```bash
cd frontend
npm ci
npm run dev
```

Vite will show the local frontend address in the terminal. Open that address in your browser.

Keep both terminals running while using the development version.

## Windows Desktop Version

I also worked on packaging INSIGHT AI as a Windows desktop application.

The desktop version uses pywebview for the application window and starts its own local FastAPI backend. This means users do not need to manually start the frontend and backend development servers.

To run a packaged version:

1. Extract the Windows ZIP package.
2. Open the extracted application folder.
3. Run `INSIGHT-AI.exe`.

The application uses the following location for its desktop data:

```text
%LOCALAPPDATA%\INSIGHT-AI\data
```

The distribution is folder-based, so the EXE must stay with its supporting application files.

## Running Tests

Backend tests:

```bash
python -m pytest tests -q
```

Frontend lint:

```bash
cd frontend
npm run lint
```

Frontend production build:

```bash
npm run build
```

The frontend also contains a Playwright end-to-end test script:

```bash
npm run test:e2e
```

## Deployment

The deployment instructions are available in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

That document explains environment configuration, persistent storage, CORS, authentication cookies, HTTPS, and model signing keys.

One important thing to understand before deployment is that the default SQLite setup is intended for a single backend instance with persistent local storage. Running multiple backend instances against an ordinary shared network filesystem is not recommended.

Production deployments also need correctly configured storage, HTTPS, and application secrets.

## Project Structure

```text
INSIGHT-AI/
│
├── backend/
│   └── app/
│       ├── services/
│       ├── main.py
│       └── database.py
│
├── frontend/
│   ├── src/
│   └── package.json
│
├── desktop/
│   ├── launcher.py
│   ├── INSIGHT-AI.spec
│   └── INSIGHT-AI-release.spec
│
├── docs/
│   └── DEPLOYMENT.md
│
├── tests/
│
├── requirements.txt
└── README.md
```

## A Note About the Project

INSIGHT AI is a project I am developing as part of my learning and portfolio work in Computer Science and Artificial Intelligence.

Building it has involved working with frontend development, backend APIs, databases, authentication, data processing, machine learning, testing, and desktop application packaging.

There is still room to improve, and I plan to keep working on its reliability, usability, and deployment.

**Repository:** https://github.com/khajahamza930-bit/INSIGHT-AI
