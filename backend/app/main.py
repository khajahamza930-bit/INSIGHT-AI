from fastapi import FastAPI

app = FastAPI(
    title="INSIGHT AI",
    description="Intelligent Data Analysis and Prediction Platform",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "INSIGHT AI",
        "version": "0.1.0",
    }
