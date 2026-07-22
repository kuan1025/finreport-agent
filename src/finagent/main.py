"""FastAPI entrypoint. Run: uvicorn finagent.main:app --reload"""
from fastapi import FastAPI

from finagent.api.routes import router

app = FastAPI(title="FinReport Agent",
              description="Verifiable financial-report Q&A over SEC 10-K filings")
app.include_router(router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}