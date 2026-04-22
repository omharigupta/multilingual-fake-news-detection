import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Load .env file before any config/model imports
from dotenv import load_dotenv
load_dotenv(Path(_project_root) / ".env")

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.utils.config_loader import load_config
from src.utils.logger import setup_logging
from src.pipeline.orchestrator import process

# --- Config & Logging ---
config = load_config()
setup_logging(config.get("logging", {}).get("level", "INFO"))
logger = logging.getLogger(__name__)

# --- Rate Limiting ---
limiter = Limiter(key_func=get_remote_address)
rate_limit = f"{config['security']['rate_limit_per_minute']}/minute"

# --- App ---
app = FastAPI(
    title=config["project"]["name"],
    version=config["project"]["version"],
    description="Multilingual Fake News Detection API",
)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Try again later."})


# --- Request / Response models ---
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=config["security"]["input_max_length"])

    @field_validator("text")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class EvidenceItem(BaseModel):
    title: str
    url: str
    similarity: float
    stance: str


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    evidence: list[EvidenceItem]
    explanation: str
    language: str


# --- Endpoints ---
@app.get("/")
async def health_check():
    return {"status": "healthy", "version": config["project"]["version"]}


@app.post("/predict", response_model=PredictResponse)
@limiter.limit(rate_limit)
async def predict(request: Request, body: PredictRequest):
    logger.info("Received prediction request (%d chars)", len(body.text))
    try:
        result = await process(body.text)
        return PredictResponse(
            prediction=result["prediction"],
            confidence=result["confidence"],
            evidence=[EvidenceItem(**e) for e in result.get("evidence", [])],
            explanation=result["explanation"],
            language=result.get("language", "en"),
        )
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal processing error")


# --- Entrypoint ---
if __name__ == "__main__":
    host = config.get("server", {}).get("host", "0.0.0.0")
    port = config.get("server", {}).get("port", 8000)
    logger.info("Starting server on %s:%d", host, port)
    uvicorn.run("api.api:app", host=host, port=port, reload=False)
