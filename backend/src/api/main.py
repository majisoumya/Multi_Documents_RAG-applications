"""Main FastAPI application entry point (`src/api/main.py`)."""

import logging
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router as api_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Production Multi-Source RAG API",
    description="Backend API powered by Mistral AI, Gemini Embeddings, and Qdrant Vector Database.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for Next.js frontend development server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routes
app.include_router(api_router)


@app.get("/health", status_code=status.HTTP_200_OK, tags=["System"])
def health_check():
    """System health check verifying API operational status."""
    return {
        "status": "healthy",
        "service": "Antigravity RAG Backend",
        "version": "1.0.0",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
