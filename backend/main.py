from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routes import health, model, prediction
from backend.services.model_service import model_service
import uvicorn
import contextlib

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once during startup
    try:
        model_service.load_model()
    except Exception as e:
        print(f"CRITICAL: Failed to load model checkpoint during startup lifespan! {e}", flush=True)
    yield
    # Cleanup if needed
    print("Application shutdown complete.", flush=True)

app = FastAPI(
    title="DrishtiAI API",
    description="AI-Powered Drone Intelligence & Geospatial Feature Extraction",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration for React/Vite local integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust for production if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers under /api prefix
app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(model.router, prefix="/api", tags=["Model"])
app.include_router(prediction.router, prefix="/api", tags=["Inference"])

@app.get("/")
def read_root():
    return {
        "message": "Welcome to DrishtiAI Drone Semantic Segmentation API Services.",
        "docs_url": "/docs",
        "redoc_url": "/redoc"
    }

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
