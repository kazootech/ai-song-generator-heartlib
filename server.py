"""
HeartMuLa Music Generation Server

A FastAPI server that wraps the HeartMuLa pipeline for music generation.
This server runs the actual ML inference and is called by the web API.
"""

import os
import sys
import uuid
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import torch
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add src to path so we can import heartlib
sys.path.insert(0, str(Path(__file__).parent / "src"))

from heartlib import HeartMuLaGenPipeline

# Global state
model_pipeline: Optional[HeartMuLaGenPipeline] = None
jobs: dict[str, dict] = {}  # In-memory job tracking
executor = ThreadPoolExecutor(max_workers=1)  # Single worker for GPU

# Output directory for generated files
OUTPUT_DIR = Path(__file__).parent / "generated"
OUTPUT_DIR.mkdir(exist_ok=True)


def get_device() -> torch.device:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage model lifecycle."""
    global model_pipeline
    
    model_path = os.getenv("MODEL_PATH", "./ckpt")
    model_version = os.getenv("MODEL_VERSION", "3B")
    
    print(f"🎵 HeartMuLa Music Generation Server starting...")
    print(f"   Model path: {model_path}")
    print(f"   Model version: {model_version}")
    
    if os.path.exists(model_path):
        try:
            device = get_device()
            print(f"   Device: {device}")
            
            model_pipeline = HeartMuLaGenPipeline.from_pretrained(
                model_path,
                device=device,
                dtype=torch.bfloat16,
                version=model_version,
            )
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"⚠️  Model path not found: {model_path}")
    
    yield
    
    model_pipeline = None
    print("🛑 Server shutting down")


# Create FastAPI app
app = FastAPI(
    title="HeartMuLa Music Generation Server",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class GenerateRequest(BaseModel):
    lyrics: str
    tags: str  # Comma-separated tags
    max_audio_length_ms: int = 120000
    temperature: float = 1.0
    topk: int = 50
    cfg_scale: float = 1.5


class GenerateResponse(BaseModel):
    job_id: str
    status: str


class JobStatus(BaseModel):
    job_id: str
    status: str  # pending, processing, completed, failed
    progress_percent: int
    current_step: Optional[str]
    output_path: Optional[str]
    error_message: Optional[str]
    created_at: str
    completed_at: Optional[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    model_version: str


# Routes
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        model_loaded=model_pipeline is not None,
        device=str(get_device()),
        model_version=os.getenv("MODEL_VERSION", "3B"),
    )


@app.post("/generate", response_model=GenerateResponse)
async def start_generation(request: GenerateRequest, background_tasks: BackgroundTasks):
    """Start a music generation job."""
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    job_id = str(uuid.uuid4())
    
    # Initialize job
    jobs[job_id] = {
        "status": "pending",
        "progress_percent": 0,
        "current_step": "queued",
        "output_path": None,
        "error_message": None,
        "created_at": datetime.utcnow().isoformat(),
        "completed_at": None,
        "request": request.model_dump(),
    }
    
    # Run generation in background
    background_tasks.add_task(run_generation, job_id, request)
    
    return GenerateResponse(job_id=job_id, status="pending")


@app.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """Get the status of a generation job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        progress_percent=job["progress_percent"],
        current_step=job["current_step"],
        output_path=job["output_path"],
        error_message=job["error_message"],
        created_at=job["created_at"],
        completed_at=job["completed_at"],
    )


@app.get("/jobs/{job_id}/download")
async def download_audio(job_id: str):
    """Download the generated audio file."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job not completed. Status: {job['status']}")
    
    output_path = job["output_path"]
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Output file not found")
    
    return FileResponse(
        output_path,
        media_type="audio/mpeg",
        filename=f"{job_id}.mp3",
    )


@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a job (if still pending/processing)."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job["status"] in ["pending", "processing"]:
        job["status"] = "failed"
        job["error_message"] = "Cancelled by user"
        return {"status": "cancelled"}
    
    return {"status": job["status"], "message": "Cannot cancel - job already finished"}


@app.get("/jobs")
async def list_jobs(limit: int = 20):
    """List recent jobs."""
    sorted_jobs = sorted(
        jobs.items(),
        key=lambda x: x[1]["created_at"],
        reverse=True
    )[:limit]
    
    return [
        {
            "job_id": job_id,
            "status": job["status"],
            "created_at": job["created_at"],
        }
        for job_id, job in sorted_jobs
    ]


async def run_generation(job_id: str, request: GenerateRequest):
    """Run the actual music generation."""
    job = jobs[job_id]
    
    try:
        # Update status
        job["status"] = "processing"
        job["current_step"] = "initializing"
        job["progress_percent"] = 5
        
        # Prepare output path
        output_path = OUTPUT_DIR / f"{job_id}.mp3"
        
        # Run generation in thread pool to not block async
        loop = asyncio.get_event_loop()
        
        job["current_step"] = "generating"
        job["progress_percent"] = 10
        
        # Run the actual generation
        await loop.run_in_executor(
            executor,
            generate_music_sync,
            request,
            str(output_path),
            job,
        )
        
        # Check if cancelled
        if job["status"] == "failed":
            return
        
        # Mark as completed
        job["status"] = "completed"
        job["progress_percent"] = 100
        job["current_step"] = "completed"
        job["output_path"] = str(output_path)
        job["completed_at"] = datetime.utcnow().isoformat()
        
        print(f"✅ Job {job_id} completed: {output_path}")
        
    except Exception as e:
        job["status"] = "failed"
        job["error_message"] = str(e)
        print(f"❌ Job {job_id} failed: {e}")
        import traceback
        traceback.print_exc()


def generate_music_sync(request: GenerateRequest, output_path: str, job: dict):
    """Synchronous music generation (runs in thread pool)."""
    with torch.no_grad():
        # Update progress periodically through the generation
        job["progress_percent"] = 20
        job["current_step"] = "encoding_text"
        
        model_pipeline(
            {
                "lyrics": request.lyrics,
                "tags": request.tags,
            },
            max_audio_length_ms=request.max_audio_length_ms,
            save_path=output_path,
            topk=request.topk,
            temperature=request.temperature,
            cfg_scale=request.cfg_scale,
        )
        
        job["progress_percent"] = 95
        job["current_step"] = "saving_audio"


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("SERVER_PORT", "8000"))
    
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        reload=False,  # Disable reload for model loading
    )
