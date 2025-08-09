#!/usr/bin/env python3
"""
FastAPI server for RunPod inference container.

Listens for requests forwarded from Railway and invokes local ComfyUI inference.
After processing, it uses the configured CALLBACK_URL to notify Railway of completion.
"""
import os
import logging
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, HttpUrl, validator
from typing import List, Optional
from comi2 import run_inference

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Environment variable for Railway callback URL
CALLBACK_URL = os.getenv("BACKEND_CALLBACK_URL")  # e.g. https://railway.app/api/callback

# FastAPI app
app = FastAPI(title="RunPod ComfyUI Inference")

class InferenceRequest(BaseModel):
    request_id: str
    positive: Optional[str]
    positives: Optional[List[str]]
    negative: Optional[str]
    seed: Optional[int]
    width: Optional[int]
    height: Optional[int]
    scheduler: Optional[str]
    strength: Optional[float]
    image_url: Optional[HttpUrl]
    output_node: Optional[str] = "1191"
    username: Optional[str]

    @validator("positives", always=True)
    def must_have_prompt(cls, v, values):
        if not v and not values.get("positive"):
            raise ValueError("Either 'positive' or 'positives' must be provided.")
        return v

@app.post("/generate", status_code=202)
async def generate(request: InferenceRequest, background_tasks: BackgroundTasks):
    """
    Enqueue a new inference job.
    Runs run_inference(request_id, blob) in a background task.
    """
    blob = request.dict()
    # Fire-and-forget inference
    try:
        background_tasks.add_task(run_inference, request.request_id, blob)
        logger.info(f"Started inference for request_id={request.request_id}")
        return {"request_id": request.request_id}
    except Exception as e:
        logger.error(f"Error enqueuing inference: {e}")
        raise HTTPException(status_code=500, detail="Failed to start inference.")

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}
