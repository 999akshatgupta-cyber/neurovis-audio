"""Pydantic data models for NeuroVis Audio API."""
from typing import Optional
from pydantic import BaseModel, Field


class RegionInsight(BaseModel):
    region_id: str
    display_name: str
    activation: float = Field(ge=0.0, le=1.0)
    level: str  # "high" | "moderate" | "low" | "suppressed"
    terms: list[str]
    description: str
    color: str
    facts: list[str]


class BrainAnalysisResult(BaseModel):
    job_id: str
    region_activations: dict[str, float]
    region_insights: list[RegionInsight]
    top_emotions: list[str]
    brain_summary: str
    n_timepoints: int
    processing_mode: str   # "tribe_v2" or "demo"
    processing_time: float


class JobStatusResponse(BaseModel):
    job_id: str
    status: str            # "queued" | "processing" | "completed" | "failed"
    progress: int = 0      # 0-100
    message: str


class AnalyzeResponse(BaseModel):
    job_id: str
    status: str
