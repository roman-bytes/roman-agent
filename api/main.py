"""
FastAPI server for the roman-agent personal AI.

Endpoints:
  POST /chat    — send a conversation, get a reply
  GET  /health  — check model load status

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.model import generate, get_model_name, is_fine_tuned, load_model
from api.schemas import ChatMessage, ChatRequest, ChatResponse, HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Roman Agent API",
    description="Personal AI agent for Roman (roman-bytes). Fine-tuned on Llama 3.1.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages list cannot be empty")

    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    try:
        reply = generate(messages, max_tokens=request.max_tokens, temperature=request.temperature)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return ChatResponse(
        message=ChatMessage(role="assistant", content=reply),
        model=get_model_name(),
        fine_tuned=is_fine_tuned(),
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HealthResponse(
        status="ok",
        model=get_model_name(),
        fine_tuned=is_fine_tuned(),
        device=device,
    )
