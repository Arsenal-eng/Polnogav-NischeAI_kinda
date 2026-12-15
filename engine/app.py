"""Minimal local inference API for EIGEN.

This service loads the configured Hugging Face causal language model once at
startup. It is intentionally a local prototype: no authentication, persistence,
or public deployment configuration is included.
"""
import logging
import os
from contextlib import asynccontextmanager
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("EIGEN_MODEL_ID", "Qwen/Qwen3-0.6B")
SYSTEM_PROMPT = os.getenv(
    "EIGEN_SYSTEM_PROMPT",
    "Ты EIGEN, экспериментальная интеллектуальная система. "
    "Отвечай ясно и честно. Если пользователь пишет по-русски, отвечай по-русски. "
    "Не выдумывай факты; если не знаешь, прямо скажи.",
)

logger = logging.getLogger("eigen.api")

tokenizer = None
model = None
generation_lock = Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    yield
    model = None
    tokenizer = None


app = FastAPI(
    title="EIGEN API",
    version="0.1.0",
    description="Local inference API for the EIGEN prototype.",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://arsenal-eng.github.io",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    max_new_tokens: int = Field(default=192, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.8, gt=0.0, le=1.0)


class ChatResponse(BaseModel):
    answer: str
    model: str


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "loading",
        "model": MODEL_ID,
        "device": str(model.device) if model is not None else None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request.message},
    ]

    try:
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)

        generation_args = {
            "max_new_tokens": request.max_new_tokens,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if request.temperature == 0:
            generation_args["do_sample"] = False
        else:
            generation_args.update(
                do_sample=True,
                temperature=request.temperature,
                top_p=request.top_p,
                repetition_penalty=1.08,
            )

        with generation_lock, torch.inference_mode():
            output = model.generate(**inputs, **generation_args)

        new_tokens = output[0][inputs["input_ids"].shape[-1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return ChatResponse(answer=answer, model=MODEL_ID)
    except Exception as exc:
        logger.exception("Model generation failed")
        raise HTTPException(
            status_code=500,
            detail="Внутренняя ошибка генерации. Подробности записаны в лог сервера.",
        ) from exc
