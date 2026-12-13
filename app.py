"""FastAPI application for interactive word embedding arithmetic and k-NN retrieval."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from embeddings import Term, WordEmbeddingEngine, VECTOR_DIM

STATIC_DIR = Path(__file__).resolve().parent / "static"
engine = WordEmbeddingEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    yield


app = FastAPI(title="Word Vector Algebra", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TermPayload(BaseModel):
    word: str = Field(..., min_length=1, max_length=64)
    sign: Literal[1, -1] = 1
    weight: float = Field(default=1.0, gt=0.0, le=10.0)


class ArithmeticRequest(BaseModel):
    terms: list[TermPayload] = Field(..., min_length=1, max_length=20)
    k: int = Field(default=8, ge=1, le=25)
    exclude_inputs: bool = True


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page web app."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    """Return loaded embedding model metadata."""
    return {
        "ready": len(engine.words) > 0,
        "model": "GloVe Wikipedia + Gigaword 6B",
        "dimensions": VECTOR_DIM,
        "vocab_size": len(engine.words),
    }


@app.get("/api/suggest")
def suggest(q: str = Query(default="", max_length=64), limit: int = Query(default=8, ge=1, le=20)) -> dict:
    """Autocomplete clean English words ordered by corpus frequency."""
    return {"query": q, "suggestions": engine.suggest(q, limit=limit)}


@app.post("/api/arithmetic")
def calculate_arithmetic(payload: ArithmeticRequest) -> dict:
    """Compute vector arithmetic over words and return k-NN results + 2D PCA."""
    terms = [Term(word=t.word, sign=t.sign, weight=t.weight) for t in payload.terms]
    return engine.arithmetic(
        terms=terms,
        k=payload.k,
        exclude_inputs=payload.exclude_inputs,
    )


@app.get("/api/neighbors/{word}")
def word_neighbors(word: str, k: int = Query(default=10, ge=1, le=25)) -> dict:
    """Inspect the k nearest neighbors of any single vocabulary word."""
    return engine.word_neighbors(word=word, k=k)
