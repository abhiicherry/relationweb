"""Web server: serves the graph page and the analysis endpoint.

Run from the backend folder:
    uvicorn main:app --reload --port 8000
Then open http://localhost:8000 in your browser.
"""

import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .analysis import chunk_by_words
from .extract import extract_pages
from .graph_builder import build_graph
from .relations import aggregate, extract_edges




ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
UPLOADS = Path("/tmp/uploads")
UPLOADS.mkdir(exist_ok=True)

app = FastAPI(title="Relationship Web")


def analyze(pdf_path: str, filename: str) -> dict:
    """Heavy work (text extraction, spaCy, graph building). Runs in a thread."""
    pages = extract_pages(pdf_path)
    chunks = chunk_by_words(pages)
    raw = [edge for chunk in chunks for edge in extract_edges(chunk)]
    graph = build_graph(aggregate(raw))
    graph["filename"] = filename
    graph["chunks_count"] = len(chunks)
    return graph


@app.post("/api/analyze-pdf")
async def analyze_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    pdf_path = UPLOADS / f"{uuid.uuid4().hex}.pdf"
    pdf_path.write_bytes(await file.read())
    try:
        return await run_in_threadpool(analyze, str(pdf_path), file.filename)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not analyze this PDF: {exc}")
    finally:
        pdf_path.unlink(missing_ok=True)


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")