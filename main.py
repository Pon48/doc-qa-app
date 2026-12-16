from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from ocr_processor import ScannedPDFProcessor
from qa_model import LocalDocumentQA

ai_engines = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    ai_engines["ocr"] = ScannedPDFProcessor()
    ai_engines["qa"] = LocalDocumentQA()
    yield
    ai_engines.clear()

app = FastAPI(
    title="Scanned Document Q&A API",
    description="Upload scanned PDFs and ask questions locally using RapidOCR + DistilBERT.",
    lifespan=lifespan
)

class QuestionRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    ocr_engine: ScannedPDFProcessor = ai_engines["ocr"]
    qa_engine: LocalDocumentQA = ai_engines["qa"]

    processed_files = []
    for file in files:
        pdf_bytes = await file.read()
        chunks = ocr_engine.extract_chunks_from_pdf(pdf_bytes, file.filename)
        qa_engine.index_chunks(chunks)
        processed_files.append({"filename": file.filename, "chunks_extracted": len(chunks)})

    return {
        "status": "success",
        "files_processed": processed_files,
        "total_chunks_in_memory": len(qa_engine.chunks)
    }

@app.post("/ask")
async def ask_question(payload: QuestionRequest):
    qa_engine: LocalDocumentQA = ai_engines["qa"]
    result = qa_engine.answer_question(payload.question)
    return {"question": payload.question, "result": result}

@app.get("/debug-chunks")
async def view_extracted_text():
    qa_engine: LocalDocumentQA = ai_engines["qa"]
    return {
        "total_chunks": len(qa_engine.chunks),
        "chunks": qa_engine.chunks
    }

@app.delete("/clear")
async def clear_documents():
    qa_engine: LocalDocumentQA = ai_engines["qa"]
    qa_engine.clear()
    return {"status": "cleared", "total_chunks": 0}
