import asyncio
import base64
import io
import json
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from utils import (
    AnswerPlan,
    compress_png_to_data_uri,
    extract_json_template,
    load_data_files,
    parse_questions,
    perform_analysis_and_artifacts,
    safe_json_reshape,
)


# Determinism for numeric operations
np.random.seed(0)

app = FastAPI(title="Data Analyst Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Limit concurrent requests to 3
REQUEST_SEMAPHORE = asyncio.Semaphore(3)


class HealthResponse(BaseModel):
    status: str


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/")
async def analyze(files: List[UploadFile] = File(...)) -> Any:
    start_time = time.time()
    total_time_budget_s = 170.0  # keep a safety margin under 180s

    async with REQUEST_SEMAPHORE:
        # Create isolated temp directory for this request
        with tempfile.TemporaryDirectory(prefix="analyst_agent_") as tmpdir:
            # Identify and store incoming files
            if not files:
                raise HTTPException(status_code=400, detail="No files uploaded. 'questions.txt' is required.")

            questions_file: UploadFile | None = None
            saved_files: List[Tuple[str, str]] = []  # (filename, path)

            for f in files:
                original_name = f.filename or ""
                fname = os.path.basename(original_name)
                # Normalize to lower for detection
                if os.path.basename(fname).lower() == "questions.txt":
                    questions_file = f
                # Persist file to disk for downstream tools (duckdb/pandas/parquet/etc.)
                target_path = os.path.join(tmpdir, fname)
                try:
                    content = await f.read()
                except Exception:
                    content = b""
                # Guard against huge files (very basic): cap at ~50MB
                if len(content) > 50 * 1024 * 1024:
                    # Write a marker file and skip heavy content
                    with open(target_path + ".skipped", "wb") as fo:
                        fo.write(b"skipped-large-file")
                else:
                    # Ensure directory exists
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    with open(target_path, "wb") as fo:
                        fo.write(content)
                saved_files.append((fname, target_path))

            if questions_file is None:
                raise HTTPException(status_code=400, detail="Missing required 'questions.txt' file.")

            # Load questions.txt content
            try:
                q_content_bytes = None
                for fname, path in saved_files:
                    if os.path.basename(fname).lower() == "questions.txt":
                        with open(path, "rb") as fi:
                            q_content_bytes = fi.read()
                        break
                if q_content_bytes is None:
                    raise RuntimeError("questions.txt not accessible after save")
                questions_text = q_content_bytes.decode("utf-8", errors="replace")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed reading questions.txt: {e}")

            # Parse questions and determine plan
            try:
                template = extract_json_template(questions_text)
                plan: AnswerPlan = parse_questions(questions_text)
            except Exception as e:
                # Parsing questions should not fail request
                template = None
                plan = AnswerPlan()

            # Load data files (excluding questions)
            data_file_paths: List[str] = [p for (fname, p) in saved_files if fname.lower() != "questions.txt"]
            try:
                data_context = load_data_files(data_file_paths)
            except Exception:
                # Continue with empty context if loading fails
                data_context = {}

            # Perform analysis and produce artifacts (plots, summaries, numbers)
            time_remaining = max(1.0, total_time_budget_s - (time.time() - start_time))
            try:
                analysis_outputs = await perform_analysis_and_artifacts(
                    plan=plan,
                    data_context=data_context,
                    questions_text=questions_text,
                    work_dir=tmpdir,
                    time_budget_s=time_remaining,
                )
            except Exception:
                analysis_outputs = {
                    "answers": [],
                    "artifacts": {},
                    "stats": {},
                    "errors": ["analysis_failed"],
                }

            # Shape the final JSON result to match template or inferred shape
            try:
                shaped = safe_json_reshape(
                    template=template,
                    plan=plan,
                    analysis_outputs=analysis_outputs,
                    questions_text=questions_text,
                )
            except Exception:
                # Last-resort fallback
                shaped = {
                    "answers": analysis_outputs.get("answers", []),
                    "artifacts": analysis_outputs.get("artifacts", {}),
                    "stats": analysis_outputs.get("stats", {}),
                    "errors": analysis_outputs.get("errors", []),
                }

            return shaped


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)


