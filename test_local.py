import io
import json
import os
from typing import Dict, Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def make_sample_csv_bytes() -> bytes:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "x": np.arange(0, 100),
        "y": np.arange(0, 100) * 2.5 + 3 + rng.normal(0, 5, 100),
    })
    bio = io.StringIO()
    df.to_csv(bio, index=False)
    return bio.getvalue().encode("utf-8")


def test_post_minimal_template():
    questions = (
        "Please analyze the uploaded CSV and return this JSON template with a plot and summary.\n"
        "Template:\n"
        "```json\n{\n  \"summary\": \"\",\n  \"plot\": \"\"\n}\n```\n"
    ).encode("utf-8")
    files = [
        ("files", ("questions.txt", questions, "text/plain")),
        ("files", ("data.csv", make_sample_csv_bytes(), "text/csv")),
    ]
    resp = client.post("/", files=files)
    assert resp.status_code == 200, resp.text
    data: Dict[str, Any] = resp.json()
    assert isinstance(data, dict)
    assert "summary" in data and "plot" in data
    # plot must be data URI and under 100 KB in base64 payload
    plot: str = data["plot"]
    assert plot.startswith("data:image/png;base64,")
    b64 = plot.split(",", 1)[1]
    assert len(b64.encode("ascii")) < 140000  # base64 overhead included


def test_fallback_shape():
    questions = b"Just process data."
    files = [
        ("files", ("questions.txt", questions, "text/plain")),
    ]
    resp = client.post("/", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, dict)
    assert set(data.keys()).issuperset({"answers", "artifacts", "stats", "errors"})


if __name__ == "__main__":
    test_post_minimal_template()
    test_fallback_shape()
    print("All tests passed.")


