import asyncio
import base64
import io
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib


# Ensure headless backend
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402


try:
    import duckdb  # type: ignore
except Exception:  # pragma: no cover - optional fallback
    duckdb = None

try:
    from bs4 import BeautifulSoup  # type: ignore
except Exception:  # pragma: no cover - optional fallback
    BeautifulSoup = None

try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None


# ---------------------- Planning ----------------------


@dataclass
class AnswerPlan:
    questions: List[str] = field(default_factory=list)
    scrape_urls: List[str] = field(default_factory=list)
    needs_plot: bool = False
    needs_regression: bool = False
    needs_stats: bool = True
    plot_specs: List[Dict[str, Any]] = field(default_factory=list)


def parse_questions(questions_text: str) -> AnswerPlan:
    lower = questions_text.lower()
    plan = AnswerPlan()

    # Extract sentences/questions
    parts = re.split(r"[\n\r]+|\?\s*", questions_text)
    plan.questions = [p.strip() for p in parts if p and p.strip()]

    # Detect URLs for scraping
    url_pattern = re.compile(r"https?://\S+")
    plan.scrape_urls = list(dict.fromkeys(url_pattern.findall(questions_text)))

    # Detect plotting and regression
    if any(k in lower for k in ["plot", "chart", "figure", "visualize", "graph", "scatter", "histogram", "line plot"]):
        plan.needs_plot = True
    if any(k in lower for k in ["regression", "trend line", "best fit", "linear fit", "line of best fit"]):
        plan.needs_regression = True
        plan.needs_plot = True

    # Basic plot spec extraction
    if "scatter" in lower:
        plan.plot_specs.append({"type": "scatter"})
    if "histogram" in lower or "hist" in lower:
        plan.plot_specs.append({"type": "hist"})

    # Stats likely needed unless explicitly disabled
    if "no stats" in lower:
        plan.needs_stats = False

    return plan


def extract_json_template(questions_text: str) -> Optional[Any]:
    # Try fenced code block first
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", questions_text, flags=re.IGNORECASE)
    for block in fenced:
        try:
            return json.loads(block)
        except Exception:
            continue

    # Try first balanced JSON-looking structure
    candidate = _find_json_like_block(questions_text)
    if candidate is not None:
        try:
            return json.loads(candidate)
        except Exception:
            pass

    # Try key list hints
    m = re.search(r"keys?\s*:\s*([A-Za-z0-9_,\- ]+)", questions_text, flags=re.IGNORECASE)
    if m:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        return {k: None for k in keys}

    # Try array of objects fields hint
    m2 = re.search(r"fields?\s*:\s*([A-Za-z0-9_,\- ]+)\s*\(array\)", questions_text, flags=re.IGNORECASE)
    if m2:
        keys = [k.strip() for k in m2.group(1).split(",") if k.strip()]
        return [{k: None for k in keys}]

    return None


def _find_json_like_block(text: str) -> Optional[str]:
    # Find first {...} or [...] block that parses as JSON
    brace_positions = [i for i, ch in enumerate(text) if ch in "{}[]"]
    if not brace_positions:
        return None
    # Try windows over text to locate a plausible block
    for i in range(len(brace_positions)):
        for j in range(i + 1, min(i + 400, len(brace_positions))):
            segment = text[brace_positions[i] : brace_positions[j] + 1]
            if (segment.startswith("{") and segment.endswith("}")) or (segment.startswith("[") and segment.endswith("]")):
                try:
                    json.loads(segment)
                    return segment
                except Exception:
                    continue
    return None


# ---------------------- Data Loading ----------------------


def load_data_files(file_paths: List[str]) -> Dict[str, Any]:
    context: Dict[str, Any] = {"tables": {}, "json": {}, "images": {}, "raw": {}}
    for path in file_paths:
        fname = os.path.basename(path)
        if os.path.isdir(path) or path.endswith(".skipped"):
            continue
        ext = os.path.splitext(fname)[1].lower()
        try:
            if ext in [".csv", ".tsv", ".txt"]:
                df = _read_csv_like(path)
                context["tables"][fname] = df
            elif ext in [".parquet", ".pq"]:
                df = _read_parquet(path)
                context["tables"][fname] = df
            elif ext in [".json", ".geojson"]:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    context["json"][fname] = json.load(f)
            elif ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
                try:
                    img = Image.open(path)
                    context["images"][fname] = img
                except Exception:
                    with open(path, "rb") as f:
                        context["raw"][fname] = f.read()
            else:
                with open(path, "rb") as f:
                    context["raw"][fname] = f.read()
        except Exception:
            # Ignore file that fails to load; continue
            continue
    return context


def _read_csv_like(path: str) -> pd.DataFrame:
    sep = ","
    if path.lower().endswith(".tsv"):
        sep = "\t"
    try:
        return pd.read_csv(path, sep=sep)
    except Exception:
        # Try duckdb as fallback for robustness
        if duckdb is not None:
            try:
                escaped = path.replace("'", "''")
                return duckdb.sql(f"SELECT * FROM read_csv_auto('{escaped}')").df()
            except Exception:
                pass
        return pd.DataFrame()


def _read_parquet(path: str) -> pd.DataFrame:
    # Prefer duckdb for broad codec support without optional deps
    if duckdb is not None:
        try:
            escaped = path.replace("'", "''")
            return duckdb.sql(f"SELECT * FROM parquet_scan('{escaped}')").df()
        except Exception:
            pass
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


# ---------------------- Analysis and Artifacts ----------------------


async def perform_analysis_and_artifacts(
    plan: AnswerPlan,
    data_context: Dict[str, Any],
    questions_text: str,
    work_dir: str,
    time_budget_s: float,
) -> Dict[str, Any]:
    start = time.time()
    outputs: Dict[str, Any] = {"answers": [], "artifacts": {}, "stats": {}, "errors": []}

    # Optionally scrape
    if plan.scrape_urls:
        scrape_budget = min(20.0, max(2.0, time_budget_s * 0.15))
        try:
            scraped = await _scrape_many(plan.scrape_urls, scrape_budget)
            outputs["stats"]["scraped_sources"] = len(scraped)
            outputs["scraped_text"] = {u: t[:4000] for u, t in scraped.items()}
        except Exception:
            outputs.setdefault("errors", []).append("scrape_failed")

    # Compute stats if requested
    if plan.needs_stats:
        try:
            stats = _summarize_tables(data_context.get("tables", {}))
            outputs["stats"].update(stats)
        except Exception:
            outputs.setdefault("errors", []).append("stats_failed")

    # Plotting
    if plan.needs_plot:
        try:
            uri = _make_plot_with_optional_regression(data_context.get("tables", {}), plan)
            if uri:
                outputs["artifacts"]["plot"] = uri
        except Exception:
            outputs.setdefault("errors", []).append("plot_failed")

    # Keep within time budget
    elapsed = time.time() - start
    if elapsed > time_budget_s:
        outputs.setdefault("errors", []).append("time_budget_exceeded")

    return outputs


async def _scrape_many(urls: List[str], time_budget_s: float) -> Dict[str, str]:
    results: Dict[str, str] = {}
    if not requests or not BeautifulSoup:
        return results

    async def fetch_single(sessionless_url: str, timeout_s: float) -> Tuple[str, str]:
        try:
            r = await asyncio.to_thread(
                requests.get, sessionless_url, timeout=(5, max(5, int(timeout_s)))
            )
            r.raise_for_status()
            text = r.text
            soup = BeautifulSoup(text, "html.parser")
            body_text = soup.get_text(" ")
            body_text = re.sub(r"\s+", " ", body_text).strip()
            return sessionless_url, body_text
        except Exception:
            return sessionless_url, ""

    per_call = max(2.0, time_budget_s / max(1, len(urls)))
    tasks = [fetch_single(u, per_call) for u in urls[:5]]  # cap to 5 urls
    for coro in asyncio.as_completed(tasks, timeout=time_budget_s):
        try:
            url, text = await coro
            if text:
                results[url] = text
        except Exception:
            continue
    return results


def _summarize_tables(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, df in tables.items():
        if df.empty:
            continue
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            continue
        desc = df[numeric_cols].describe().to_dict()
        # Keep simple stats only
        simple = {col: {k: float(v) for k, v in stats.items() if k in ["mean", "50%", "std", "min", "max"]} for col, stats in desc.items()}
        out[name] = simple
    return out


def _make_plot_with_optional_regression(tables: Dict[str, pd.DataFrame], plan: AnswerPlan) -> Optional[str]:
    if not tables:
        return None
    # Pick first non-empty table
    df = next((d for d in tables.values() if not d.empty), None)
    if df is None:
        return None
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if num_df.shape[1] < 1:
        return None

    plt.figure(figsize=(5, 3.2), dpi=140)
    ax = plt.gca()

    # Choose columns
    cols = num_df.columns.tolist()
    x = num_df[cols[0]].values
    y = num_df[cols[1]].values if len(cols) > 1 else np.arange(len(x))

    # Scatter or histogram
    if any(spec.get("type") == "hist" for spec in plan.plot_specs) and len(cols) == 1:
        ax.hist(x, bins=min(30, max(5, int(np.sqrt(len(x))))), color="#4C78A8", alpha=0.8)
        ax.set_xlabel(cols[0])
        ax.set_ylabel("Frequency")
        ax.set_title("Histogram")
    else:
        ax.scatter(x, y, s=10, color="#4C78A8", alpha=0.7, label="Data")
        ax.set_xlabel(cols[0])
        ax.set_ylabel(cols[1] if len(cols) > 1 else "index")
        ax.set_title("Scatter Plot")
        if plan.needs_regression and len(cols) > 0:
            try:
                coeffs = np.polyfit(x, y, 1)
                slope, intercept = float(coeffs[0]), float(coeffs[1])
                x_line = np.linspace(np.min(x), np.max(x), 100)
                y_line = slope * x_line + intercept
                ax.plot(x_line, y_line, linestyle=":", color="red", linewidth=2, label="Linear fit")
            except Exception:
                pass
        ax.legend(loc="best")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140)
    plt.close()
    buf.seek(0)
    png_bytes = buf.read()

    return compress_png_to_data_uri(png_bytes)


# ---------------------- Image compression ----------------------


def compress_png_to_data_uri(png_bytes: bytes, max_b64_length: int = 100_000) -> str:
    # Load with PIL
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    # Iteratively downscale and quantize until base64 length under limit
    width, height = img.size
    attempt = 0
    header = "data:image/png;base64,"
    while True:
        attempt += 1
        candidate = img
        if attempt > 1:
            scale = 0.9 ** attempt
            new_w = max(260, int(width * scale))
            new_h = max(180, int(height * scale))
            candidate = img.resize((new_w, new_h), Image.LANCZOS)

        # Quantize to reduce colors
        quantized = candidate.convert("P", palette=Image.ADAPTIVE, colors=96).convert("RGBA")
        out = io.BytesIO()
        quantized.save(out, format="PNG", optimize=True)
        data = out.getvalue()
        b64 = base64.b64encode(data).decode("ascii")
        if len(header) + len(b64) <= max_b64_length or (candidate.size[0] <= 260 and candidate.size[1] <= 180):
            return f"{header}{b64}"
        if attempt > 14:
            # Last resort: cut base64 to limit
            return f"{header}{b64[: max(0, max_b64_length - len(header))]}"


# ---------------------- Output shaping ----------------------


def safe_json_reshape(
    template: Optional[Any],
    plan: AnswerPlan,
    analysis_outputs: Dict[str, Any],
    questions_text: str,
) -> Any:
    # If a specific template was provided, fill it; else return a robust default
    if template is None:
        return {
            "answers": analysis_outputs.get("answers", []),
            "artifacts": analysis_outputs.get("artifacts", {}),
            "stats": analysis_outputs.get("stats", {}),
            "errors": analysis_outputs.get("errors", []),
        }

    # If template is dict, map available info
    if isinstance(template, dict):
        result: Dict[str, Any] = {}
        artifacts = analysis_outputs.get("artifacts", {})
        stats = analysis_outputs.get("stats", {})
        scraped_text = analysis_outputs.get("scraped_text", {})

        for key, val in template.items():
            k_lower = str(key).lower()
            if k_lower in ["plot", "image", "chart", "figure"] and "plot" in artifacts:
                result[key] = artifacts["plot"]
            elif k_lower in ["mean", "avg"]:
                # Provide first mean we find
                mean_val = _first_stat(stats, "mean")
                result[key] = mean_val
            elif k_lower in ["median"]:
                result[key] = _first_stat(stats, "50%")
            elif ("slope" in k_lower or "intercept" in k_lower) and isinstance(val, (int, float, type(None))):
                # Placeholder regression numbers from stats if available later
                result[key] = _first_regression_estimate(stats, k_lower)
            elif k_lower in ["summary", "result", "answer", "text"]:
                summary_text = _build_summary(stats, scraped_text)
                result[key] = summary_text
            else:
                # default echo from analysis or null
                result[key] = None

        return result

    # If template is array, return array of one element if object template provided
    if isinstance(template, list):
        if not template:
            return []
        elem = template[0]
        if isinstance(elem, dict):
            shaped_obj = safe_json_reshape(elem, plan, analysis_outputs, questions_text)
            return [shaped_obj]
        # Array of primitives -> return empty or single value
        return [None]

    # Unknown template type -> fallback
    return {
        "answers": analysis_outputs.get("answers", []),
        "artifacts": analysis_outputs.get("artifacts", {}),
        "stats": analysis_outputs.get("stats", {}),
        "errors": analysis_outputs.get("errors", []),
    }


def _first_stat(stats: Dict[str, Any], stat_key: str) -> Optional[float]:
    for table_name, table_stats in stats.items():
        if not isinstance(table_stats, dict):
            continue
        for col, col_stats in table_stats.items():
            if stat_key in col_stats:
                try:
                    return float(col_stats[stat_key])
                except Exception:
                    continue
    return None


def _first_regression_estimate(stats: Dict[str, Any], which: str) -> Optional[float]:
    # No explicit regression in stats; return None to avoid incorrect values
    return None


def _build_summary(stats: Dict[str, Any], scraped_text: Dict[str, str]) -> str:
    parts: List[str] = []
    if scraped_text:
        for url, text in list(scraped_text.items())[:2]:
            parts.append(f"Source {url}: {text[:200]}")
    if stats:
        parts.append("Key stats computed on uploaded data.")
        # Add a few means
        means: List[str] = []
        for table_name, table_stats in stats.items():
            for col, col_stats in list(table_stats.items())[:2]:
                if "mean" in col_stats:
                    means.append(f"{table_name}.{col} mean={col_stats['mean']:.4f}")
        if means:
            parts.append("; ".join(means))
    if not parts:
        return "Processed request. No additional data available."
    return " \n".join(parts)


