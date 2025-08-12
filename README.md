## Data Analyst Agent (FastAPI)

Production-ready FastAPI backend that accepts multipart/form-data with a required `questions.txt` and optional data files (CSV, JSON, images, Parquet, PDFs, etc.), performs scraping/analysis/plotting in under 3 minutes, and returns a JSON response matching the requested template.

### Features
- Accepts `questions.txt` (UTF-8) and any number of additional files
- Parses questions to determine steps: scraping, cleaning, statistics, plotting
- Robust data loading for CSV/TSV/Parquet/JSON with DuckDB/Pandas
- Optional web scraping (e.g., Wikipedia) via `requests` + BeautifulSoup
- Plots (PNG) with axes/labels, dotted red regression line when requested
- Plot compression to data URI under 100 KB
- Deterministic numeric results where possible
- Handles unknown files and cleans temporary storage per request
- Concurrency limit: 3 simultaneous requests

### Local Development
1. Create a virtual environment and install deps:
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: . .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

2. Run the API:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

3. Health check:
```bash
curl -s http://localhost:8000/health
```

### Usage
POST `/` with `multipart/form-data` including:
- `questions.txt` (required)
- other files (optional): CSV/TSV, Parquet, JSON, images, etc.

Example using `curl`:
```bash
curl -s -X POST http://localhost:8000/ \
  -F "files=@questions.txt" \
  -F "files=@data.csv" | jq .
```

### Testing Locally
Run the test script which simulates the grader’s POST request:
```bash
python test_local.py
```

### Docker
Build and run a minimal production image:
```bash
docker build -t analyst-agent .
docker run -p 8000:8000 analyst-agent
```

### Deploy (Render/Railway/Hugging Face Spaces)
- Render: Create a Web Service, set the Start Command to `uvicorn app:app --host 0.0.0.0 --port 8000`
- Railway: New Project → Deploy from repo → Service command as above
- Hugging Face Spaces: Space type `Docker`, push this repo; it will build using the provided Dockerfile

### Response Contract
- The service tries to match any explicit JSON template in `questions.txt`. If none is found, it returns a robust fallback object:
```json
{
  "answers": [],
  "artifacts": {"plot": "data:image/png;base64,..."},
  "stats": {"file.csv": {"col": {"mean": 0.0, "50%": 0.0, "std": 0.0}}},
  "errors": []
}
```

### License
MIT License. See `LICENSE`.


