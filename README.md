# RecruitIQ - AI Recruitment Filtering System

RecruitIQ is a two-stage candidate screening prototype built with FastAPI.

It combines:
- Local CV parsing with spaCy NER + weighted semantic scoring (no external API)
- LLM-powered interview question generation and answer evaluation (Groq API)
- Final weighted ranking with transparent score breakdowns

The app also includes a lightweight frontend in index.html for an end-to-end dashboard flow.

## Features

- Upload candidate CVs as PDF files and score them against a job description
- Extract candidate attributes with spaCy (skills, years of experience, degree, job titles)
- Apply hard filters (minimum years and minimum degree)
- Compute weighted CV sub-scores (skills, experience, degree, titles)
- Return per-candidate CV score breakdown in the upload response
- Generate personalized interview questions using Groq
- Evaluate each candidate answer using a strict 0-10 rubric
- Rank candidates with configurable CV/chatbot weights and shortlist threshold
- Expose full scoring breakdown for auditability
- Run full unit tests with pytest

## How the pipeline works

1. Stage 1: CV filter
- Endpoint: POST /upload-cv
- Extract text from PDF
- Parse attributes with spaCy and apply hard filters
- Compute weighted composite CV score with sentence-transformers

2. Stage 2: Chatbot pre-screen
- Endpoint: POST /start-session
- Generate interview questions from extracted attributes and job description
- Endpoint: POST /submit-answer
- Evaluate answers and assign score + flag (strong, neutral, weak)

3. Final ranking
- Endpoint: GET /results
- Combine CV score and chatbot score
- Apply weak/strong flag penalty/bonus
- Return shortlist or reject recommendation

## Tech stack

- Backend: FastAPI, Uvicorn
- NLP: spaCy (en_core_web_md) + sentence-transformers (all-MiniLM-L6-v2)
- PDF extraction: pdfplumber
- LLM provider: Groq Chat Completions API
- HTTP client: httpx
- Config: python-dotenv
- Testing: pytest

## Project structure

```text
.
|-- main.py                 # FastAPI app and API endpoints
|-- cv_filter.py            # Stage 1 CV extraction, filtering, scoring
|-- question_gen.py         # Stage 2 question generation (Groq)
|-- answer_eval.py          # Stage 2 answer evaluation (Groq)
|-- ranker.py               # Final ranking logic
|-- index.html              # Frontend dashboard
|-- CVs/                    # Sample CV text files
|-- test/
|   |-- demo.py             # End-to-end simulation script
|   |-- test_cv_filter.py
|   |-- test_question_gen.py
|   |-- test_answer_eval.py
|   `-- test_ranker.py
`-- state_flow_diagram.svg
```

## Prerequisites

- Python 3.10+ (3.11 recommended)
- pip
- Internet access on first run to download model weights and call Groq (for Stage 2)
- spaCy model: en_core_web_md

## Installation

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

Notes:
- requirements.txt is intentionally unpinned to maximize compatibility.
- sentence-transformers will install torch and related dependencies.
- The first run may take longer while the model is downloaded.

## CV scoring formula

Stage 1 CV scoring uses a weighted composite with these sub-scores:

- skills_raw x 0.45
- experience_raw x 0.30
- degree_raw x 0.15
- titles_raw x 0.10

Final CV score is the clamped sum of weighted sub-scores in the range [0, 1].

The upload endpoint includes this detail in attributes.score_breakdown.

## Environment variables

Create a .env file in the project root:

```env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Optional tuning values
CV_WEIGHT=0.40
CHATBOT_WEIGHT=0.60
SHORTLIST_THRESHOLD=0.65
MIN_YEARS_EXPERIENCE=0.0
MIN_DEGREE=
```

Behavior without GROQ_API_KEY:
- CV upload/filter works
- /start-session and /submit-answer return configuration errors

## Run the backend

```powershell
python main.py
```

Server defaults:
- Host: 0.0.0.0
- Port: 8000
- Reload: enabled

Open API docs:
- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/redoc

## Run the frontend dashboard

In a second terminal:

```powershell
python -m http.server 5500
```

Then open:
- http://127.0.0.1:5500/index.html

The dashboard calls the backend at http://localhost:8000.

## API endpoints

- GET /health
  - Returns service status and model/config summary

- POST /upload-cv
  - Form fields:
    - file (PDF)
    - job_description (string)
    - candidate_id (optional string)
  - Response includes attributes.score_breakdown when candidate passes hard filters

- POST /start-session
  - Form fields:
    - candidate_id
    - job_description

- POST /submit-answer
  - Form fields:
    - candidate_id
    - question_index (0-based integer)
    - answer
    - job_description

- GET /results
  - Optional query params:
    - cv_weight
    - chatbot_weight
    - shortlist_threshold

## Testing

Run all tests:

```powershell
pytest -q test
```

Run a specific test file:

```powershell
pytest -q test/test_ranker.py
```

## Demo script

An end-to-end simulation is available at test/demo.py:

```powershell
python test/demo.py
```

This script simulates Stage 1 to Stage 3 and prints a ranking report.

## Troubleshooting

- 503 on /start-session or /submit-answer:
  - GROQ_API_KEY is missing or invalid.

- 429 Too Many Requests:
  - Groq rate limit reached. The app retries and falls back model automatically.

- 422 on /upload-cv with extraction error:
  - PDF likely has no extractable text (for example scanned image only).

- Frontend cannot reach backend:
  - Ensure backend is running on port 8000.
  - Ensure index.html is served via http://127.0.0.1:5500 (or update frontend API URL).

## Current limitations

- In-memory state only (no database)
- State resets whenever the server restarts
- No authentication/authorization
- Designed as a prototype for local development

## Suggested next improvements

- Add a pinned requirements-lock.txt for production reproducibility
- Add persistence (SQLite/PostgreSQL)
- Add auth and role-based access
- Add Dockerfile and docker-compose for easier deployment
- Add CI workflow for automated tests
