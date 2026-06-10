# Deadlock TEG Backend

FastAPI backend for the Deadlock RAG v2 pipeline. The current phase keeps `RAG/` at the repository root and calls it through `backend.app.rag_adapter`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Set `OPENAI_API_KEY` in `backend/.env` or in your shell environment. For local
auth and chat history, keep the default SQLite `DATABASE_URL` or point it at a
different SQLite file. Change `JWT_SECRET_KEY` before deploying anywhere shared.

## Run

```powershell
uvicorn backend.app.main:app --reload
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Register and sign in:

```powershell
$auth = Invoke-RestMethod http://127.0.0.1:8000/api/auth/register -Method Post -ContentType "application/json" -Body '{"email":"player@example.com","password":"Password1"}'
```

Chat:

```powershell
$headers = @{ Authorization = "Bearer $($auth.access_token)" }
Invoke-RestMethod http://127.0.0.1:8000/api/chat -Method Post -Headers $headers -ContentType "application/json" -Body '{"message":"If I am farming and my team fights, when should I rotate?","top_k":5}'
```

## Benchmarks

```powershell
python backend\benchmark\scripts\run_chat_benchmark.py
python backend\benchmark\scripts\run_guardrail_benchmark.py
python backend\benchmark\scripts\run_scope_benchmark.py
python backend\benchmark\scripts\run_markdown_chat_benchmark.py --input plan\deadlock_rag_benchmark_100_questions.md
python backend\benchmark\scripts\run_markdown_chat_benchmark.py --dry-run-openai --output backend\benchmark\results\phase5_100_case_dry_run.md --jsonl-output backend\benchmark\results\phase5_100_case_dry_run.jsonl --qa-output backend\benchmark\results\phase5_100_case_dry_run_qa.md
python backend\benchmark\scripts\run_excel_case_benchmark.py --mode route-only --output-prefix backend\benchmark\results\phase5_1000_route_validation
python backend\benchmark\scripts\run_excel_case_benchmark.py --mode full-dry-run --output-prefix backend\benchmark\results\phase5_1000_full_dry_run_validation
```

Real LLM benchmark runs require `OPENAI_API_KEY`:

```powershell
python backend\benchmark\scripts\run_markdown_chat_benchmark.py --output backend\benchmark\results\phase5_100_case_real_llm.md --jsonl-output backend\benchmark\results\phase5_100_case_real_llm.jsonl --qa-output backend\benchmark\results\phase5_100_case_real_llm_qa.md
```

Outputs are written to `backend/benchmark/results/`; logs are written to `backend/benchmark/logs/`. The markdown chat benchmark also supports `--qa-output` for a separate question/answer report.

## Phase 5 Validation Snapshot

- Backend tests: `46 passed`
- 100-question dry-run chat benchmark: `100/100`
- 100-question real LLM chat benchmark: `100/100`
- 1000-case route benchmark: `986/1000`
- 1000-case full dry-run route benchmark: `986/1000`
- 1000-case full dry-run RAG-needed match: `770/1000`

## Notes

- Existing retrieval assets stay in `RAG/` and `data-source/rag/`.
- Local user accounts and chat history are stored in SQLite under `backend/app_data/` by default.
- The default answer model is `gpt-5.4-mini`; use `OPENAI_MODEL=gpt-5.5` for a stronger model.
- The default moderation model is `omni-moderation-latest`.
- Chatbot scope is English-only and Deadlock-only.
