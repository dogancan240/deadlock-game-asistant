# Deadlock Game Assistant

Deadlock Game Assistant is a React + FastAPI RAG chatbot for Deadlock gameplay questions. The production target is:

- Frontend: Vercel
- Backend: Railway
- RAG storage: local persistent ChromaDB opened inside the Railway backend process
- User/auth storage: SQLite on a Railway volume
- LLM provider: OpenAI

The backend does not need a separate ChromaDB server. It reads the Chroma files with `chromadb.PersistentClient`.

## Repository Layout

```text
frontend/                         React Create React App UI
backend/                          FastAPI API, auth, chat, guardrails
RAG/v2/                           Runtime RAG v2 query/retrieval code only
data-source/rag/chunks_v2/        Runtime RAG chunk artifact
data-source/rag/bm25-indexes/     Runtime BM25 artifact
scripts/create_chroma_artifact.ps1
railway.toml                      Railway backend deploy config
requirements.txt                  Railway root Python dependency entrypoint
```

Large generated folders are intentionally ignored:

- `data-source/rag/chroma/`
- `data-source/rag/embedding-inputs/`
- `data-extraction/`
- `backend/app_data/`
- `frontend/build/`
- `frontend/node_modules/`

## Local Development

### Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Edit `backend/.env`:

```env
OPENAI_API_KEY=your_openai_key
JWT_SECRET_KEY=replace-with-a-long-random-secret
RAG_CHROMA_PATH=data-source/rag/chroma
RAG_LOCAL_FILES_ONLY=true
```

Run the API:

```powershell
uvicorn backend.app.main:app --reload
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### Frontend

```powershell
cd frontend
npm install
$env:REACT_APP_API_BASE_URL="http://127.0.0.1:8000"
npm start
```

The frontend runs at `http://localhost:3000`.

## Chroma Artifact

GitHub blocks normal Git files larger than 100 MiB, and this project's Chroma SQLite file is larger than that. Do not commit `data-source/rag/chroma/`.

Create the release artifact locally:

```powershell
.\scripts\create_chroma_artifact.ps1
```

This creates:

```text
dist/deadlock-rag-chroma-bge-m3-v2.zip
```

Upload that zip to a GitHub Release, for example:

- Tag: `rag-v2-initial`
- Asset: `deadlock-rag-chroma-bge-m3-v2.zip`

The Railway backend uses `RAG_ARTIFACT_URL` to download and extract this zip into the Railway volume when `/data/rag/chroma/chroma.sqlite3` is missing.

## Railway Backend Deploy

Railway uses `railway.toml` from the repo root. The backend start command is:

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT
```

Railway must bind to `0.0.0.0` and use the injected `PORT` environment variable.

### Steps

1. Push this repo to `dogancan240/deadlock-game-asistant`.
2. In Railway, choose `New Project`.
3. Select `Deploy from GitHub repo`.
4. Pick `dogancan240/deadlock-game-asistant`.
5. Keep the service root at the repository root.
6. Create a volume with mount path `/data`.
7. Add the environment variables below.
8. Deploy.
9. In Networking, generate a public domain.
10. Check `https://<railway-domain>/health`.

### Railway Variables

| Name | Value |
| --- | --- |
| `APP_ENV` | `production` |
| `OPENAI_API_KEY` | Your OpenAI API key |
| `JWT_SECRET_KEY` | Long random secret |
| `DATABASE_URL` | `sqlite:////data/backend/deadlock_teg.sqlite3` |
| `RAG_CHROMA_PATH` | `/data/rag/chroma` |
| `RAG_ARTIFACT_URL` | GitHub Release asset URL |
| `RAG_ARTIFACT_TOKEN` | Optional token for private release assets |
| `RAG_LOCAL_FILES_ONLY` | `false` |
| `RAG_COLLECTION_NAME` | `deadlock_rag_bge_m3_v2` |
| `CORS_ORIGINS` | Start with `http://localhost:3000`; add the Vercel URL after frontend deploy |

Railway volume guidance: the Chroma artifact is about 437 MB before zipping. Use a paid Railway plan/volume with enough room for Chroma plus SQLite chat history.

## Vercel Frontend Deploy

The frontend is a Create React App project. `frontend/vercel.json` rewrites all app routes to `index.html` so refreshes on `/login`, `/register`, and `/chat` work.

### Steps

1. In Vercel, choose `Add New Project`.
2. Import `dogancan240/deadlock-game-asistant`.
3. Set Root Directory to `frontend`.
4. Use Framework Preset `Create React App`.
5. Set Build Command to `npm run build`.
6. Set Output Directory to `build`.
7. Add the environment variable below.
8. Deploy.
9. Copy the Vercel production URL.
10. Add that URL to Railway `CORS_ORIGINS` and redeploy Railway.

### Vercel Variables

| Name | Value |
| --- | --- |
| `REACT_APP_API_BASE_URL` | `https://<railway-domain>` |

## Deployment Order

1. Prepare and push the cleaned repo.
2. Create the Chroma zip with `scripts/create_chroma_artifact.ps1`.
3. Upload the zip to a GitHub Release.
4. Deploy the backend on Railway.
5. Generate the Railway public domain.
6. Deploy the frontend on Vercel with `REACT_APP_API_BASE_URL`.
7. Update Railway `CORS_ORIGINS` with the final Vercel URL.
8. Test register, login, and chat.

## Tests

Backend:

```powershell
python -m pytest backend/app/tests
```

Frontend:

```powershell
cd frontend
$env:CI="true"
npm test -- --watchAll=false
npm run build
```

Production smoke checks:

- `GET /health` returns `{"status":"ok", ...}`.
- Register returns an access token.
- Login returns an access token.
- Authenticated `/api/chat` returns an answer.
- Browser console has no CORS errors.
- Railway logs show Chroma collection verification for `deadlock_rag_bge_m3_v2`.

## Troubleshooting

### Railway 502 or "Application failed to respond"

Confirm the start command is:

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT
```

Do not bind to `127.0.0.1` in Railway.

### Chroma artifact missing

If Railway logs say Chroma is missing, check:

- `RAG_ARTIFACT_URL` points to the zip asset, not the release page.
- The release asset is public, or `RAG_ARTIFACT_TOKEN` is set.
- The Railway volume is mounted at `/data`.
- The zip contains `chroma.sqlite3` and the Chroma UUID folders.

### Chroma collection missing

The backend expects:

```env
RAG_COLLECTION_NAME=deadlock_rag_bge_m3_v2
```

If logs list different collection names, update the variable or rebuild the artifact.

### OpenAI key missing

Set `OPENAI_API_KEY` in Railway. Without it, retrieval can run, but answer generation is blocked.

### CORS error from Vercel

Add the exact Vercel production URL to Railway:

```env
CORS_ORIGINS=https://your-project.vercel.app,http://localhost:3000,http://127.0.0.1:3000
```

Then redeploy Railway.

### Model cache issue

For Railway, keep:

```env
RAG_LOCAL_FILES_ONLY=false
```

This lets `sentence-transformers` download `BAAI/bge-m3` during runtime if it is not already cached. For fully offline deploys, pre-populate the Hugging Face cache instead.

## Official Platform References

- Vercel Git deployments: https://vercel.com/docs/git
- Vercel environment variables: https://vercel.com/docs/environment-variables
- Railway FastAPI deploy: https://docs.railway.com/guides/fastapi
- Railway variables: https://docs.railway.com/variables
- Railway volumes: https://docs.railway.com/volumes/reference
- GitHub large files: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
