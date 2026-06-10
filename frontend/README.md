# Deadlock TEG Frontend

React chat UI for the Deadlock RAG backend.

## Setup

```powershell
npm install
```

Optional API URL override:

```powershell
$env:REACT_APP_API_BASE_URL="http://127.0.0.1:8000"
```

## Run

```powershell
npm start
```

The app defaults to `http://localhost:3000` and sends chat requests to `http://127.0.0.1:8000/api/chat` unless `REACT_APP_API_BASE_URL` is set.

## Test

```powershell
$env:CI="true"
npm test -- --watchAll=false
```

Current Phase 5 frontend test coverage checks:

- AI markdown rendering for bold text, lists, and inline code.
- Raw HTML/script escaping.
- Source panel suppression for static and guardrail responses.
- Friendly UI messaging for backend HTTP errors.

## Build

```powershell
npm run build
```

## Chat Rendering Notes

- AI messages support safe markdown for `**bold**`, simple lists, line breaks, and inline code.
- The renderer does not use `dangerouslySetInnerHTML`; raw HTML remains text.
- Source panels are shown only for sourced RAG responses.
