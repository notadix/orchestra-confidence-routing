# Confidence-Calibrated Adaptive Multi-Agent Orchestration Framework

An AI assistant ("Orchestra") that answers each request with the **cheapest model
that is trustworthy for it**: a free local model (Ollama, llama3.2) first, a
stronger cloud model (Groq gpt-oss-120b) **only when needed**.
The decision comes from a **composite confidence score** instead of fixed rules
or the model's own (poorly calibrated) self-reported confidence, and every
routing decision is exposed through a **Model Context Protocol (MCP)** audit
layer so it can be inspected after the fact.

Two novel mechanisms:
1. **Composite confidence gating** - fuses self-consistency across sampled local
   answers, a verifier check, and a learned per-task-type trust score; the gate
   itself is **learned per task type** from graded outcomes.
2. **MCP audit transparency** - every routing/escalation decision is a queryable,
   explainable record ("why was this routed here?").

## What "learning" means here

No model weights are trained - llama3.2 and gpt-oss-120b are used as they are.
The system adapts from use, non-parametrically:

- **Learned memory** - a cloud answer that verifies is stored (ChromaDB); the
  *same* question later is answered locally for $0. Numbers and key words must
  match, so "mean of 2,4,6,9" is never answered with the cached "mean of 2,4,6,8".
- **Trust per task type** - updated after every routed task and every thumbs-up/down.
- **Learned confidence gates** - per task type, the lowest gate at which kept-local
  answers were right >= 90% of the time (from graded eval tasks and user feedback).
- **Thumbs-down unlearns** - a wrong answer is removed from learned memory.

## Features

- **Chat as a LangGraph workflow**: contextualize -> memory -> planner ->
  executor | parallel executor -> respond, streamed live to the UI.
- **Multi-part questions**: split into self-contained subtasks (also numbered /
  bulleted lists), each routed on its own (local or cloud) and run in parallel.
- **Deterministic tools before any LLM**: calculator (expressions, %, GST/tax,
  roots, factorials, aggregates), unit converter, date tool.
- **Word-by-word streaming** of answers (Ollama, Groq).
- **Follow-up questions** ("why did it start?") rewritten using the conversation.
- **Document Q&A**: upload PDF / DOCX / TXT / MD / CSV and ask about it (per conversation).
- **Wikipedia grounding** for time-sensitive questions ("current", "latest", 2025...).
- **Routing modes**: auto / local only / cloud only; **compare** local vs cloud side by side.
- **Learned-memory page**: browse, search and delete what the system learned; one-click
  demo reset (conversations, or everything) that always saves a zip backup first.
- **Daily cloud budget** (`CLOUD_BUDGET_USD_PER_DAY`): when used up, auto mode answers locally.
- **Voice input** (browser speech-to-text, Chrome / Edge).
- **Stop really stops**: closing the stream cancels generation on the server too.
- **Planner writes task-specific ordered steps** (LLM), used in the local model's prompt.
- **Verifier rejects refusals and claimed actions the system cannot perform**
  ("email sent", "output.csv generated").
- **Regenerate** (skips learned memory), **edit**, **export** (Markdown / print to PDF),
  **guided demo mode**, keyboard shortcuts (Ctrl+K new chat, / focus, Esc stop).
- The original **4-agent LangGraph pipeline** (Planner, Executor, Verifier,
  Escalator) for `/run`, n8n and the evaluation harness.
- Tiered providers with a deterministic mock fallback, so everything runs offline.
- FastAPI backend with SSE, SQLite history / audit / trust / metrics, rate limiting,
  CORS restricted to the dev front-end.
- React + Vite + TypeScript + Tailwind UI: responsive (phone drawer), accessible
  (labelled icon buttons, focus rings, reduced motion), analytics with research charts.
- Docker + docker-compose (frontend + API + n8n) and a pytest suite (91 tests).

## Quickstart

From the `ai project` folder:

```bash
pip install -r project/requirements.txt
ollama pull llama3.2
python -m uvicorn project.api:app --port 8000          # terminal 1
cd frontend && npm install && npm run dev              # terminal 2 -> http://localhost:5173
```

Without Ollama or API keys every tier falls back to a deterministic mock, so the
pipeline and tests still run.

## Configuration (.env)

Read from a `.env` in the project folder, its parent or grandparent (so keys can
live outside the submission folder):

```
GROQ_API_KEY=...
ESCALATION_TIERS=groq          # cloud tier(s) used for escalation
LOCAL_ONLY=0                   # 1 = never call a cloud model
LEARNING_ENABLED=1             # learned memory
LEARNED_THRESHOLDS=1           # per-task-type learned gates
CACHE_SIM=0.90                 # similarity needed to reuse a learned answer
OPEN_NUM_PREDICT=512           # local answer length
CLOUD_NUM_PREDICT=1500         # cloud answer length
RATE_LIMIT_PER_MIN=30          # per client, model-calling endpoints
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

## API

`GET /chat/stream?message=&session=&mode=auto|local|cloud&fresh=` (SSE),
`GET /compare`, `POST /upload`, `GET|DELETE /documents`, `POST /feedback`,
`GET /explain/{task_id}`, `GET /sessions`, `GET|DELETE /sessions/{id}`,
`GET /metrics`, `GET /thresholds`, `GET /study`, `GET /trust`, `GET /decisions`,
`GET /summary`, `POST /run` (4-agent pipeline), `POST /decompose`, `GET /status`,
`GET /memory`, `DELETE /memory/{id}`, `POST /admin/backup`, `POST /admin/reset`.
Swagger UI at `/docs`.

## MCP transparency

```bash
python -m project.mcp.audit_server       # stdio MCP server
python -m project.mcp.audit_demo         # print decisions + plain-English explanations
```
Resources `audit://decisions`, `audit://decision/{task_id}`, `audit://summary`,
`learning://gates`, `learning://trust`, `learning://memory`, `study://results`;
tools `explain_decision(task_id)` and `ask_orchestra(message, mode)` - any MCP client
can route questions through the orchestrator and inspect what it learned.

## Evaluation and study

```bash
python -m project.eval.run_eval              # 60 graded tasks through the 4-agent pipeline
python -m project.eval.run_eval --oracle     # old mode: the verifier may see the answer key
python -m project.eval.experiments           # baselines, ablation, learned gates, learning curve
```

Evaluation is **blind** by default with real models: the pipeline never sees the
answer key (the verifier only checks the answer's shape) and the key is used only
for grading. The mock simulator (no models available) needs oracle mode.

Real results on the 60-task set (llama3.2 local, gpt-oss-120b on Groq), policies
replayed on identical logged answers; learned gates are 2-fold cross-validated:

| policy | correct | escalated | cost saved | ECE |
|---|---|---|---|---|
| always local | 51.7% | 0% | 100% | 0.017 |
| always cloud | 95.0% | 100% | 0% | 0.050 |
| difficulty router | 53.3% | 8.3% | 90.6% | 0.201 |
| fixed composite gate (0.65) | 60.0% | 11.7% | 88.6% | 0.225 |
| **learned per-type gates** | **73.3%** | 38.3% | **62.3%** | **0.125** |

Learned weights (logistic regression on the three signals, 2-fold CV): 88.3% correct,
25.9% cost saved - a more accurate but costlier point on the same trade-off. Fitted
weights: consistency 2.56, trust 0.67, verifier 0.38 (the shape verifier adds little).

Learning over time (10 questions asked for 3 rounds): round 1 40% local,
$0.00097; rounds 2-3 100% local (learned memory), $0.

Real benchmark prompts (`--source automationbench|agenticdatabench`, 8 each) are
loaded without answer keys - they are graded inside each benchmark's own sandbox
(live app APIs / code over 27 GB of CSVs). The router correctly escalated all of
them; the cloud model then declined, because this framework routes questions and
does not execute external actions. Results: `data/benchmark_profile.json`.

`python -m project.eval.experiments --reanalyse` recomputes every policy from the
saved signals without calling any model.

The task set is hand-written and *modelled on* AutomationBench / AgenticDataBench
domains; it is not the official benchmarks. `--source automationbench` pulls real
AutomationBench prompts, but scoring them needs that benchmark's API sandbox.

## Known limitations

- The local 3B model is weak (about 52% correct alone); a well-formed but wrong
  local answer can still pass the gate on task types without enough graded data.
- The answer-*shape* verifier is weak evidence: in the ablation, removing it
  improved accuracy, which is why the learned gates matter.
- Wikipedia grounding supplies names/facts from the summary, but the model can
  still get details (e.g. dates) wrong.
- The first request after start-up is slow (~20 s) while the embedding model and
  Ollama load.
- It cannot perform actions in external apps (email, spreadsheets, Slack) or run
  code over datasets, so real AutomationBench / AgenticDataBench tasks are routed
  but not completed.

## Docker (full stack)

```bash
docker compose up --build     # UI :5173, API :8000, n8n :5678
```
Ollama runs on the host (reached via `host.docker.internal`); keys come from `../.env`.
Data and the embedding-model cache live in named volumes, so they survive rebuilds.

## Tests and data

```bash
pytest                                        # 91 tests, offline, isolated temp data
python -m project.admin backup                # zip the data folder
python -m project.admin reset --scope history # clear conversations (backup first)
```

## Team

- **Aditya Roy** - agent logic & backend: Planner/Executor/Verifier
  agents, confidence-scoring engine, model router, tool layer, ChromaDB memory.
- **Snigda Chandanala** - orchestration, protocol & evaluation: n8n
  workflow, Escalator agent, MCP audit/transparency, FastAPI backend, dataset
  loaders, evaluation harness and experiments.

Free tools throughout: open-weight models (llama3.2, gpt-oss) and free-tier cloud APIs.

## Before presenting

1. Start Ollama and confirm `ollama list` shows `llama3.2:3b` (the status light "local" must read live). Without it the local tier is a mock.
2. Start the API and the UI (Quickstart above), open http://localhost:5173, check both status lights.
3. `python -m project.admin reset --scope history` (backs up first), then send one warm-up question.
4. Demo prompts and expected answers: `Demo_Test_Prompts.md`.
