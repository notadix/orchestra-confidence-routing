# Orchestra

Confidence-calibrated adaptive multi-agent orchestration: an AI assistant that answers each request
with the cheapest model that can be trusted for it. A free local model (Ollama, Llama 3.2) is tried
first and a cloud model (Groq, gpt-oss-120b) is used only when needed.

![Orchestra](docs/screenshots/03_cloud_escalation.png)

## Highlights
- Routing by a composite confidence score (sample agreement, rule-based verifier, per-task trust),
  with gates learned per task type.
- Learned memory, exact tools, live-news and Wikipedia grounding, document Q&A, parallel multi-part requests.
- MCP audit layer: every routing decision is logged with a plain-English reason.
- FastAPI + LangGraph back end, React + TypeScript front end, Docker, 96 tests.

## Results (60 graded tasks, blind)
| Policy | Correct | Cost saved |
|---|---|---|
| Always local | 51.7% | 100% |
| Always cloud | 95.0% | 0% |
| Learned per-type gates (2-fold CV) | 73.3% | 62.3% |
| Learned weights (2-fold CV) | 88.3% | 25.9% |

The task set is small and hand-written; it is not an official benchmark.

## More
- Setup, API and configuration: [project/README.md](project/README.md)
- [Lab report](docs/Orchestra_Lab_Project_Report.pdf), [presentation](docs/Orchestra_Presentation.pptx), [demo prompts](docs/Demo_Test_Prompts.md)

## Team
Aditya Roy and Snigda Chandanala
