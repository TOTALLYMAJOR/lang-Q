# LangGraph CPQ Pricing Guidance Agent

A multi-step **LangGraph** agent that produces pricing guidance for CPQ (configure–price–quote) requests: it validates product configurations against compatibility rules, prices the quote, checks the requested discount against segment authority bands, pauses for **human approval** on anything out of policy, and explains its decision with **rule citations** and full price math.

Built as a focused proof project mirroring production CPQ pricing-guidance work (configuration quality, pricing guidance, discount decision support). All catalog data is **synthetic** — a fictional 12-product price book with compatibility rules and segment discount bands. No real employer or customer data is used.

## Architecture

The graph is an explicit `StateGraph` (no prebuilt agent constructor). Deterministic pipeline nodes handle intake, retrieval, routing, approval, and explanation; a model node + `ToolNode` loop (`tools_condition`) gathers tool evidence in between. **The model gathers evidence; deterministic code does the money math and enforces the guardrails.**

```mermaid
graph TD;
	__start__([__start__])
	intake(intake<br/><small>parse segment, items, discount</small>)
	retrieve_rules(retrieve_rules<br/><small>grounding: rules + citations</small>)
	agent(agent<br/><small>model node: tool-calling loop</small>)
	tools(tools<br/><small>validate_configuration · lookup_price · check_discount_band</small>)
	route(route<br/><small>assess evidence, guardrail routing</small>)
	human_review(human_review<br/><small>interrupt(): approve / override / reject</small>)
	explain(explain<br/><small>price math, citations, approval record</small>)
	__end__([__end__])
	__start__ --> intake
	intake --> retrieve_rules
	retrieve_rules --> agent
	agent -.-> tools
	tools --> agent
	agent -.-> route
	route -.-> explain
	route -.-> human_review
	human_review --> explain
	explain --> __end__
```

### Nodes

| Node | Responsibility |
|---|---|
| `intake` | Normalize the request (segment, line items, requested discount). Accepts structured input or free text (structured-output parsing with a live model; deterministic parser offline). |
| `retrieve_rules` | Retrieve the rules governing this quote from the in-repo rules doc set. Every rule carries a `rule_id` used for citations. |
| `agent` + `tools` | Tool-calling loop (`ToolNode` + `tools_condition`): `validate_configuration` → `lookup_price` per line → `check_discount_band`. `recursion_limit=25` on every run. |
| `route` | Parse tool evidence, compute pricing deterministically, decide if human review is required (any violation or out-of-band discount). |
| `human_review` | LangGraph `interrupt()` pause with a structured review payload. Resume via `Command(resume={...})` with approve / override / reject. |
| `explain` | Final guidance: price math, violations, band analysis, approval record, rule citations. Guardrail: an invalid configuration ends as `needs_fix` even if a reviewer clicks approve. |

### Guardrails (enforced in code, not by the model)

- **Invalid combinations are never quoted as valid.** Requires/excludes/minimum-quantity/unknown-SKU violations route to human review and finalize as `needs_fix`.
- **Out-of-band discounts always pause** for a human decision before anything is finalized.
- **Money math is deterministic** (`compute_pricing`), never delegated to the model.
- **Every claim cites a rule ID** (`R-COMPAT-01`, `R-BAND-SMB`, `R-VOL-01`, …) from the retrieved rule set.

### Checkpointing & human-in-the-loop

Runs compile with a **SQLite checkpointer** (`langgraph-checkpoint-sqlite`), so a run paused at `human_review` survives a process restart: rebuild the graph against the same database file and resume the same thread. This is proven by `tests/test_checkpoint.py`.

### Model layer (pluggable, offline by default)

- **Offline (default, $0):** a deterministic planner drives the same tool-calling loop a chat model would, so the full graph, tests, and evals run with no API key and no spend.
- **Live (`OPENAI_API_KEY` set):** `langchain-openai` chat model (`CPQ_MODEL`, default `gpt-4o-mini`) bound to the same tools, with structured-output intake parsing. Token usage is read from `usage_metadata` for cost tracing. The live path is implemented but is not exercised by CI (no key there); the offline path is what tests and evals verify.

### Tracing

Every node is timed; each run appends per-node latency rows plus a `__run_total__` row (tokens + estimated cost) to `traces/run_traces.csv`. Offline runs report 0 tokens / $0.00. Live-mode cost uses an explicit per-model price table in `tracing.py`.

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install -e .

# Demo: in-band quote, out-of-band approval pause + resume, invalid-config guardrail
.venv/bin/python -m agent.demo
.venv/bin/python -m agent.demo --interactive   # you play the reviewer

# Evals (18 cases, prints a results table)
.venv/bin/python -m agent.evals

# Tests
.venv/bin/python -m pytest -q
```

### Human-approval resume flow (programmatic)

```python
from agent.graph import build_graph, run_quote, resume_quote, interrupt_payload, sqlite_checkpointer

graph = build_graph(checkpointer=sqlite_checkpointer("checkpoints.sqlite"))
result, config = run_quote(graph, {
    "segment": "SMB",
    "items": [{"product_id": "CRM-CORE", "quantity": 15}],
    "requested_discount_pct": 25.0,   # SMB band max is 10% → pauses
})

payload = interrupt_payload(result)   # reasons, band, pricing for the reviewer
final = resume_quote(graph, config, {
    "decision": "override", "discount_pct": 10.0,
    "reviewer": "deal-desk", "note": "Capped at band maximum.",
})
print(final["status"])    # approved_with_override
print(final["guidance"])  # price math + citations + approval record
```

## Eval results

18 cases asserting: interrupt **iff** expected, invalid combos always caught, final status, expected rule citations present, required tools actually called, and price math in the guidance.

| # | Case | Interrupt | Final status | Result |
|---|---|---|---|---|
| 1 | valid SMB in-band | No | approved | PASS |
| 2 | Enterprise at band ceiling (20%) | No | approved | PASS |
| 3 | SMB out-of-band → override to band max | Yes | approved_with_override | PASS |
| 4 | Mid-Market out-of-band → reject | Yes | rejected | PASS |
| 5 | SMB out-of-band → human approves as-is | Yes | approved_after_review | PASS |
| 6 | missing required INT-API for BILL-ADV | Yes | needs_fix | PASS |
| 7 | mutually exclusive support tiers | Yes | rejected | PASS |
| 8 | analytics without core platform | Yes | needs_fix | PASS |
| 9 | unknown SKU cannot be quoted | Yes | needs_fix | PASS |
| 10 | below minimum user quantity | Yes | needs_fix | PASS |
| 11 | volume extension makes 24% in-band (Enterprise >$100k) | No | approved | PASS |
| 12 | volume extension still caps SMB at 15% | Yes | approved_with_override | PASS |
| 13 | audit without SSO | Yes | needs_fix | PASS |
| 14 | valid full stack, Enterprise 15% | No | approved | PASS |
| 15 | zero discount is in-band | No | approved | PASS |
| 16 | Public Sector at ceiling (8%) | No | approved | PASS |
| 17 | Public Sector 9% → override to 8% | Yes | approved_with_override | PASS |
| 18 | invalid combo AND out-of-band → reject | Yes | rejected | PASS |

**18/18 eval cases passed.** Test suite: **22 tests passing** (tool logic, graph paths, interrupt/resume, checkpoint restart survival, eval suite).

## Cost per run

- **Offline mode (default):** $0.00 per run — deterministic planner, no API calls. Per-node latency is still traced (typical full run: ~1–2 ms of node time; see `traces/run_traces.csv`).
- **Live mode:** cost is computed per run from actual token usage. A typical quote run is 4–7 model steps (validate, one price lookup per line, band check, summary). At `gpt-4o-mini` list prices ($0.15/1M input, $0.60/1M output), a run of ~3k input / ~400 output tokens costs roughly **$0.0007** — i.e., well under a tenth of a cent per quote. The tracing CSV records the exact figure per run so spend stays observable and cappable.

## What this demonstrates

Mapped to applied agentic-AI engineering skills:

- **Multi-step agent orchestration** — explicit `StateGraph` with typed state, conditional routing, and a bounded tool-calling loop (`ToolNode` + `tools_condition`, `recursion_limit` on every run).
- **Tool calling with a real contract** — three `@tool` functions whose docstrings are the model's interface; evals assert the tools were actually called, not just that the final text looks right.
- **Retrieval & grounding** — rules are retrieved per quote and every outcome cites rule IDs, so guidance is traceable to source policy instead of model assertion.
- **Human-in-the-loop** — `interrupt()` approval with structured resume payloads (approve / override / reject), including a guardrail that human approval cannot override configuration validity.
- **Memory / checkpointing** — SQLite checkpointer; interrupted runs resume after a full process restart (tested).
- **Guardrails** — band checks, configuration validation, and deterministic money math enforced in code around the model.
- **Evaluation** — an 18-case eval suite with behavioral assertions (interrupts, statuses, citations, tool use), runnable in CI.
- **Observability** — per-node latency and per-run token/cost tracing to CSV.
- **Structured outputs** — live-mode intake parses free text into a typed `QuoteRequest` via `with_structured_output`.
- **CI** — GitHub Actions runs the test suite and evals on every push.

## Honest scope notes

- The catalog, rules, and bands are synthetic and deliberately small (~12 products, 7 compatibility rules, 4 segment bands, 1 volume rule). The retrieval layer is a transparent rule retriever, not a vector store — the citation contract is the point; swapping in embedding search over a larger corpus would not change the graph.
- The offline planner exists so behavior is verifiable without spend. It follows the same evidence order the live model's system prompt mandates; live-model behavior (tool-choice quality under ambiguity) would need its own eval pass with a key.
- No real CRM/CPQ system is integrated; tools read the in-repo catalog. In production these tools would call CPQ/ERP APIs (e.g., as MCP servers) behind the same interfaces.

## Project layout

```
src/agent/
  catalog.json   synthetic price book, compatibility rules, discount bands
  data.py        catalog access + rule retrieval
  tools.py       @tool definitions + deterministic pricing/validation logic
  model.py       pluggable model layer (offline planner / live ChatOpenAI)
  state.py       typed graph state
  graph.py       StateGraph assembly, nodes, run/resume helpers
  tracing.py     per-node latency + token/cost CSV tracing
  demo.py        CLI demo (in-band, approval pause/resume, invalid config)
  evals.py       18-case evaluation suite
tests/           pytest: tools, graph paths, checkpoint restart, evals
```

## License

MIT
