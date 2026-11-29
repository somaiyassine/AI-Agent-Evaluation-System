# AI Agent Evaluation System

A customer-support **refund agent** built with LangChain, plus an evaluation suite that scores it with [DeepEval](https://github.com/confident-ai/deepeval) across seven metrics: from "did it call the right tools with the right arguments?" to "was its plan any good?".

The agent runs on **Groq** (`openai/gpt-oss-120b`), and the evaluations use **Gemini** (`gemini-3.5-flash-lite`) as the LLM judge.

## How it works

### The refund agent (`agent/`)

The agent handles refund requests by following the rules in its system prompt ([agent/prompts.py](agent/prompts.py)):

1. Identify the customer by username. Never guess one; ask if it's missing.
2. Look up the customer's purchase history.
3. Refund only items the customer actually bought **and** asked to return.
4. Refuse refunds for purchases older than 30 days (or dated in the future).
5. End by telling the customer either that a refund ticket for amount X was issued, or why no refund is possible.

It has four tools ([agent/tools.py](agent/tools.py)):

| Tool | Purpose |
|---|---|
| `get_user_purchase_history(user)` | Returns the user's purchases, or a "no username found" status |
| `get_today_date()` | Today's date (ISO format), used for the 30-day check |
| `calculate_right_refund(user, items)` | Sums the prices of the requested items |
| `issue_refund_ticket(user, refund_amount)` | Issues the refund ticket (mocked) |

Every reply goes through a structured-output tool, `reply_to_customer` ([agent/objects.py](agent/objects.py)). It carries the `answer` text and a `conversation` flag that is set to `False` once a final refund decision has been given. Customer data is a mock in-memory dictionary ([agent/data.py](agent/data.py)).

| File | Contents |
|---|---|
| [agent/agent.py](agent/agent.py) | Builds the agent (`create_agent` + `InMemorySaver`) and has an interactive `run_conversation()` loop |
| [agent/models.py](agent/models.py) | The LLM the agent runs on (Groq) |
| [agent/prompts.py](agent/prompts.py) | System prompt with the refund policy |
| [agent/tools.py](agent/tools.py) | The four tools |
| [agent/objects.py](agent/objects.py) | Pydantic schemas (`reply_to_customer`, `PurchaseItem`) |
| [agent/data.py](agent/data.py) | Mock users and purchases |

### The evaluations (`evaluations/`)

[evaluations/dataset.py](evaluations/dataset.py) defines 7 goldens. Each one has a user input, the expected outcome and the expected tool calls. Together they cover:

- a full refund of several items
- a partial refund (one of two items)
- an information-only request (no ticket should be issued)
- an invalid username
- an item older than 30 days
- a mix of an eligible item and an expired one
- an item the user never bought

The metrics:

| Metric | Script | What it checks | Threshold |
|---|---|---|---|
| Task Completion | [task_completion.py](evaluations/task_completion.py) | Did the agent accomplish the refund task correctly? (trace-based) | 0.8 |
| Step Efficiency | [step_efficiency.py](evaluations/step_efficiency.py) | Did it avoid unnecessary steps? (trace-based) | 0.8 |
| Plan Quality | [plan_quality.py](evaluations/plan_quality.py) | Was its plan sensible? (trace-based) | 0.8 |
| Plan Adherence | [plan_adherence.py](evaluations/plan_adherence.py) | Did it follow its own plan? (trace-based) | 0.8 |
| Tool Correctness | [tool_correctness.py](evaluations/tool_correctness.py) | Were the expected tools called? | 0.8 (0.9 in `eval_all`, which also compares input parameters) |
| Argument Correctness | [argument_correctness.py](evaluations/argument_correctness.py) | Were the tool arguments right? | 0.8 (no threshold in `eval_all`) |
| Answer Correctness (G-Eval) | [answer_correctness.py](evaluations/answer_correctness.py) | Does the final answer reach the same conclusion as the expected output? | 0.8 |

[evaluations/eval_all.py](evaluations/eval_all.py) runs **all seven metrics in a single pass**. It invokes the agent once per golden, uses the captured trace for the four agentic metrics, and reuses the same responses for the three single-turn metrics.

[evaluations/model.py](evaluations/model.py) sets up the judge model. It is a `GeminiModel` subclass with a client-side rate limiter (12 requests/min, under the free tier's 15 RPM). A Groq-based judge is also included, but it isn't used: Groq's free tier caps at 8k tokens/min, and trace-based judge prompts are bigger than that.

## Setup

Requirements: Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your-groq-key        # used by the agent
GOOGLE_API_KEY=your-gemini-key    # used by the evaluation judge

# Judge calls are rate-limited, so queued tasks need more than DeepEval's default 180s
DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE=600
DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE=600
```

## Usage

### Run every evaluation

```bash
uv run python evaluations/eval_all.py
```

### Run a single metric

```bash
uv run python evaluations/task_completion.py
uv run python evaluations/tool_correctness.py
# ...and so on for the other scripts in evaluations/
```

DeepEval writes the results of the latest run to `.deepeval/`.

### Chat with the agent

The `run_conversation()` call at the bottom of [agent/agent.py](agent/agent.py) is commented out. Uncomment it, then run:

```bash
uv run python agent/agent.py
```

Try usernames from [agent/data.py](agent/data.py), such as `user123` or `user126`.

## Notes

- **The results depend on the date.** The 30-day rule is checked against the real current date (`get_today_date`), but the mock purchase dates are fixed (mostly October 2026). As time passes, goldens that expect a refund to be issued will start to fail. To keep them valid, update the dates in [agent/data.py](agent/data.py) or make `get_today_date` return a fixed date.
- To use a different model for the agent, edit [agent/models.py](agent/models.py) (a Gemini option is commented out there). To use a different judge, edit [evaluations/model.py](evaluations/model.py).
- The refund ticket tool is mocked. No real payment system is involved.

## Project structure

```
.
├── agent/            # The refund agent (model, prompt, tools, mock data)
├── evaluations/      # DeepEval dataset, judge model, and metric scripts
├── src/              # Package scaffold (uv)
├── pyproject.toml
└── .env              # API keys (not committed)
```
