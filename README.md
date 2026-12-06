# Autonomous Research Agent with LangChain, LangGraph & Groq

An autonomous research agent built with LangGraph's ReAct framework. Given a research question, it plans sub-questions, searches the web, ArXiv and Wikipedia, optionally condenses long results with a summarizer tool, and writes a structured, cited report.

This version extends the original workshop notebook with:

1. **A model comparison** across three Groq-hosted LLMs.
2. **A rewritten system prompt** that improves search strategy and citation quality.
3. **A fourth tool, `summarize_text`**, that condenses long tool output.
4. **Context trimming** so the agent fits within Groq free-tier token limits.
5. **An evaluation harness** that records speed, tool use and citation grounding.

---

## Architecture

```
User query
    |
    v
LangGraph ReAct agent (ChatGroq) <---- system prompt (research methodology + citation rules)
    |   ^
    |   |  tool results (trimmed before each model call)
    v   |
ToolNode ---> web_search (Tavily)
         ---> arxiv_academic_search (ArXiv)
         ---> wikipedia_search (Wikipedia)
         ---> summarize_text (small LLM summarizer)
    |
    v
Structured report: Executive Summary, Key Findings, Evidence, Limitations, References
```

## Tools

| Tool | Source | Used for |
|---|---|---|
| `web_search` | Tavily (`max_results=3`) | Recent news, benchmarks, real-world usage |
| `arxiv_academic_search` | ArXiv (`top_k_results=2`) | Papers, methods, state of the art |
| `wikipedia_search` | Wikipedia (`top_k_results=1`) | Definitions, history, background |
| `summarize_text` | `openai/gpt-oss-20b` (custom `@tool`) | Condense long results into at most 8 bullets, keeping numbers and URLs |

Search result sizes were reduced from the workshop defaults to stay under free-tier token caps.

## Setup

**Requirements**

```
langchain-groq
langchain-community
langchain-tavily
langgraph
arxiv
wikipedia
pandas
requests
```

**API keys** (Colab Secrets or environment variables):

- `GROQ_API_KEY`
- `TAVILY_API_KEY`

In Colab, add both under the key icon in the sidebar, enable notebook access, and load them at the top of the notebook:

```python
import os
from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
os.environ["TAVILY_API_KEY"] = userdata.get("TAVILY_API_KEY")
```

**Run order**

1. LLM cell
2. Tools cell
3. Summarizer cell (redefines `tools` with 4 tools and builds `tool_node`)
4. System prompt cell (defines `SYSTEM_PROMPT`, the trim hook and `build_agent`)
5. `run_research` cell (defines `MAX_STEPS`)
6. `MODELS` / `make_llm` cell
7. `run_quiet` cell and the comparison loop

## System prompt design

The original prompt described the tools and the report format. The new single prompt adds:

- **Explicit planning**: break the question into 2 to 4 sub-questions before searching.
- **Search discipline**: short keyword queries, never repeat a query, rephrase when results are weak, stop after at most 8 tool calls.
- **Condensing rule**: call `summarize_text` after any search returning more than about 1,000 characters.
- **Strict citation rules**: cite only URLs or IDs that appear verbatim in tool output, write "(no URL retrieved)" otherwise, never use placeholders, and include numbers only if they appear in a tool result.
- **Honesty about gaps**: flag uncertainty and contradictory sources.

## Context trimming

Groq's free tier enforces per-minute token limits, and a ReAct agent re-sends its full history on every step. A `pre_model_hook` truncates each old tool result to a maximum number of characters (2000 by default) in what the model sees, while leaving the stored message history intact.

## Experiment

**Models tested** (all on Groq):

| Model | Notes |
|---|---|
| `openai/gpt-oss-120b` | Baseline from the workshop |
| `openai/gpt-oss-20b` | Smaller model of the same family |
| `qwen/qwen3.8-27b` | Different model family; run with `max_tokens=900` because of a 1000 output-tokens-per-minute account limit |

`openai/gpt-oss-safeguard-20b` was also tried as an alternative third model and rejected (see Results).

**Queries**

1. What are the main approaches to reducing hallucinations in LLMs, and what is the latest evidence on how well they work?
2. Explain retrieval-augmented generation and summarize recent research on improving it.

**Metrics** (recorded by `run_quiet`)

- `seconds`: wall-clock time
- `tool_calls` and `summarizer_calls`: how the agent used its tools
- `report_chars`: length of the final report
- `urls_cited`: URLs in the final report
- `urls_grounded`: cited URLs that actually appeared in a tool result (a proxy for non-fabricated citations)
- `placeholders`: whether the report contains text such as `xxxx` or "omitted"
- `error`: any API error

## Results

Final run, single system prompt:

| Model | Query | Seconds | Tool calls | Summarizer calls | Report chars | URLs cited | URLs grounded | Error |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 1 (hallucinations) | 40.8 | 5 | 0 | 5389 | 4 | 3 | none |
| gpt-oss-120b | 2 (RAG) | 53.2 | 4 | 0 | 5377 | 4 | 3 | none |
| gpt-oss-20b | 1 (hallucinations) | 137.0 | 0 | 0 | 0 | 0 | 0 | 400 `tool_use_failed` |
| gpt-oss-20b | 2 (RAG) | 116.2 | 11 | 1 | 4382 | 2 | 2 | none |
| qwen3.8-27b | 1 (hallucinations) | 222.3 | 14 | 2 | 4059 | 0 | 0 | none |
| qwen3.8-27b | 2 (RAG) | 130.2 | 8 | 1 | 3791 | 0 | 0 | none |

Qwen was run with `max_tokens=900` (its account limit is 1000 output tokens per minute) and tool output trimmed to 800 characters, versus 4096 and 2000 for the GPT-OSS models. An earlier attempt with `max_tokens=1500` failed instantly with an HTTP 429 (see Finding 5).

### Findings

**1. The prompt rewrite removed fabricated-citation placeholders.**
Runs with the original prompt produced reports containing placeholder identifiers (for example `arXiv:2305.12345` and `arxiv.org/abs/xxxx.xxxxx`), inconsistent IDs for the same paper across runs, and in one case the statement "All URLs omitted for brevity". After adding the citation rules, no report contained placeholders. Those earlier runs were not scored with the grounded-URL metric, so this comparison is qualitative.

**2. Citations are better but not fully reliable.**
For `gpt-oss-120b`, 6 of 8 cited URLs (75%) appeared in tool output. The remaining URLs may have been altered or invented, so citations still need manual spot-checking. `gpt-oss-20b` had 2 of 2 grounded on its single completed run, which is too small a sample to conclude anything.

**3. Larger model, more reliable tool use.**
`gpt-oss-120b` completed both queries with 4 to 5 tool calls each. `gpt-oss-20b` failed one query because it emitted a malformed tool name (`summarize_text<|channel|>commentary`, a leak of internal chat-format tokens) and on another attempt called a non-existent `wiki_search`. It also took more steps on the query it completed (11 tool calls).

**4. The summarizer tool was rarely used.**
The prompt asks for it but does not force it. `gpt-oss-120b` never called it, `gpt-oss-20b` called it once, and Qwen called it three times across its two runs (2 and 1), making Qwen the most frequent user. Context trimming already keeps results short, which reduces the incentive to summarize. This experiment does not show that the summarizer improved results, only that some models choose to use it.

**5. Qwen completed both queries once its output limit was respected.**
Qwen's first attempts failed instantly with an HTTP 429. The full error showed the cause: its output-tokens-per-minute (OTPM) limit on this account is **1000**, while the request asked for `max_tokens=1500`. Earlier attempts at 4096 and 2500 failed for the same reason, and were initially misattributed to oversized input. With `max_tokens=900` both queries ran, using more steps than the GPT-OSS models (14 and 8 tool calls) and taking 222 s and 130 s.

**6. Qwen's reports contain no URLs, so the citation metric cannot score them.**
Both Qwen reports have `urls_cited = 0`, so there is nothing to ground-check. Possible reasons are that the references list names sources without links, or that the 900-token cap truncated the report before the references section (the reports are 4059 and 3791 characters, shorter than the GPT-OSS reports). This should be confirmed by reading the end of each report. The fact that no placeholders appear is not evidence of good citations here, since there are no citations to inspect.

**7. `gpt-oss-safeguard-20b` is unsuitable for agents.**
In an earlier run it failed both queries with `tool_use_failed` validation errors, which is consistent with a model built for safety classification rather than tool calling.

## Limitations

- Only two queries and one run per model and query, so results are noisy and not statistically meaningful.
- Groq free-tier limits (tokens per minute, output tokens per minute) shaped the design and forced Qwen to run with a much smaller output budget.
- `urls_grounded` checks that a URL appeared in tool output, not that the source supports the claim made in the report.
- Models were not run under identical settings: Qwen used `max_tokens=900` and 800-character tool trimming, the GPT-OSS models used 4096 and 2000. Qwen's comparison with the others is therefore not like-for-like, and its shorter reports may reflect the lower token cap.
- The summarizer uses a separate model call, which adds latency and consumes extra tokens.

## Possible next steps

- Re-run Qwen on a paid Groq tier (or with a higher output limit) so it can use the same settings as the other models and produce complete, cited reports.
- Force summarization by wrapping each search tool so its output is condensed automatically before the agent sees it.
- Add more queries and repeat runs to measure variance.
- Verify citations by checking a sample of links by hand.
- Replace the deprecated `create_react_agent` import with `from langchain.agents import create_agent` (the current code works but emits a deprecation warning).

## Notes

- The notebook originally referred to DuckDuckGo search in its description; the code uses Tavily.
- If you change the summarizer model, make sure the model ID is available to your key: list available models with `GET https://api.groq.com/openai/v1/models`.
