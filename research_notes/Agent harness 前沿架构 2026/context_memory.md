# Context Engineering, Context Management & Memory Architectures in Agent Harnesses (state as of Dec 2026)

> Scope note: these notes focus on 2025 through Dec 2026. Older material is marked **[background]**. Model names such as Claude Opus 5.5, Sonnet 5.5, Fable 5.x, Mythos 5.x, and OpenAI "gpt-6.2-astra" appear exactly as they do in the Dec 2026 docs I fetched. I report them as observed and did not verify them independently. Items marked "(search-summary only)" came from search-result snippets or summaries, not a page I read in full.

---

## 1. What "context engineering" is, and its core principles (Anthropic, Manus, LangChain, Cognition, Chroma)

### Takeaway
By late 2025 the field agreed on a definition: context engineering means curating the *entire* token set the model sees at every inference step (system prompt, tools, examples, history, retrieved data), treating it as a finite "attention budget" that suffers from "context rot". In practice the harness designs around four operations: write/offload, select/retrieve just in time, compress, and isolate. Production teams (Manus, OpenAI Codex) also design everything around keeping an append-only prefix that the KV cache can reuse.

### Cited Findings
**Anthropic, "Effective context engineering for AI agents" (Sep 29, 2025; Applied AI team: Rajasekaran, Dixon, Ryan, Hadfield)**
- Prompt engineering is about writing instructions. Context engineering is about curating the full set of tokens present during inference, and the curation happens again every time the harness decides what to pass to the model — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- "Context rot": recall accuracy drops as the token count grows. Context is finite with diminishing returns, and each token depletes an "attention budget". Because n tokens form n² pairwise relationships, degradation is gradual, not a cliff — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- System prompts should sit at the "right altitude": neither brittle hard-coded if-else logic nor vague guidance. Start minimal and add instructions in response to observed failures. Use a small set of diverse canonical examples rather than an exhaustive list of edge cases — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Tools should be self-contained, robust to errors, minimally overlapping, and token-efficient in what they return. "If a human can't clearly pick the tool, the agent can't either" — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Just-in-time retrieval: keep lightweight identifiers (paths, queries, links) in context and load the data at runtime. Claude Code uses `head`/`tail` on large data. Claude Code is a hybrid: CLAUDE.md loads up front, and glob/grep retrieve files just in time. The default advice is "do the simplest thing that works" — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

**Manus, "Context Engineering for AI Agents: Lessons from Building Manus" (Jul 18, 2025; Yichao "Peak" Ji)**
- KV-cache hit rate is "the single most important metric for a production-stage AI agent". The average input:output token ratio is about **100:1**. With Claude Sonnet, cached input cost **$0.30/MTok** versus **$3/MTok** uncached, a 10x difference — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- Keep the prefix stable: a timestamp at the start of the system prompt breaks the cache. Keep context append-only. Serialize deterministically, since JSON key order may not be stable. Mark cache breakpoints explicitly, at least at the end of the system prompt. When self-hosting on vLLM, enable prefix caching and route with session IDs — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- **Mask, don't remove.** Don't add or remove tools mid-loop: that invalidates the cache and leaves earlier references pointing at undefined tools. Instead, a state machine masks token logits. Three prefill modes are used (Hermes format): Auto, which prefills `<|im_start|>assistant`; Required, which prefills up to `<tool_call>`; and Specified, which prefills up to the start of the function name. Tool names share prefixes (`browser_`, `shell_`) so a whole group can be masked at once — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- **File system as context.** Windows of "128K tokens or more" are often not enough, so the file system serves as unlimited, persistent external memory. Compression should be *restorable*: drop page content but keep the URL, or drop a document but keep its sandbox path — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- **Recitation.** A typical task takes about **50 tool calls**. The agent rewrites a `todo.md` to push the global plan into the recent end of the context, which counters goal drift and "lost-in-the-middle" effects — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- **Keep the wrong stuff in.** Failed actions and stack traces stay in context so the model updates its beliefs, and error recovery is called "a clear indicator of true agentic behavior". **Don't get few-shotted**: repetitive action and observation patterns make the agent fall into a rhythm (the 20-resume example). Add structured variation in templates, phrasing, and ordering — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

**LangChain, "Context Engineering for Agents" (Jul 2, 2025)**
- Four buckets:
  - **Write**: scratchpads, plus memories in the style of Reflexion, Generative Agents, ChatGPT, Cursor, and Windsurf.
  - **Select**: CLAUDE.md and rules files, embeddings or knowledge graphs, and RAG over tool descriptions, which the cited papers say improves tool-selection accuracy "3-fold".
  - **Compress**: Claude Code's "auto-compact" at 95% of the window, and trimming or pruning, for example with Provence.
  - **Isolate**: multi-agent setups (Anthropic's researcher uses up to 15x more tokens than chat), sandboxes (HF CodeAgent), and state-object fields hidden from the LLM.
  — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)
- Context failure modes, citing Drew Breunig:
  - **poisoning**: a hallucination enters the context
  - **distraction**: the context overwhelms the training
  - **confusion**: superfluous context influences the response
  - **clash**: parts of the context disagree
  — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)
- Quotes Cognition calling context engineering the "#1 job of engineers building AI agents" — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)

**Cognition, "Don't Build Multi-Agents" (Jun 12, 2025; Walden Yan)**
- Principle 1: "Share context, and share full agent traces, not just individual messages". Principle 2: "Actions carry implicit decisions, and conflicting decisions carry bad results" — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- In the Flappy Bird example, parallel subagents produced a Mario-like background and a mismatched bird. The default recommendation is a single-threaded linear agent. For very long tasks, a separate LLM compresses history into "key details, events, and decisions". The post calls this "hard to get right", and Cognition fine-tuned smaller models to do it — [Cognition](https://cognition.com/blog/dont-build-multi-agents)

**Chroma, "Context Rot" (Jul 14, 2025; Hong, Troynikov, Huber)**: empirical basis for "context rot"
- Across 18 LLMs (including GPT-4.1, Claude 4, Gemini 2.5, and Qwen3), "model performance varies significantly as input length changes, even on simple tasks" — [Chroma](https://www.trychroma.com/research/context-rot)
- "Even a single distractor reduces performance". Lower needle-question similarity degrades faster with length. "Structural coherence consistently hurts model performance": shuffled haystacks beat coherent ones — [Chroma](https://www.trychroma.com/research/context-rot)
- On LongMemEval, focused prompts (about 300 tokens) scored "significantly higher" than full prompts (about 113k tokens) across all models — [Chroma](https://www.trychroma.com/research/context-rot)

**OpenAI Codex (Jan 23, 2026)**: the same principles at OpenAI
- "Cache hits are only possible for exact prefix matches within a prompt." Codex appends new developer or user messages for permission or cwd changes instead of editing earlier messages. One past bug caused cache misses because MCP tools were not enumerated "in a consistent order" — [OpenAI, Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/)

### Inferences
- The principles fall into two layers. (a) *Attention hygiene*: small, high-signal context, just-in-time retrieval, and recitation, motivated by context rot. (b) *Cache hygiene*: stable prefix, append-only history, deterministic serialization, and masking tools instead of removing them, motivated by economics. The two pull against each other, because aggressive pruning helps attention but breaks the cache. Much 2026 harness design is about managing that tension (see Q6).
- "File system as memory" is the one idea every source shares: Manus, Anthropic (NOTES.md, memory tool), LangChain Deep Agents, Cursor, and Claude Code all converge on it. Restorable compression (keep a pointer, drop the payload) is the common rule.

### Gaps
- Manus's follow-ups after July 2025, such as Peak Ji's later talks on "compaction vs summarization" thresholds, were not verified this session.
- Cognition's posts after June 2025 (for example on context anxiety or fast context retrieval) were not fetched. The 2025 post itself has no addenda, per its page.
- I did not verify Google ADK's context-engineering design (sessions, working context, context caching).

---

## 2. Compaction, context editing, memory tools, and server-side compaction APIs (Claude, OpenAI, others)

### Takeaway
By Dec 2026 both major API vendors ship **server-side compaction** as a first-class API primitive. Anthropic offers two beta variants: threshold-triggered compaction (`compact_20260112`) and on-demand signed summaries (`compact-2026-09-04`). Rule-based **context editing** clears old tool results and thinking blocks, and a stable client-side **memory tool** persists files across sessions. OpenAI's Responses API returns an opaque **encrypted compaction item**, either automatically (`compact_threshold`) or through a stateless `/responses/compact` endpoint. Its Sept 2026 Agents API compacts automatically. Frameworks such as LangChain Deep Agents and Claude Code layer offloading, summarization, and selective re-injection on top.

### Cited Findings
**Anthropic: context editing (beta header `context-management-2025-06-27`)**
- The docs now say server-side compaction is "the primary strategy" for most use cases. Context editing is for finer-grained control. Edits run server-side before the prompt reaches Claude, and the client keeps the full unmodified history — [Claude docs: Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- `clear_tool_uses_20250919` clears the oldest tool results first and replaces each with a placeholder. Defaults: `trigger` at 100,000 input tokens (or a count of tool uses), `keep` 3 tool uses, `clear_at_least` off, `exclude_tools`, and `clear_tool_inputs: false` — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- `clear_thinking_20251015` has `keep` default `{thinking_turns: 1}` or `"all"`, and it must be listed first in `edits`. Newer models (Opus 4.5+, Sonnet 4.6+, Haiku 5.5+, Fable/Mythos) keep all prior thinking by default when the strategy isn't used — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- The response reports `context_management.applied_edits` (for example `cleared_tool_uses: 8, cleared_input_tokens: 50000`). `count_tokens` returns both the pre-clearing and post-clearing counts — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- When paired with the memory tool, Claude gets an automatic warning to save important information to memory before tool results are cleared — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- Results from the launch announcement (Sep 2025, Anthropic's own numbers):
  - On an internal agentic-search eval, memory tool plus context editing improved performance by **39%** over baseline, and context editing alone by **29%**.
  - In a **100-turn web search** eval, context editing let workflows complete that would otherwise fail and cut token consumption by **84%**.
  - These are separate experiments. I confirmed the figures through search snippets of [anthropic.com/news/context-management](https://www.anthropic.com/news/context-management); a direct fetch of the redirect target returned 404.

**Anthropic: compaction at a token threshold (beta `compact-2026-01-12`, edit `compact_20260112`)**
- Default `trigger` is 150,000 input tokens, the minimum is 50,000, and `input_tokens` is the only trigger type. `pause_after_compaction` returns `stop_reason: "compaction"` so the client can reinsert recent turns. `instructions` *replaces* the default summarization prompt entirely — [Claude docs: Compaction at a token threshold](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)
- The output is a `{"type":"compaction","content":"..."}` block, and the API ignores all content before it on later requests. Thinking blocks before the block are not carried forward — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)
- Billing: `usage.iterations` lists a separate `compaction` iteration (example: 180,000 in / 3,500 out) alongside the `message` iteration. Top-level usage excludes compaction, and re-sending an old block costs no extra compaction — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)
- Caching advice: put `cache_control` on the compaction block, and put a separate breakpoint at the end of the system prompt so a compaction only writes the new summary to the cache — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)
- Supported models range from Opus 4.6 and Sonnet 4.6 up through the Opus/Sonnet/Haiku 5.5 and Fable/Mythos 5.x families. It works with "message threads" (`message-threads-2026-08-12`) only in the form `pause_after_compaction: true` without `instructions`. Threads are append-only, so after compaction you start a new thread — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)

**Anthropic: compaction on demand (beta `compact-2026-09-04`, top-level `compaction: {"type":"summarize"}`)**, which the docs recommend "wherever it is available"
- The app decides when. The response is a single **signed** `compaction` block (`content` plus `signature`) with `stop_reason: "compaction"`. The block must go *first* in `messages` and replace exactly the summarized messages. Otherwise the API returns errors such as `compaction_block_misplaced`, `compaction_signature_invalid`, or `compaction_content_mismatch` — [Claude docs: Compaction on demand](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)
- Variants: keep recent turns verbatim, compact **in the background** while the conversation continues, and "compact again", which summarizes the old summary plus everything after it. `instructions` can be up to 16,384 chars. The summarizer reads tool definitions but never runs tools — [Claude docs: Compaction overview](https://platform.claude.com/docs/en/build-with-claude/compaction); [on demand](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)
- Limits:
  - It can't be combined with `context_management` on the same request.
  - Images, documents, `container_upload` blocks, and fetched URLs in the summarized range are lost.
  - Mid-conversation `role:"system"` instructions and per-message effort levels in the summarized range stop applying.
  - The SDK tool runner exposes `compact_before_next_turn()`.
  — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)
- Earlier client-side SDK compaction (`compaction_control`) is deprecated; Python removed it in v1.0. It defaulted to a 100,000-token threshold and a five-section summary prompt (Task Overview, Current State, Important Discoveries, Next Steps, Context to Preserve). It could fire too early when server-side tools inflated `cache_read_input_tokens` (example: 334,400 counted against about 63,000 real) — [Claude docs: Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)

**Anthropic: memory tool (`memory_20250818`, now stable, client-side)**
- Claude issues file operations (`view`, `create`, `str_replace`, `insert`, `delete`, `rename`) under `/memories`, and the application runs them against storage it controls. Path-traversal validation is mandatory. It is available on all models and eligible for ZDR — [Claude docs: Memory tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)
- The API auto-injects this system prompt: "IMPORTANT: ALWAYS VIEW YOUR MEMORY DIRECTORY BEFORE DOING ANYTHING ELSE… ASSUME INTERRUPTION: Your context window might be reset at any moment…". `view` truncates files longer than 16,000 chars — [Claude docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)
- Recommended pairing: compaction keeps the active context small, and memory preserves what must survive summarization — [Claude docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)

**OpenAI: Responses API compaction**
- Server-side mode sets `context_management` with `compact_threshold` (examples use 200000). Compaction runs when the rendered token count crosses the threshold, and no separate `/responses/compact` call is needed. The client may drop items before the latest compaction item, but should not prune manually when using `previous_response_id` — [OpenAI docs: Compaction](https://developers.openai.com/api/docs/guides/compaction)
- The compaction item "is opaque and not intended to be human-interpretable" (encrypted) and carries forward prior state and reasoning. The standalone `/responses/compact` is stateless and ZDR-friendly. An explicit `{"type":"compaction_trigger"}` input item compacts on demand. `configuration_update` items (`reasoning.effort`, `text.format`) and `additional_tools` survive compaction — [OpenAI docs](https://developers.openai.com/api/docs/guides/compaction)
- Codex calls `/responses/compact` automatically when `auto_compact_limit` is exceeded. The `type=compaction` item with `encrypted_content` preserves the model's "latent understanding of the original conversation". Codex avoids `previous_response_id` to stay stateless and ZDR-compatible — [OpenAI, Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/)
- **Agents API** (public beta, Sep 10, 2026) runs the Codex harness as a managed service: "automatically compacts earlier context as a session approaches its context limit". It also has subagents with their own contexts, tool search, and programmatic tool calling, with no extra fee beyond tokens and tools — [OpenAI, Introducing the Agents API](https://openai.com/index/introducing-the-agents-api/)

**Frameworks and harnesses**
- **LangChain Deep Agents** (Jan 28, 2026):
  - Tool results over **20,000 tokens** are offloaded to the filesystem and replaced by a path plus a **10-line preview**.
  - At **85%** of the window, older write/edit tool *inputs* are truncated to file pointers.
  - If that isn't enough, a structured summary (intent, artifacts, next steps) replaces history.
  - The complete original messages are written to disk as a "canonical record" the agent can search.
  - Evals include goal retention across summarization and needle recovery from the filesystem.
  — [LangChain](https://www.langchain.com/blog/context-management-for-deepagents)
- **Claude Code** (docs, Dec 2026):
  - After `/compact` or auto-compaction, CLAUDE.md, auto memory, the plan, and skill descriptions are re-injected from disk.
  - It re-reads up to **5** recently modified files; files over 5,000 tokens come back as a path reference only.
  - Invoked skill bodies are re-injected, capped at **5,000 tokens per skill and 25,000 total**.
  - SessionStart hooks matching `compact` can re-inject context.
  - `/compact <focus>`, `/autocompact 500k`, and `/rewind` → "Summarize from here" give manual control.
  - 1M-context models are available, along with a "compaction near 400K on a 1M model" option.
  — [Claude Code docs: context window](https://code.claude.com/docs/en/context-window)
- **Cursor** (Jan 6, 2026): during summarization the agent gets a reference to the chat-history *file*, so it can recover details the summary dropped — [Cursor](https://cursor.com/blog/dynamic-context-discovery)
- In Anthropic's own description, Claude Code compaction keeps architectural decisions, unresolved bugs, and implementation details, discards redundant tool outputs, and continues with the "five most recently accessed files". The advice is to tune the summarizer prompt for recall first, then precision. Tool-result clearing is the "lightest touch" — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

**Counter-evidence: compaction is not free**
- A single-team case study (Aug 18, 2026; Louis-François Bouchard) ran a production AI tutor on Gemini 3.5 Flash with 11–13-turn sessions:
  - Full history reached **92%** memory recall versus **38%** for the compacting preset.
  - Cost was about **$0.11/turn vs $0.24/turn**, even though the compacting preset sent about 41% fewer tokens, because "summarizing rewrites the cached prefix".
  - Capping tool outputs alone cut cost per turn **38%** ($0.189 to $0.117), winning 14 of 15 paired runs.
  - The author warns that the results are noisy and workload-specific.
  - A search-engine summary of the same post reported "100% vs 58%", which conflicts; I used the fetched page's numbers.
  — [Bouchard](https://www.louisbouchard.ai/context-engineering-2026/)

### Inferences
- The API trend runs from client-side summarizers (2025 SDK `compaction_control`) to server-side opaque or signed summaries (2026). Vendors want the summary to carry *latent* state (OpenAI's encrypted items) or to be integrity-checked (Anthropic's signature), and to interact correctly with preserved or encrypted reasoning. Compaction is becoming coupled to model internals, so it is no longer a pure harness concern.
- A defensible 2026 layering, cheapest and least lossy first:
  1. cap or offload tool outputs to files
  2. clear stale tool results and thinking (context editing)
  3. summarize (compaction), keeping recent turns verbatim
  4. persist must-keep facts to memory files or the filesystem record
  5. reset into a fresh context window with a handoff file (see Q4)
- Each compaction or clearing event is a cache write, so thresholds should be set high (for example, Anthropic's default of 150K) and edits batched (`clear_at_least`).

### Gaps
- I didn't find published, vendor-independent benchmarks comparing Anthropic's and OpenAI's compaction quality.
- The OpenAI compaction docs list no supported models and no caching effects.
- The exact per-model default auto-compact thresholds in Claude Code are on a separate page I didn't fetch.
- Google Gemini or ADK compaction and Vertex context caching were not covered.

---

## 3. Progressive disclosure: Agent Skills, tool search and deferred loading, MCP tool-definition bloat, code execution with MCP / "Code Mode"

### Takeaway
Tool and instruction definitions became the largest *static* consumer of context. One five-server MCP setup used about 55K tokens, and Anthropic internally saw 134K before optimization. The 2025–2026 answer is **progressive disclosure**: load only names and descriptions up front, then fetch full definitions, skill bodies, or API files on demand (Skills, tool search with `defer_loading`, MCP-as-filesystem). The alternative is to let the model write **code** against tool APIs so intermediate data never enters context. Reported reductions range from 37% to 98.7%. Vercel's evals are a documented counter-example: always-on compressed docs beat on-demand skills for general framework knowledge.

### Cited Findings
**Agent Skills (Anthropic, Oct 16, 2025; Zhang, Lazuka, Murag)**
- A skill is a folder with a `SKILL.md` whose YAML frontmatter holds `name` and `description`. There are three levels of disclosure: (1) the name and description of every installed skill are pre-loaded into the system prompt, (2) the full SKILL.md is read when the skill is relevant, (3) linked files are loaded "only as needed". Skills can bundle scripts that run without loading the script or data into context — [Anthropic](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)
- Agent Skills were published as an **open standard** (update dated Dec 18, 2025). Security warning: malicious skills could exfiltrate data, so audit them — [Anthropic](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)

**Tool Search Tool and deferred loading (Anthropic, Nov 24, 2025, now stable)**
- 58 tools from five servers consumed about 55K tokens. Anthropic saw "134K tokens before optimization". Tool search gave an "85% reduction in token usage". MCP-eval accuracy rose **Opus 4: 49% → 74%** and **Opus 4.5: 79.5% → 88.1%** — [Anthropic, Advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)
- Mechanics:
  - `tool_search_tool_regex_20251119` and `tool_search_tool_bm25_20251119`.
  - Tools are marked `defer_loading: true`, and at least one tool must stay non-deferred.
  - A search returns `tool_reference` blocks (default 5, `limit` 1–10,000), which the API expands inline.
  - Up to **10,000** deferred tools per request.
  - The guidance says selection accuracy degrades past **30–50 tools**. Use tool search for 10 or more tools, over 10K tokens of definitions, or 200+ tools across MCP servers. Keep the 3–5 most-used tools non-deferred.
  — [Claude docs: Tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)
- Cache-relevant design: "the API excludes deferred tools from the system-prompt prefix". Discovered tools are appended *inline* as `tool_reference` blocks, so the cached prefix survives. A deferred tool can't carry `cache_control`. Custom search (for example embeddings) can return `tool_reference` blocks in an ordinary `tool_result` — [Claude docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)
- **Programmatic Tool Calling** cut average usage from **43,588 to 27,297** tokens (−37%) on complex research tasks. Internal knowledge retrieval went 25.6% → 28.5%, and GIA 46.5% → 51.2%. **Tool Use Examples** raised accuracy on complex parameters from 72% to 90% — [Anthropic, Advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)

**Code execution with MCP (Anthropic, Nov 4, 2025; Adam Jones, Conor Kelly)**
- Two problems: tool definitions overload context, and intermediate results pass through the model (a 2-hour meeting transcript costs about 50,000 extra tokens). The fix is to present MCP servers as a code API in a filesystem tree (for example `./servers/google-drive/getDocument.ts`) or through a `search_tools` tool with a detail-level parameter — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)
- Reported reduction: **150,000 → 2,000 tokens (98.7%)**. Other benefits: filtering in the sandbox (the model sees 5 rows instead of 10,000), loops and conditionals in code, PII tokenization before the model sees data, saving state and functions to files as reusable **skills**. Caveat: this needs secure sandboxing, resource limits, and monitoring — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)

**Cloudflare "Code Mode" (Sep 26, 2025; Kenton Varda, Sunil Pai)**
- "Convert the MCP tools into a TypeScript API, and then ask an LLM to write code that calls that API." The rationale: "LLMs have seen a lot of code. They have not seen a lot of 'tool calls'." Chained calls skip round-trips through the model — [Cloudflare](https://blog.cloudflare.com/code-mode/)
- Code runs in per-snippet V8 isolates through the Worker Loader API, which starts in milliseconds. The sandbox has no `fetch()` or `connect()`. It gets *bindings* to the MCP servers instead, so API keys never reach the model's code. The post reports **no quantitative benchmarks** — [Cloudflare](https://blog.cloudflare.com/code-mode/)

**Cursor "Dynamic context discovery" (Jan 6, 2026; Jediah Katz)**
- MCP tool descriptions are synced to one folder per server, and the agent sees only tool names until it needs more. Long shell and MCP outputs and terminal sessions go to files (read with `tail` and grep). Skills are discovered through grep or semantic search. In an A/B test on runs that called MCP tools, total agent tokens dropped **46.9%** (statistically significant, with high variance) — [Cursor](https://cursor.com/blog/dynamic-context-discovery)

**Claude Code and OpenAI**
- Claude Code loads only MCP tool *names* (120 tokens in the docs example) and skill descriptions (450 tokens) at startup — [Claude Code docs](https://code.claude.com/docs/en/context-window)
- OpenAI's Agents API also ships tool search that "loads relevant tool definitions as needed", plus programmatic tool calling — [OpenAI](https://openai.com/index/introducing-the-agents-api/)

**Counterpoint: Vercel, "AGENTS.md outperforms skills in our agent evals" (Jan 27, 2026; Jude Gao)**
- On Next.js 16 APIs missing from training data, pass rates were:
  - baseline 53%
  - skill (default) 53%
  - skill with explicit instructions 79%
  - **AGENTS.md docs index 100%**
- The skill was never invoked in **56%** of cases. Compressing the docs from about 40KB to 8KB (−80%) kept 100%. Vercel's explanation: passive context removes the decision point and the sequencing problem. Skills still suit vertical, user-triggered workflows.
  — [Vercel](https://vercel.com/blog/agents-md-outperforms-skills-in-our-agent-evals)

### Inferences
- Progressive disclosure trades tokens for a *retrieval decision* the model can get wrong. Vercel's 56% non-invocation rate shows that failure mode clearly. The practical 2026 pattern is hybrid: keep a small, compressed, always-on index (AGENTS.md or CLAUDE.md, skill metadata, tool names) and push bodies and schemas behind on-demand loading.
- Code-mode / programmatic tool calling and tool search solve different halves of the problem. Tool search addresses the *definition* bloat that sits in the prefix. Code execution addresses the *result* bloat in the history. Both keep the cached prefix stable.

### Gaps
- No independent, cross-vendor benchmark of code mode versus direct tool calls was found, and Cloudflare published no numbers.
- I didn't verify any later Cloudflare MCP server that uses code mode.
- Claude Code's own rule for when to switch MCP tools to deferred search (for example a percentage-of-context threshold) was not verified this session.

---

## 4. Long-running agent patterns: multi-context-window workflows, progress files, initializer/worker agents, handoffs, sub-agents as context isolation

### Takeaway
Compaction alone did not make agents productive across many context windows. Anthropic's Nov 2025 harness work showed that the winning pattern is *environment engineering*:
- an initializer session that builds scaffolding (feature list JSON, progress log, `init.sh`, git)
- worker sessions that each make one verified, committed increment and update the handoff artifacts
- sub-agents that return condensed summaries, used as context firewalls

Cognition argues against parallel sub-agents for writing tasks. RL research (context folding) is starting to make branch-and-fold behavior a learned skill.

### Cited Findings
**Anthropic, "Effective harnesses for long-running agents" (Nov 26, 2025; Justin Young)**
- Agents work in discrete sessions without memory, and compaction alone was insufficient: Opus 4.5 in a loop with a high-level prompt fell short of a production-quality web app. Two failure modes: one-shotting until context ran out mid-feature, and later sessions declaring victory early — [Anthropic](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- An **initializer agent** writes `init.sh`, `claude-progress.txt`, and an initial git commit. A **coding agent** works incrementally. They differ *only in the initial user prompt*; the system prompt, tools, and harness are the same — [Anthropic](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- The feature list for the claude.ai clone had **200+ features**, all initially failing, as JSON objects with a `passes` field that agents may only flip. JSON was chosen because models are "less likely to inappropriately alter it than Markdown". Each session does one feature, then commits and updates progress. End-to-end testing through Puppeteer MCP "significantly improved" results; one limitation is that browser-native alert modals are invisible — [Anthropic](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- Session start routine: `pwd`, read git log and progress files, read the feature list and pick the highest-priority unfinished feature, run `init.sh`, and smoke-test before new work. Open question: is a single general agent or specialized agents (QA, cleanup) better? — [Anthropic](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- The memory tool docs codify the same "multisession software development pattern": an initializer session sets up the progress log, feature checklist, and startup-script reference. Later sessions read them first and update the log before ending. A feature is "complete only after end-to-end verification" — [Claude docs: Memory tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)

**Structured note-taking and sub-agents (Anthropic, Sep 2025)**
- Claude Code to-do lists and NOTES.md. Claude playing Pokémon tracked "gained 8 levels toward the target of 10" over "the last 1,234 steps", plus maps and combat notes — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Sub-agents may use "tens of thousands of tokens or more" but return "often 1,000-2,000 tokens" — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Claude Code docs example: a research subagent used **9,890 tokens** in its own window but returned a **420-token** summary to the main context — [Claude Code docs](https://code.claude.com/docs/en/context-window)

**Anthropic multi-agent research system (Jun 13, 2025)**
- An Opus 4 lead with Sonnet 4 subagents "outperformed single-agent Claude Opus 4 by 90.2%". On BrowseComp, "token usage by itself explains 80% of the variance". Agents use about 4x the tokens of chat, and multi-agent systems about 15x — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- The lead saves its plan to Memory because "if the context window exceeds 200,000 tokens it will be truncated". Subagents write output to a filesystem and pass "lightweight references back" to avoid a "game of telephone". Near the limits, agents spawn fresh subagents with clean contexts and hand off continuity — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)

**Cognition's counter-position (Jun 12, 2025)**
- Parallel subagents make conflicting implicit decisions. Prefer a single-threaded agent plus a fine-tuned history-compression model. In June 2025, Claude Code subagents were used mainly to *answer questions*, keeping investigative work out of the main history — [Cognition](https://cognition.com/blog/dont-build-multi-agents)

**Managed or productized multi-window agents (2026)**
- OpenAI Agents API (Sep 10, 2026): the main agent splits work across parallel subagents, "each subagent keeps its own context", and the example config sets `max_concurrent_subagents: 3`. Agents can run "for days" — [OpenAI](https://openai.com/index/introducing-the-agents-api/). Secondary coverage claims a cap of up to six subagents, which conflicts with the official example, and says subagents can't use function tools (search-summary only) — [andrew.ooo](https://andrew.ooo/answers/what-is-openai-agents-api-codex-harness-september-2026/)
- Claude Managed Agents give Claude a persistent memory directory across sessions — [Anthropic, The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)

**Learned branching (research)**
- Context-Folding (arXiv 2510.11967, Oct 2025): the agent "can procedurally branch into a sub-trajectory to handle a subtask and then fold it upon completion", trained end-to-end with **FoldGRPO** process rewards. On Deep Research and SWE tasks it matches or beats ReAct with an active context **10x smaller** and "significantly outperforms" summarization-based context management — [arXiv](https://arxiv.org/abs/2510.11967)

### Inferences
- A sub-agent is the same idea as Manus's restorable compression, applied to a whole sub-task: run it in a disposable window and keep only the result. Context-Folding makes this an RL-trained behavior inside a single model.
- Cognition and Anthropic converge in practice. Isolate for *read and investigate* work, where summaries suffice. Keep *write* decisions in one thread, or coordinate them through shared artifacts (feature JSON, git, progress files) rather than message passing.
- Handoff artifacts work best when they are structured and tamper-resistant: JSON with one mutable field, git history, and an executable `init.sh`. Free-form notes alone were not enough.

### Gaps
- No quantitative before/after numbers were published for the initializer/worker harness. It is qualitative.
- I didn't fetch Anthropic's later 2026 long-running-harness posts, such as the reported planner/generator/evaluator harness or the parallel-Claude C-compiler experiment. The search also surfaced only secondary claims about Managed Agents "Memory" (public beta Apr 23, 2026 per [usewire.io](https://usewire.io/blog/anthropic-managed-agents-memory-context-engineering/), search-summary only).

---

## 5. Agent memory systems and research (MemGPT/Letta, Mem0, Zep, A-MEM, sleep-time compute, ACE, learned context management)

### Takeaway
Memory research split into four directions:
- (a) **external memory stores** with extraction, consolidation, and retrieval (Mem0, Zep/Graphiti temporal KG, A-MEM Zettelkasten links)
- (b) **offline consolidation** (Letta's sleep-time compute, Anthropic's "dreaming")
- (c) **evolving context playbooks** (ACE) instead of weight updates
- (d) **RL-learned context management**, where the policy decides when to fold, summarize, or evict (Context-Folding, AgentFold, MEMENTO, ACM)

Anthropic's Nov 2026 "components of agent memory" post gives a production taxonomy with measured gains: transcripts, then notes, then wiki-like representations, then a small injected layer.

### Cited Findings
**[background] MemGPT (2023)**: OS-style virtual context management, paging between in-context "main memory" and external storage. It is the lineage for Letta and for Anthropic's sleep-time citation — [arXiv 2310.08560](https://arxiv.org/abs/2310.08560) *(not re-fetched this session; cited as background only)*

**Sleep-time compute (Lin, Snell, Wang, Packer, Wooders, Stoica, Gonzalez; Apr 17, 2025)**
- Models "think" offline about a context before queries arrive. This cuts the test-time compute needed for the same accuracy by **~5x** on Stateful GSM-Symbolic and Stateful AIME. Scaling sleep-time compute adds up to **+13%** and **+18%** accuracy respectively. Amortizing across related queries cuts average cost per query **2.5x**. Efficacy correlates with how predictable the query is — [arXiv 2504.13171](https://arxiv.org/abs/2504.13171)

**Mem0 (Chhikara et al.; Apr 28, 2025)**
- Dynamically extracts, consolidates, and retrieves salient facts; Mem0g adds graph memory. On LOCOMO: **26%** relative improvement on LLM-as-judge versus OpenAI memory, **91% lower p95 latency** and **>90% token-cost savings** versus full context, and the graph variant about 2% higher overall — [arXiv 2504.19413](https://arxiv.org/abs/2504.19413)

**Zep / Graphiti (Rasmussen et al.; Jan 20, 2025)**
- A "temporally-aware knowledge graph engine". On DMR: **94.8% vs 93.4%** (MemGPT). On LongMemEval: accuracy up to **+18.5%** and response latency **−90%** versus baselines — [arXiv 2501.13956](https://arxiv.org/abs/2501.13956)

**A-MEM (Xu et al.; Feb 17, 2025; NeurIPS 2025)**
- Zettelkasten-style notes with structured attributes (context, keywords, tags), dynamic linking, and "memory evolution", where new memories update the representations of older ones. The abstract claims superiority over SOTA across six foundation models but gives no numbers — [arXiv 2502.12110](https://arxiv.org/abs/2502.12110)

**ACE, Agentic Context Engineering (Zhang et al.; Oct 6, 2025; ICLR 2026)**
- Contexts as "evolving playbooks" maintained through generation, reflection, and curation with "structured, incremental updates". It targets **brevity bias** (dropping domain insights for concise summaries) and **context collapse** (iterative rewriting erodes detail) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- **+10.6%** on agents and **+8.6%** on finance. On AppWorld it matches the top-ranked production agent overall and beats it on test-challenge "despite using a smaller open-source model" — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)

**Anthropic, "The components of agent memory" (Nov 6, 2026; Lance Martin)**
- Hierarchy:
  1. **transcripts**: a searchable event log
  2. **memory notes**: written by Claude
  3. **memory representations**: for example wikis
  4. **injected context**: loaded every session

  **"Dreaming"** is offline reflection over logs that fixes notes, builds wikis, and promotes notes into injected context; it cites sleep-time compute. Claude Code auto memory injects only "the first 200 lines or 25 KB" of `MEMORY.md`, which acts as an index — [Anthropic](https://www.anthropic.com/research/components-of-agent-memory)
- CL-Bench database task, mean reward without memory → with memory:
  - Opus 5.5: 0.655 → 0.838
  - Sonnet 5.5: 0.644 → 0.833
  - Opus 5: 0.564 → 0.828
  - Opus 4.7: 0.383 → 0.700
  - Sonnet 4.6: 0.330 → 0.364 (0.641 with refined instructions)

  A prescriptive "record only failures" rule *reduced* gains for strong models (Opus 5: −0.234) — [Anthropic](https://www.anthropic.com/research/components-of-agent-memory)
- Stainless wiki (about 350,000 files, about 420M tokens, 25 questions): wiki-only accuracy rose from 13% to 48% over 128 sessions, and wiki plus search reached 61% versus 53% for search alone, saving about 20,000 tokens per question. Harvey LAB multi-doc questions: 87% with the wiki versus 73% with search only — [Anthropic](https://www.anthropic.com/research/components-of-agent-memory)
- Failure modes: wrong initial notes, stale memory, an incorrect injected note carried "into every session", concurrent overwrites, bloat, dangling links, and lower adherence with longer instruction files. Recommendations: tell Claude what memory is *for* and leave the *how* to frontier models, keep the injected layer small, treat transcript search as the foundation, and give each agent its own page for shared writes — [Anthropic](https://www.anthropic.com/research/components-of-agent-memory)

**Learned or RL-trained context management (2025–2026)**
- Context-Folding / FoldGRPO: 10x smaller active context while matching or beating ReAct — [arXiv 2510.11967](https://arxiv.org/abs/2510.11967)
- ACM, "Agentic Context Management for Long Horizon Tasks" (Jul 26, 2026): the agent "autonomously decides when to compress its context", offloads discarded content to external memory it can query, and a post-training pipeline builds context-management demonstrations. The abstract reports qualitative gains only: lower peak token pressure and more consistent solutions — [arXiv 2607.23809](https://arxiv.org/abs/2607.23809)
- Search-summary only (titles and abstract snippets, not read):
  - AgentFold: proactive "fold" actions, SFT-trained — [arXiv 2510.24699](https://arxiv.org/abs/2510.24699)
  - FoldAct: argues that summaries change future observations and destabilize RL — [arXiv 2512.22733](https://arxiv.org/abs/2512.22733)
  - MEMENTO: SFT then RL for context management — [arXiv 2611.00244](https://arxiv.org/pdf/2611.00244)
  - CTXAgent — [arXiv 2610.34425](https://arxiv.org/pdf/2610.34425)
  - "Beyond Compaction: Structured Context Eviction", a deterministic non-learned alternative — [arXiv 2606.11213](https://arxiv.org/pdf/2606.11213)
  - "AutoCompact" (Oct 2026), which makes compaction *timing* a learned behavior, was mentioned only in a search summary with no URL confirmed
  - Other 2026 titles surfaced: TokenPilot, cache-efficient context management — [arXiv 2606.17016](https://arxiv.org/pdf/2606.17016); "Wait…what was I doing?", on how compaction methods shape coding-agent continuity — [arXiv 2611.38421](https://arxiv.org/pdf/2611.38421); LOCA-bench — [arXiv 2602.07962](https://arxiv.org/pdf/2602.07962)

### Inferences
- Production harnesses (Anthropic, Cursor, LangChain, Manus) mostly picked **file-based, model-curated memory** over vector or graph memory services. Mem0 and Zep-style stores remain relevant for consumer and personalization memory across users and sessions, where structured fact extraction and temporal validity matter.
- ACE's "context collapse" and Anthropic's "record only failures hurts strong models" point the same way: over-compressing or over-prescribing memory loses information. Incremental, append-style curation (playbook deltas, wiki pages) beats repeated wholesale rewrites.
- Offline consolidation (sleep-time compute, dreaming) is the memory counterpart of background compaction: move work off the critical path.

### Gaps
- Independent replications of Mem0 and Zep LOCOMO/LongMemEval numbers were not checked; I'm aware the vendors have disputed each other's benchmark setups, but did not verify this.
- Letta's 2026 products (Letta Code, context repositories, Context-Bench) were not verified.
- The Context-Folding paper's benchmark-level numbers (BrowseComp-Plus, SWE-Bench Verified) are not on the abstract page.
- ACE's cost and latency reduction figures and its IBM CUGA comparison require the full PDF, which I didn't read.

---

## 6. How prompt caching economics shape harness design (cache hit rate as a key metric)

### Takeaway
Agents are input-dominated (Manus reports about 100:1 input:output), and cache reads cost 10–40x less than uncached input. So **cache hit rate is the primary cost and latency lever**, and it explains most "weird" harness rules:
- append-only history
- deterministic serialization
- tools masked rather than removed
- deferred tools appended inline instead of edited into the prefix
- mid-conversation system messages instead of system-prompt edits
- batched or high-threshold clearing and compaction

Aggressive context reduction that rewrites the prefix can *increase* cost.

### Cited Findings
- Manus: KV-cache hit rate is "the single most important metric". The input:output ratio is about 100:1, and Claude Sonnet cached versus uncached input is $0.30 vs $3/MTok (10x) — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- Claude prompt caching (Dec 2026 docs):
  - 5-min cache writes cost **1.25x** base input and 1-hour writes **2x**.
  - Cache reads cost **0.1x** by default, **0.05x** for Opus 5.5 and Sonnet 5.5, and **0.025x** for Fable/Mythos 5.1–5.2.
  - Default TTL is 5 minutes, refreshed on each hit.
  - Minimum cacheable length ranges from 512 tokens (newest models) to 4,096 (Opus 4.5/4.6, Haiku 4.5).
  - Up to 4 breakpoints, a 20-block lookback, and the hierarchy `tools → system → messages`.
  - Changing tool definitions invalidates everything. `tool_choice` and images invalidate messages. Thinking and effort parameters always invalidate message blocks.
  - A mid-conversation `{"role":"system"}` message leaves system and message caches intact.
  - Automatic caching uses one top-level `cache_control`.

  — [Claude docs: Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- OpenAI Codex: re-sending the growing conversation is quadratic in bytes, but caching makes sampling "linear rather than quadratic". Hits need exact prefix matches. Misses come from changing tools, model, sandbox configuration, approval mode, or cwd mid-conversation, and from inconsistent MCP tool ordering. Codex therefore appends messages rather than editing them, and treats MCP `tools/list_changed` mid-session as an expensive-miss risk — [OpenAI](https://openai.com/index/unrolling-the-codex-agent-loop/)
- Context editing explicitly trades cache for space: tool-result clearing "invalidates cached prefixes", so use `clear_at_least` to make each clear worth the cache write. Keeping thinking blocks preserves cache hits — [Claude docs: Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- Compaction caching recipe: put `cache_control` on the compaction block and a separate breakpoint after the system prompt, so a compaction writes only the new summary — [Claude docs: Compaction threshold](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)
- Tool search is cache-aware: deferred tools are excluded from the system-prompt prefix and expanded inline when discovered — [Claude docs: Tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool). OpenAI's Agents API also says tool search "helps preserve the model's cache" — [OpenAI](https://openai.com/index/introducing-the-agents-api/)
- Empirical cost inversion: full history at $0.11/turn beat compaction at $0.24/turn despite about 41% fewer tokens sent, because summarization rewrote the cached prefix. Capping tool outputs cut cost 38%. This is one team's workload — [Bouchard](https://www.louisbouchard.ai/context-engineering-2026/)

### Inferences
- With cache reads at 0.05x (Opus/Sonnet 5.5), an uncached input token costs **20x** a cached one. At 0.025x (Fable/Mythos 5.1–5.2) it costs **40x**, up from 10x in Manus's mid-2025 calculation. That widening gap makes prefix stability *more* important in late 2026 than when Manus wrote its post, and raises the bar for any compaction or clearing event: it must save more future tokens than the re-write costs.
- The economically sensible ordering is: (1) never send bloat in the first place (output caps, file offload, code execution), which costs no cache, (2) append, never edit, (3) when you must reduce, do it rarely and in large chunks at a high threshold, and cache the summary immediately.
- Cache hit rate should be a first-class harness metric alongside task success. Track `cache_read_input_tokens / total input` (Anthropic usage fields) per session, and treat drops as regressions, for example a new MCP server that reorders tools.

### Gaps
- OpenAI's and Google's current cache pricing multipliers were not fetched this session, so cross-vendor economics are not compared.
- I found no published production-wide cache-hit-rate figures for Claude Code, Codex, or Cursor.
- The 1-hour TTL's effect on long-idle agents (cheaper than re-prefill after idle?) is not quantified in any source I found.
