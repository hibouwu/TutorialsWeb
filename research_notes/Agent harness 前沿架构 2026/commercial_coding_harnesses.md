# Internal architecture of frontier commercial coding/general agent harnesses (state as of Dec 2026)

> Researcher notes, compiled 2026-12-08. Source-quality tags used below:
> - **[P]** primary source (vendor blog/docs/changelog), fetched this session
> - **[P-recalled]** primary source URL known from prior reading but NOT re-fetched this session; numbers should be spot-checked before publication
> - **[S]** secondary/third-party (press, blogs, reverse-engineering), treat with caution
>
> Big 2026 landscape changes the writer must know (all verified this session):
> 1. **Gemini CLI was retired for consumers on June 18, 2026 and replaced by the closed-source, Go-based Antigravity CLI** (shares harness with Antigravity 2.0 desktop) — [P](https://developers.googleblog.com/en/an-important-update-transitioning-gemini-cli-to-antigravity-cli/). The geminicli.com changelog page banner itself says "Gemini CLI was replaced by Antigravity CLI on June 18th, 2026", though versioned releases continue through at least v0.70.0 (2026-11-19) for enterprise/API-key users — [P](https://geminicli.com/docs/changelogs/).
> 2. **Cursor was acquired by SpaceX (≈$60B all-stock) and renamed "Grok Build" on Nov 30, 2026**; the Cursor changelog page now carries the banner "Cursor is now Grok Build" — [P banner](https://cursor.com/changelog/08-19-26); [P](https://cursor.com/blog/joining-spacex); [S](https://dealroom.co/news/177300-spacex-folds-cursor-into-grok-build-after-60b-deal/); [S](https://americanbazaaronline.com/2026/12/01/spacex-rebrands-cursor-grok-build-ai-coding-493530/). Deal close date conflicts across reports (June vs August 2026) — [S 9to5mac](https://9to5mac.com/2026/06/16/spacex-lands-deal-to-likely-purchase-claude-code-and-openai-codex-competitor/).
> 3. OpenAI Codex docs now redirect from developers.openai.com/codex/* to learn.chatgpt.com/docs/* and reference "ChatGPT Work" alongside Codex — [P](https://learn.chatgpt.com/docs/sandboxing).

---

## Q1. How are the leading harnesses architected? Main loop: single-threaded vs planner/executor, sub-agents, parallel tool calls

### Takeaway
Every major production harness is still, at its core, a **single-threaded "model → tool call → append result → repeat" loop** around one conversation/thread, with heavy investment in context management (compaction, resets, handoffs). Multi-agent structure is layered *on top* of that loop in three increasingly common forms: (a) context-isolating sub-agents that return a summary, (b) peer "teams" with shared task lists/mailboxes, and (c) planner→worker→judge/evaluator hierarchies for multi-hour/multi-day runs. In 2026 the frontier shifted to **decoupling the loop ("brain") from the execution sandbox ("hands") and the durable session log**, so loops become stateless/restartable services (Anthropic Managed Agents, Codex App Server, Cursor cloud agents, Devin).

### Cited Findings

**OpenAI Codex (CLI / IDE / web / macOS app / SDK)**
- One harness ("the agent loop and logic that underlies all Codex experiences") powers web, CLI, IDE extension and the macOS app; **Codex core** lives in `codex-rs/core` and is both a library and a runtime that runs the loop and persists one thread — [P, Feb 4 2026, Celia Chen](https://openai.com/index/unlocking-the-codex-harness/)
- The loop: each cycle runs inference → either final assistant message or tool call → tool output appended → re-query. A *turn* ends with an assistant message; a conversation is a *thread*. Full history is resent each request (prompt grows) — [P, Jan 23 2026, Michael Bolin](https://openai.com/index/unrolling-the-codex-agent-loop/)
- Codex calls the **Responses API** over HTTP+SSE (`chatgpt.com/backend-api/codex/responses` with ChatGPT login; `api.openai.com/v1/responses` with API key; `localhost:11434/v1/responses` for `--oss` via Ollama/LM Studio) — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- Prompt assembly order: `instructions` (from `model_instructions_file` or model-bundled base instructions) + `tools` + input items: (1) developer sandbox/permissions message (applies only to the shell tool; "MCP tools must enforce their own guardrails"), (2) optional `developer_instructions`, (3) aggregated user instructions from `AGENTS.override.md`/`AGENTS.md` from `$CODEX_HOME` and Git root down to cwd (**32 KiB default cap**) plus skill metadata, (4) `<environment_context>` (cwd, shell), (5) user message — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- **Statelessness**: Codex deliberately does not use `previous_response_id`, "primarily to keep requests fully stateless and to support Zero Data Retention (ZDR)"; reasoning is carried via `encrypted_content` — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- **Prompt-cache discipline**: "Cache hits are only possible for exact prefix matches"; with hits, sampling is "linear rather than quadratic". Cache-busting ops: changing tools, model, sandbox config, approval mode, or cwd mid-thread; config changes are appended as new developer/user messages instead of editing earlier ones. An MCP bug that enumerated tools in inconsistent order caused cache misses — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- **Compaction**: auto-triggers past `auto_compact_limit`; now uses the `/responses/compact` endpoint, which returns a `type=compaction` item with `encrypted_content` "preserving the model's latent understanding" (earlier: manual `/compact` text summary) — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- Harness matters quantitatively: on ARC-AGI-3, retained reasoning + context compaction raised **GPT-5.6 Sol from 13.3% to 38.3%** and cut output tokens ~6x — [P](https://developers.openai.com/blog/codex-as-a-platform)
- **App Server** = long-lived process with 4 components (stdio reader, Codex message processor, thread manager, core threads); one core session per thread; translates JSON-RPC into core ops and collapses low-level events into stable UI-ready notifications — [P](https://openai.com/index/unlocking-the-codex-harness/)
- Conversation primitives: **Item** (typed atomic unit: user msg, agent msg, tool exec, approval request, diff; lifecycle `item/started` → `item/*/delta` → `item/completed`), **Turn**, **Thread** (durable, resumable/forkable/archivable) — [P](https://openai.com/index/unlocking-the-codex-harness/)
- Codex team "harness engineering" case study (Feb 2026): a small team built a product with zero hand-written code; AGENTS.md kept short as a "table of contents" pointing into a structured `docs/` system of record — [P-recalled](https://openai.com/index/harness-engineering/) (exact numbers, e.g. ~1M LOC / ~1,500 PRs / 3 engineers, not re-verified this session)

**Anthropic Claude Code / Claude Agent SDK / Managed Agents**
- Claude Agent SDK (renamed from Claude Code SDK, Sep 2025) frames the loop as "gather context → take action → verify work → repeat", exposing Claude Code's own harness as a library — [P-recalled](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk)
- **Subagents** (single session, own context window, results return to caller) vs **agent teams** (separate Claude Code instances with own context windows; lead + teammates + shared task list + mailbox; teammates message each other directly). Agent teams are still **experimental, off by default** (`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`) — [P](https://code.claude.com/docs/en/agent-teams)
- Agent-team mechanics: mailbox = JSON file per agent at `~/.claude/teams/{team}/inboxes/{agent}.json`; task list at `~/.claude/tasks/{team}/` with states pending/in-progress/completed + dependencies; **task claiming uses file locking** to avoid races; teammates load CLAUDE.md/MCP/skills but not the lead's history; no nested teams; one team per session; teammates cannot be spawned in headless `-p`/Agent SDK mode; recommended 3–5 teammates, 5–6 tasks each; token cost "scales linearly" — [P](https://code.claude.com/docs/en/agent-teams)
- A teammate is launched when Claude calls the **Agent tool with a `name`** while teams are enabled (unless the call is a fork or passes `isolation`); subagents also support forks, worktree isolation, background runs and cross-session messaging — [P](https://code.claude.com/docs/en/agent-teams)
- **Long-running harness (Nov 2025)**: initializer agent (sets up `init.sh`, progress file, JSON feature list, initial git commit) + coding agent that works one feature per session and leaves a clean, committed state — [P-recalled](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- **Planner / Generator / Evaluator harness (Mar 24 2026, Prithvi Rajasekaran)**: GAN-inspired generator/evaluator split because agents "praise their own output"; planner expands a 1–4 sentence prompt to a spec; generator builds in sprints with "sprint contracts" negotiated with the evaluator; evaluator drives the live app via **Playwright MCP** with hard per-criterion thresholds; agents communicate via files; built on the Claude Agent SDK — [P](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Numbers from that post: retro game maker (Opus 4.5) solo = 20 min/$9 and core feature broken vs. full harness = 6 h/$200, 16 features over 10 sprints; DAW (Opus 4.6, simplified harness) = 3 h 50 min / $124.70 total — [P](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Context strategy shifts with model: **context resets** (fresh agent + structured handoff) were essential for Sonnet 4.5's "context anxiety"; Opus 4.5 largely dropped it, so resets were removed and a single continuous session with **SDK auto-compaction** sufficed; with Opus 4.6 the sprint construct was removed and the evaluator reduced to one final pass — [P](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- **Claude Managed Agents ("Decoupling the brain from the hands", Apr 8 2026)**: three virtualized components — **Session** (append-only durable event log, outside harness and sandbox), **Harness** (stateless, replaceable loop), **Sandbox/hands** (any execution env). Interfaces: `execute(name, input) → string`, `provision({resources})`, `wake(sessionId)`, `getSession(id)`, `emitEvent(id, event)`, `getEvents()` — [P](https://www.anthropic.com/engineering/managed-agents)
- Rationale: in the old one-container design containers were "pets" and failures lost sessions; now container failure is just a tool-call error and a crashed harness is resumed via `wake` + log replay. "The session is not the context window": full log stored durably; harness decides what to fetch/transform. **p50 TTFT ↓ ~60%, p95 ↓ >90%** from lazily provisioning containers only on first tool call. Managed Agents is a "meta-harness"; Claude Code is cited as "an excellent harness" that can be hosted — [P](https://www.anthropic.com/engineering/managed-agents)
- Parallel-Claude C compiler (Feb 2026): ~16 parallel Claude instances in a simple infinite-loop harness, coordinating via git and lock files, produced a ~100K-line Rust C compiler able to build Linux for x86/ARM/RISC-V at ~$20K API cost — [P-recalled](https://www.anthropic.com/engineering/building-c-compiler) (numbers not re-verified this session)
- Earlier multi-agent research system (orchestrator-worker, parallel subagents) — [P-recalled](https://www.anthropic.com/engineering/multi-agent-research-system)

**Cursor (now Grok Build)**
- "Scaling long-running autonomous coding" (Jan 14 2026, Wilson Lin): hundreds of concurrent agents on one project for weeks. Failed designs: (1) equal-status agents claiming tasks via a lock-guarded shared file — "twenty agents ran at the throughput of two or three"; (2) optimistic concurrency — agents became risk-averse and churned. Working design: **planners** (explore, create tasks, spawn sub-planners) → **workers** (execute, no worker-to-worker coordination) → **judge** decides each cycle whether to continue; each iteration starts fresh — [P](https://cursor.com/blog/scaling-agents)
- Results: browser from scratch ≈1 week, >1M LOC / ~1,000 files; Solid→React migration +266K/−193K over 3 weeks; Windows 7 emulator 14.6K commits/1.2M LOC; Excel clone 12K commits/1.6M LOC. An "integrator" role was removed because it bottlenecked; "the prompts matter more" than harness and models; GPT-5.2 judged better for long autonomous work and planning than GPT-5.1-Codex, Opus 4.5 "tends to stop earlier and take shortcuts" — [P](https://cursor.com/blog/scaling-agents)
- Aug 19 2026 harness changes: **subscriptions** (agents subscribe to PRs/Slack threads/schedules and wake on events; cloud agents auto-subscribe to PRs they create and fix CI/bot comments), **/goal** (long-lived objective until complete, pairs with `/loop`), **subagents on their own VMs** (isolated project copy + clean context), **non-interrupting steering** (follow-ups wait for next tool call), **skills usable as Custom Modes** — [P](https://cursor.com/changelog/08-19-26)
- Cursor 2.0 (Oct 2025) introduced the in-house Composer model and multi-agent parallel runs via git worktrees — [P-recalled](https://cursor.com/blog/2-0)

**Google Gemini CLI → Antigravity CLI; Jules**
- Gemini CLI 2026: tool execution moved to an **event-driven scheduler** (v0.27.0, 2026-02-03); generalist agent for delegation (v0.32.0); built-in research subagents in Plan Mode (v0.33.0); **Plan Mode on by default** (v0.34.0); "multi-registry architecture and just-in-time context injection for subagents" (v0.36.0); autonomous plan execution in non-interactive mode (v0.63.0, 2026-10-06) — [P](https://geminicli.com/docs/changelogs/)
- Subagents GA in v0.38.1 (Apr 2026) with built-ins `@codebase_investigator`, `@generalist`, `@cli_help`; custom agents as Markdown+YAML in `~/.gemini/agents` — [P](https://github.com/google-gemini/gemini-cli/discussions/25562); recursion (subagent→subagent) reportedly blocked at framework level — [S](https://getaibook.com/blog/how-to-use-subagents-in-gemini-cli)
- **Antigravity CLI** (May 19 2026): "Built in Go", shares "the same agent harness as Antigravity 2.0" desktop app, "orchestrates multiple agents for complex tasks in the background"; carries over Agent Skills, Hooks, Subagents, Extensions (renamed plugins); no 1:1 parity at launch — [P](https://developers.googleblog.com/en/an-important-update-transitioning-gemini-cli-to-antigravity-cli/). Closed-source binary claim — [S](https://terminaltrove.com/compare/ai-coding-agents/antigravity-cli-vs-jules-cli/)
- A2A remote agents supported in Gemini CLI (HTTP auth, agent-card discovery v0.33.0; task isolation in A2A server v0.53.0) — [P](https://geminicli.com/docs/changelogs/)

**GitHub Copilot cloud agent ("coding agent")**
- Now three execution environments: **cloud sandbox**, **GitHub Actions runner**, or **remote custom environment**; Actions-based sessions hard-capped at **59 minutes**; cloud sandboxes allow cross-repo work in one org; one branch + one PR per task — [P](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent)
- Entry points: Copilot home, panels in files/issues/PRs, Agents tab, scheduled/event "Automations", **GitHub Agentic Workflows** (tasks in Markdown run as Actions workflows), security campaigns, "Agent Merge / Watch and fix"; Copilot CLI sessions can be remotely monitored/steered but run locally — [P](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent)

**Devin (Cognition)**
- Cognition's "Don't Build Multi-Agents" (Jun 2025, Walden Yan) argued for single-threaded linear agents: share full context/traces, because "actions carry implicit decisions" and parallel subagents make conflicting decisions — [P-recalled](https://cognition.ai/blog/dont-build-multi-agents)
- Walden Yan (May 2026 interview) describes Devin as separating "the brain from the machine": control system kept away from the working VM, which gets narrowly scoped credentials — [S, Latent Space wiki summary](https://latent.space/wiki/cognition-6249c527/)
- Devin runs in an isolated cloud sandbox VM with shell, editor and browser; Devin Wiki re-indexes repos every few hours — [S](https://research.contrary.com/report/cognition); [S](https://dev.to/gautammanak1/cognition-deep-dive-n6m)

**Amp (Sourcegraph spin-out)**
- Main agent + specialized sub-agents ("agents for the agent", Jun 2025) — [P-recalled](https://ampcode.com/agents-for-the-agent); **Oracle** = a second-opinion reasoning model the main agent consults for planning/debugging, not pushed in the system prompt to save cost/latency; Mar 2026 oracle moved to GPT-5.4 — [P](https://ampcode.com/news/oracle)
- **/handoff** drafts a new thread with selected context instead of in-place compaction — [P](https://ampcode.com/news/oracle); [S](https://rhizome-lab.github.io/moss/research/ampcode.html)
- Nov 2026: model selector reintroduced (the "Dial" removed); workspace-shared **runners** (`--share`) let anyone in a workspace start threads on a given machine from ampcode.com — [S, release aggregator](https://releasebot.io/updates/ampcode/ampcode)

**Factory (Droids)**
- Anchored, incremental context compression (merge new info into a persistent summary rather than regenerating); probe-based evaluation (ask agent about files/facts/next steps after compression): Factory 4.04 vs Anthropic 3.74 vs OpenAI 3.43 accuracy at ~98.6–99.3% token removal — [P](https://factory.ai/news/evaluating-compression); summary [S](https://www.zenml.io/llmops-database/evaluating-context-compression-strategies-for-long-running-ai-agent-sessions)
- **Deferred Context Engine** (May 2026): Droid lazy-loads internal tool schemas, MCP tool schemas, skills and plugin instructions only when needed; telemetry: 16.6% of sessions started MCP servers but only **5.4% executed an MCP tool** — [P](https://factory.ai/news/deferred-context-engine)
- Coordinator droid dispatching specialized droids (code/test/docs/review) — [S only](https://agenticindex.io/compare/cognition-vs-factory)

### Inferences
- The industry converged on "one loop, many contexts": parallelism is achieved by multiplying isolated loops (subagents, teammates, workers on separate VMs), not by making one loop concurrent. Cognition's 2025 anti-multi-agent stance and Cursor's/Anthropic's 2026 multi-agent successes are reconcilable: both keep *each* agent single-threaded and restrict inter-agent coupling (workers don't coordinate; communication via files/task lists; a judge/evaluator gates).
- "Harness components encode assumptions about model weaknesses" is now an explicit design principle at Anthropic (resets → compaction → removed sprints) and implicitly at Cursor (removed integrator). Expect harnesses to get *simpler per agent* but *more distributed*.
- Session/event-log externalization (Anthropic Session, Codex Thread persistence via App Server, Cursor subscriptions) is the 2026 architectural primitive enabling days-long, resumable, event-driven agents.

### Gaps
- No primary source found on whether Claude Code / Codex execute multiple tool calls in parallel within one model turn in 2026 (Codex "Unrolling" post explicitly doesn't discuss it).
- No primary 2026 Cognition engineering post on Devin's internal loop was retrievable (only titles/secondary summaries, e.g. Feb 27 2026 "How Cognition Uses Devin to Build Devin").
- Factory's coordinator/specialist droid architecture is only described by secondary comparison sites.
- Antigravity CLI internals (loop, tool set) and Jules 2026 architecture: no primary technical write-up found.

---

## Q2. What tool sets do they expose, and what did vendors publish about tool design?

### Takeaway
Core tool sets are strikingly similar — **shell/bash, file read/write/edit (string-replace or patch), glob/grep search, web search/fetch, a plan/todo tool, sub-agent/task spawning, and MCP passthrough** — with browsers (Playwright MCP) added for verification. Vendor research in 2025–26 focused less on adding tools and more on **reducing tool-context cost** (tool search/deferred loading, code-execution-over-MCP, lazy skill loading) and on **model-specific tool formats** (OpenAI's apply_patch, Cursor's custom apply and embedding models).

### Cited Findings
- Codex's example tool list: `shell` (default local process tool, and "the only tool sandboxed by Codex"), `update_plan` (built-in plan tool), `web_search` (Responses API-hosted), and MCP tools namespaced like `mcp__weather__get-forecast` — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- OpenAI's **apply_patch** V4A diff format was published in the GPT-4.1 prompting guide and later shipped as a first-class Responses API tool with GPT-5.1 — [P-recalled](https://cookbook.openai.com/examples/gpt4-1_prompting_guide); [P-recalled](https://platform.openai.com/docs/guides/tools-apply-patch)
- Claude Code tool categories (per auto-mode post): read-only allowlist covers "file reads, search, code navigation, todo/plan transitions"; other tools include shell, web fetch, external integrations, subagent spawns — [P](https://www.anthropic.com/engineering/claude-code-auto-mode). Agent-team tools: `SendMessage`, `TaskCreate`, `TaskGet`, `TaskList`, `TaskUpdate`, plus `Agent` tool for spawning — [P](https://code.claude.com/docs/en/agent-teams)
- **Anthropic "Writing effective tools for agents — with agents" (Sep 2025)**: build fewer, higher-leverage tools rather than wrapping every API endpoint; namespace tools; return meaningful/high-signal context (names over UUIDs, `response_format` concise vs detailed); enforce token efficiency (Claude Code truncates tool responses at 25K tokens by default); prompt-engineer tool descriptions; use Claude itself to evaluate and refine tools — [P-recalled](https://www.anthropic.com/engineering/writing-tools-for-agents)
- **Anthropic "Advanced tool use" (Nov 24 2025)**:
  - *Tool Search Tool* (`defer_loading: true`): ~85% fewer upfront tool tokens (~77K → 8.7K); MCP eval accuracy Opus 4 49%→74%, Opus 4.5 79.5%→88.1%; Anthropic's internal tool definitions had reached 134K tokens — [P](https://www.anthropic.com/engineering/advanced-tool-use)
  - *Programmatic Tool Calling* (`allowed_callers`): avg tokens 43,588→27,297 (−37%); knowledge retrieval 25.6%→28.5%; GIA 46.5%→51.2%; 20+ calls in one code block remove 19+ inference passes — [P](https://www.anthropic.com/engineering/advanced-tool-use)
  - *Tool Use Examples*: 72%→90% on complex parameter handling; 1–5 examples per tool — [P](https://www.anthropic.com/engineering/advanced-tool-use)
- **Anthropic "Code execution with MCP" (Nov 2025)**: present MCP servers as code APIs on a filesystem and let the agent write code against them; example drops ~150K tokens to ~2K (≈98.7%) — [P-recalled](https://www.anthropic.com/engineering/code-execution-with-mcp)
- **Factory Deferred Context Engine** (May 2026) applies the same lazy-loading idea to tool schemas, MCP schemas, skills and plugins — [P](https://factory.ai/news/deferred-context-engine)
- **Cursor custom models**: semantic-search embedding model trained on agent traces; Cursor reported ~12.5% average accuracy gain on codebase Q&A from adding semantic search alongside grep — [P-recalled](https://cursor.com/blog/semsearch); earlier "Instant Apply"/fast-apply model for applying edits at high speed — [P-recalled](https://cursor.com/blog/instant-apply); in-house agent model Composer — [P-recalled](https://cursor.com/blog/composer)
- Browsers as verification tools: Anthropic evaluator uses **Playwright MCP** to click through the running app — [P](https://www.anthropic.com/engineering/harness-design-long-running-apps); Copilot cloud agent ships a built-in Playwright MCP server (covered by the firewall) — [P](https://docs.github.com/copilot/how-tos/agents/copilot-coding-agent/customizing-or-disabling-the-firewall-for-copilot-coding-agent); Codex/ChatGPT Work has a separately controlled "remote browser" — [P](https://learn.chatgpt.com/docs/sandboxing)
- Amp Oracle as a "tool that is another model" (second-opinion reasoning model) — [P](https://ampcode.com/news/oracle)
- Gemini CLI built-in subagents (`@codebase_investigator`) act as a search/investigation tool — [P](https://github.com/google-gemini/gemini-cli/discussions/25562)

### Inferences
- Tool design converged on "minimal general primitives + code execution": bash + file edit + search cover most work, and vendors push composition into code (programmatic tool calling, MCP-as-code) to save round trips and context.
- Tool-catalog bloat from MCP is now treated as a first-class context-engineering problem (Anthropic tool search, Factory deferred loading, Codex warnings about `tools/list_changed` busting cache).
- Edit-format choice is model-coupled: OpenAI trains on apply_patch; Anthropic models use string-replace edit tools; Cursor historically used a separate apply model.

### Gaps
- No 2026 primary source on Cursor/Grok Build's current edit/apply mechanism or whether the fast-apply model is still used with Composer-class models.
- Devin, Factory and Antigravity full tool catalogs not found in primary sources.
- Numbers marked [P-recalled] (25K truncation, 98.7%, 12.5%) should be re-verified.

---

## Q3. Permissions, approvals and local sandboxing

### Takeaway
All major local harnesses moved from "prompt for everything" to **OS-native sandboxes (macOS Seatbelt, Linux bubblewrap/seccomp, Windows sandbox) + network egress allowlists via proxy**, and in 2026 to **model-based auto-approval** (Claude Code auto mode with a Sonnet 4.6 transcript classifier; Codex `approvals_reviewer = auto_review`). Cloud agents rely on ephemeral VMs/containers, firewall allowlists, branch restrictions, and credential proxies that keep tokens out of the sandbox.

### Cited Findings

**Claude Code**
- Sandboxed bash (Oct 20 2025): Linux **bubblewrap**, macOS **seatbelt**; restrictions apply to all spawned subprocesses; no container; filesystem write limited to cwd; network only via unix-socket → proxy outside sandbox enforcing domain allowlist with user prompts for new domains; both FS and network isolation required ("Without network isolation, a compromised agent could exfiltrate sensitive files like SSH keys"); **84% fewer permission prompts** internally; runtime open-sourced as `anthropic-experimental/sandbox-runtime` — [P](https://www.anthropic.com/engineering/claude-code-sandboxing)
- **Auto mode** (Mar 2026, John Hughes): users approved **93%** of manual prompts (approval fatigue). Two layers: input-side server **prompt-injection probe** on tool outputs; output-side **transcript classifier on Sonnet 4.6** before each action — [P](https://www.anthropic.com/engineering/claude-code-auto-mode)
- Permission tiers: (1) read-only allowlist + user allow rules (broad code-exec rules like blanket shell or `python *` dropped on entering auto mode); (2) in-project file edits skip the classifier; (3) classifier handles shell, web fetch, integrations, subagent spawns, out-of-project FS ops — [P](https://www.anthropic.com/engineering/claude-code-auto-mode)
- Classifier is "reasoning-blind by design": sees user messages + tool calls only (assistant prose and tool outputs stripped). Stage 1 single-token fast filter "instructed to err toward blocking"; Stage 2 chain-of-thought only on flags (mostly cache hits). Policy template slots: environment (trust boundary; default = current git repo), 20+ block rules in 4 groups, allow exceptions; `claude auto-mode defaults` — [P](https://www.anthropic.com/engineering/claude-code-auto-mode)
- Measured: Stage-1 only FPR 8.5% / overeager FNR 6.6% / synthetic exfil FNR 1.8%; **full pipeline FPR 0.4% / overeager FNR 17% / exfil FNR 5.7%** ("The 17% false-negative rate on real overeager actions is the honest number"). Escalates to human after **3 consecutive or 20 total denials**; in headless `claude -p` the process terminates. Subagents checked at delegation (can deny) and return (warn) — [P](https://www.anthropic.com/engineering/claude-code-auto-mode)
- Agent-team permissions: teammates inherit the lead's mode; teammate permission prompts bubble to the lead; in auto mode the classifier treats approval claims relayed by other agents as untrusted and reviews `SendMessage` contents before delivery — [P](https://code.claude.com/docs/en/agent-teams)
- Unverified: claim that auto mode became the default by Sep 2026 — [S](https://www.backslash.security/blog/claude-code-auto-mode-catches-a-lot-but-not-everything)

**OpenAI Codex**
- Sandbox modes: `read-only`, `workspace-write` (default; edits + routine commands inside workspace), `danger-full-access`; spawned tools (git, package managers, test runners) "inherit the same sandbox boundaries" — [P](https://learn.chatgpt.com/docs/sandboxing)
- Approval policies now `on-request` and `never` ("Codex and ChatGPT Work no longer support `untrusted` as a selectable approval policy"); "Full access" = `danger-full-access` + `never`; **`approvals_reviewer` = `user` (default) or `auto_review`**; auto review "doesn't change the sandbox boundary" — [P](https://learn.chatgpt.com/docs/sandboxing)
- OS mechanisms: macOS **Seatbelt** out of the box; Linux/WSL2 **requires bubblewrap** (first `bwrap` on PATH, else bundled helper needing unprivileged user namespaces; Ubuntu 24.04 may need AppArmor profile); native Windows uses Windows sandbox. (Earlier Codex Linux sandbox used Landlock+seccomp — historical, not on the current page.) — [P](https://learn.chatgpt.com/docs/sandboxing)
- Network: with public internet off, commands reach only a managed allowlist of required hostnames; web search, plugins, remote browser controlled separately — [P](https://learn.chatgpt.com/docs/sandboxing)
- Sandbox/permissions instructions are injected as a developer message and apply only to the shell tool; changing sandbox/approval mode mid-thread busts the prompt cache — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- App Server approvals: server emits `item/commandExecution/requestApproval` and pauses the turn; VS Code offers Yes / Yes-don't-ask-again (scoped by command prefix) / No — [P](https://openai.com/index/unlocking-the-codex-harness/)

**Gemini CLI**
- 2026 sandbox build-out: gVisor (runsc) + experimental LXC (v0.34.0, 2026-03-17); `SandboxManager` for process-spawning tools + Linux bubblewrap/seccomp (v0.35.0); native macOS Seatbelt and Windows sandboxing for subagents (v0.36.0); dynamic sandbox expansion + worktrees (v0.37.0); Docker socket isolation in macOS sandbox (v0.58.0); rootless Podman (v0.68.0) — [P](https://geminicli.com/docs/changelogs/)
- Policy engine replaced `--allowed-tools` (`--policy`, v0.30.0); project-level policies, MCP wildcards, tool-annotation matching (v0.31.0); workspace trust fails closed (v0.59.0); re2js linear-time regex (v0.70.0) — [P](https://geminicli.com/docs/changelogs/)

**GitHub Copilot**
- Firewall covers only processes started via the agent's Bash tool plus the built-in Playwright MCP server; does not cover other MCP servers or setup steps; GitHub warns sophisticated attacks may bypass it — [P](https://docs.github.com/copilot/how-tos/agents/copilot-coding-agent/customizing-or-disabling-the-firewall-for-copilot-coding-agent)
- Cloud sandboxes "honor repository and organization firewall allowlists"; Actions-based sessions support custom network config; without write access the session is read-only — [P](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent)
- Agent-authored PRs: workflows don't run until a write-access human approves; pushes restricted to `copilot/` branches — [S](https://gist.github.com/ChrisRomp/452d1311dd5425755b0390fcf91eb021); [S](https://drel.ai/blog/github-copilot-coding-agent-security-review). Self-hosted runners reportedly require disabling the firewall — [S](https://bex.co/blog/2026/07/28/copilot-coding-agent-self-hosted-runners-trust-boundary)
- Copilot CLI local sandbox reportedly GA Oct 7 2026 — [S](https://github.com/navikt/cplt) (unverified)

**Cloud credential isolation**
- Claude Code on the web: credentials kept outside sandbox; custom git proxy validates scoped credential and request (e.g., push only to configured branch) and injects real token — [P](https://www.anthropic.com/engineering/claude-code-sandboxing)
- Managed Agents: repo token used only at sandbox init; MCP OAuth tokens in a vault behind a proxy; "The harness is never made aware of any credentials" — [P](https://www.anthropic.com/engineering/managed-agents)
- Devin: brain separated from machine, machine gets narrowly scoped credentials — [S](https://latent.space/wiki/cognition-6249c527/)

### Inferences
- Convergent local stack: Seatbelt (macOS) + bubblewrap(+seccomp) (Linux) + native Windows sandbox, with network via allowlisting proxy. Codex appears to have moved its Linux backend from Landlock/seccomp toward bubblewrap, aligning with Claude Code and Gemini CLI.
- 2026's key shift: **approval decisions delegated to a classifier model** (Claude auto mode; Codex auto_review). Anthropic is unusually transparent with FPR/FNR numbers; OpenAI's auto-review internals are not described on the fetched page.
- Credential-proxy pattern ("tokens never inside the sandbox") is now the standard for cloud agents (Anthropic web + Managed Agents, Devin).

### Gaps
- Codex `auto_review` model/inputs and Codex Cloud's current internet-access phases (historically: setup script with internet, agent phase offline by default) not confirmed in 2026 primary docs.
- Cursor/Grok Build local sandbox mechanism (2026) not found in primary sources this session.
- Copilot CLI sandbox GA date only from a community repo.

---

## Q4. Extension mechanisms (hooks, Agent Skills, plugins, slash commands, subagent definitions, MCP) and their 2025–26 evolution

### Takeaway
By late 2026 a **de facto common extension stack** exists across vendors: **MCP** for tools/data, **Agent Skills** (SKILL.md folders with progressive disclosure, Anthropic-originated, adopted by Codex, Gemini CLI/Antigravity, Copilot, Cursor, Factory), **hooks** at lifecycle events for deterministic policy, **Markdown subagent definitions**, and **plugins** that bundle all of these. Instruction files (AGENTS.md/CLAUDE.md/GEMINI.md) are hierarchical. Differentiation moved to *loading discipline* (lazy/deferred) and *policy integration*.

### Cited Findings
- **Agent Skills** (Oct 2025): folders with `SKILL.md` + YAML frontmatter; progressive disclosure (only name/description preloaded, body and files loaded on demand); can bundle scripts — [P-recalled](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills); later published as an open standard — [P-recalled](https://agentskills.io)
- Codex injects skill metadata into the user-instructions message alongside AGENTS.md — [P](https://openai.com/index/unrolling-the-codex-agent-loop/); App Server post cites Skills as an example of emerging cross-provider standards; MCP servers and skills plug into the loop under a shared policy model — [P](https://openai.com/index/unlocking-the-codex-harness/)
- Gemini CLI: agent skills enabled by default + `skill-creator` skill (v0.26.0, 2026-01-27); SDK package with custom skills (v0.30.0); `/memory` inbox reviewing skills auto-extracted from sessions (v0.39.0); extension validation + per-extension locks (v0.68.0) — [P](https://geminicli.com/docs/changelogs/). Hooks arrived ~Jan 2026 — [S](https://thenewstack.io/gemini-cli-gets-its-hooks-into-the-agentic-development-loop/); `SubagentStop` hook mapping (v0.68.0) — [P](https://geminicli.com/docs/changelogs/). Antigravity keeps Skills/Hooks/Subagents and renames Extensions → plugins — [P](https://developers.googleblog.com/en/an-important-update-transitioning-gemini-cli-to-antigravity-cli/)
- Gemini CLI hooks ~11 events/1 handler type vs Claude Code's larger set (comparison) — [S](https://codex.danielvaughan.com/2026/03/26/agentic-primitives-codex-claude-gemini/)
- Claude Code hooks used as quality gates for teams: `TeammateIdle`, `TaskCreated`, `TaskCompleted` (exit code 2 blocks + sends feedback). Subagent definitions (project/user/managed/plugin scope) with frontmatter `tools`, `disallowedTools`, `model`, `effort`, `autoCompactWindow`, `skills`, `mcpServers`, persistent memory; reusable as teammate types. Claude Code also has "**mods**" (plugin sub-type that can e.g. hook `agent.spawn`) — [P](https://code.claude.com/docs/en/agent-teams)
- GitHub Copilot cloud agent: custom instructions (personal/repo/org), **custom agents and agent skills**, **hooks** ("run commands during agent work for validation or logging"), repo/personal MCP servers (personal MCP only in cloud sandbox sessions), dotfiles — [P](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent)
- Cursor: any **skill can be used as a Custom Mode** (pinned) (Aug 2026) — [P](https://cursor.com/changelog/08-19-26)
- Factory: skills, plugins, MCP schemas all deferred-loaded (May 2026) — [P](https://factory.ai/news/deferred-context-engine)
- Instruction files: Codex reads `AGENTS.override.md`/`AGENTS.md` hierarchically, 32 KiB cap — [P](https://openai.com/index/unrolling-the-codex-agent-loop/)
- Codex App Server explicitly rejected building on MCP for its client protocol: "maintaining MCP semantics in a way that made sense for VS Code proved difficult"; `codex mcp-server` still offered but limited ("rich session semantics such as diff updates may not map cleanly") — [P](https://openai.com/index/unlocking-the-codex-harness/)

### Inferences
- MCP won as the *tool* protocol, but not as the *agent-to-client* protocol: vendors built richer bespoke protocols (Codex App Server JSON-RPC; Claude Agent SDK; A2A in Gemini CLI) because MCP lacks turn/item/approval semantics.
- Skills became the cross-vendor unit of reusable procedural knowledge within ~12 months of introduction; hooks became the cross-vendor unit of deterministic enforcement.

### Gaps
- Exact Agent Skills open-standard governance/date and full list of adopting vendors not re-verified this session.
- Claude Code plugin marketplace evolution through 2026 (beyond "mods") not researched in primary docs this session.
- Codex plugin system (sidebar suggests "plugins" exist in ChatGPT Work) — details not fetched.

---

## Q5. Cloud / async execution: background agents, remote sandboxes, PR workflows, managed-agent APIs, headless/SDK modes

### Takeaway
Every vendor now offers the same three-layer surface: **(1) headless CLI** for scripts/CI (`claude -p`, `codex exec`, Gemini non-interactive), **(2) SDK/protocol** to embed the harness (Claude Agent SDK, Codex SDK + App Server, Cursor Cloud Agents API/SDK, Gemini CLI SDK, Copilot), and **(3) cloud agents** running in ephemeral VMs/containers that deliver PRs and increasingly **wake on events** (PR comments, CI failures, Slack, schedules). 2026 added **hosted "managed agents" APIs** where the vendor runs the loop and sandboxes (Anthropic Managed Agents; Google "Gemini API Managed Agents") and **bring-your-own-compute** for tool execution (Cursor, Copilot remote env, Amp shared runners).

### Cited Findings
- **Codex integration ladder**: `codex exec` (scripts/CI, structured output, exit status) → Codex SDK (TypeScript, start/resume/stream tasks) → **App Server** (persistent conversations, streamed events, interrupts, exposed tools, approval responses) — [P](https://developers.openai.com/blog/codex-as-a-platform); [P](https://openai.com/index/unlocking-the-codex-harness/)
- Codex CLI, app-server and official SDK are published open source; model access/managed services separate. Host owns UI/approval flows/app tools/operational boundaries; "Codex owns the agent loop, conversation state, streamed activity, tool interaction, and sandboxed execution". Named adopters: GitHub, JetBrains, Cisco, Thrive Holdings/Crete (7,000 tax returns, prep time cut ~1/3) — [P](https://developers.openai.com/blog/codex-as-a-platform). Apache-2.0 open-sourcing on Aug 20 2026 claim — [S, unverified](https://backgrind.com/blog/codex-harness-open-source/)
- **Codex Web architecture**: a worker provisions a container with the workspace and runs App Server inside; browser ↔ backend via HTTP+SSE; server-side state survives closed tabs. Transport is "JSON-RPC lite" (no `"jsonrpc":"2.0"`), JSONL over stdio, tunneled over a persistent WebSocket-like connection in hosted setups. TUI planned to become an App Server client to enable remote machines where "the agent keeps running if the laptop sleeps". Clients exist in Go, Python, TypeScript, Swift, Kotlin; schemas via `codex app-server generate-ts` / `generate-json-schema` — [P](https://openai.com/index/unlocking-the-codex-harness/)
- **Anthropic Managed Agents**: hosted meta-harness with durable session log, stateless harness, lazily provisioned containers, vault+proxy credentials; brains can pass hands to one another; supports customer VPC connections — [P](https://www.anthropic.com/engineering/managed-agents)
- **Claude Code on the web**: each session in isolated cloud sandbox with git proxy — [P](https://www.anthropic.com/engineering/claude-code-sandboxing). Headless `claude -p` is the non-interactive mode (auto mode terminates instead of escalating there; agent teams don't spawn there) — [P](https://www.anthropic.com/engineering/claude-code-auto-mode); [P](https://code.claude.com/docs/en/agent-teams)
- **Cursor cloud agents**: event subscriptions, auto-fix of own PRs, /goal, subagents on separate VMs — [P](https://cursor.com/changelog/08-19-26). Cloud Agents API and SDK in public beta (SDK Apr 29 2026); Agents Window shipped with Cursor 3 (Apr 2026); tool execution can run on customer machines/K8s/partner sandboxes while Cursor keeps loop + inference — [S](https://beyondthe.news/dossiers/cursor-cloud-agents-event-subscriptions-origin-code-hosting); [S](https://www.spotdev.co.uk/blog/cursor-agents-window-cli-cloud-agents)
- **GitHub Copilot**: cloud sandbox / Actions runner / remote custom environment; Automations (schedule/event), Agentic Workflows, Agent Merge; one PR per task; data retention 28 days (Actions) vs account lifetime (cloud sandbox) — [P](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent)
- **Google**: Antigravity CLI runs multiple agents in the background without blocking the terminal — [P](https://developers.googleblog.com/en/an-important-update-transitioning-gemini-cli-to-antigravity-cli/); one write-up says background agents run in isolated Linux environments on Google infra — [S](https://dev.to/pulkitgovrani/gemini-cli-is-dead-heres-the-better-thing-that-replaced-it-272e); Gemini API **Managed Agents** with hooks and Gemini 3.6 Flash — [P, title only from search](https://blog.google/innovation-and-ai/technology/developers-tools/expanding-managed-agents-gemini-api-3-6-flash-hooks/); Gemini CLI autonomous plan execution in non-interactive mode (v0.63.0) and IDE companion bridged into container sandboxes (v0.67.0) — [P](https://geminicli.com/docs/changelogs/)
- **Amp**: workspace-shared runners — anyone can start threads on a shared machine from ampcode.com (Nov 2026) — [S](https://releasebot.io/updates/ampcode/ampcode)
- **Factory**: persistent environments (packages, files, services persist between sessions) — [S](https://jaah.ai/blog/droids-devins-and-a-head-of-agents)
- **Devin**: cloud VM workstation; surfaces include Devin Cloud, Desktop, CLI — [S](https://deska.dev/blog/factory-vs-devin)

### Inferences
- The cloud architecture pattern is now: *control plane (loop + inference + durable state) in vendor cloud; data plane (tool execution) in a disposable sandbox that may be vendor-hosted or customer-hosted*. Anthropic's Managed Agents post is the clearest public articulation; Cursor's BYO execution and Copilot "remote environment" are the same split.
- "PR as the unit of async work" is being extended to "subscription as the unit": agents own a PR/thread until merged, reacting to CI and review bots (Cursor, Copilot Agent Merge).

### Gaps
- Google Gemini API Managed Agents details (hooks, sandbox) not fetched — only the title was seen.
- Jules 2026 architecture: no primary source found; unclear whether Jules was folded into Antigravity.
- Codex Cloud 2026 environment specifics (container image, internet phases, max duration) not found.
- Devin and Factory cloud architecture only from secondary sources.

---

## Q6. Notable 2026 changes and new architecture directions

### Takeaway
2026 themes: (1) **"harness engineering" as a named discipline** (Anthropic, OpenAI, Cursor all publishing on it); (2) **multi-agent at scale for multi-day runs** (Cursor hundreds of agents for weeks, Anthropic planner/generator/evaluator, Claude Code agent teams, parallel-Claude compiler); (3) **brain/hands/session decoupling** and hosted managed agents; (4) **classifier-based autonomy** replacing manual approvals; (5) **harnesses exposed as platforms/protocols** (Codex App Server, Claude Agent SDK, Cursor SDK); (6) **market consolidation and rebrands** (Gemini CLI → Antigravity CLI; Cursor → Grok Build under SpaceX).

### Cited Findings
- Anthropic principle: "find the simplest solution possible, and only increase complexity when needed"; every harness component "encodes an assumption" about model limits that should be stress-tested; "the space of interesting harness combinations doesn't shrink as models improve" — [P](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Managed Agents: harness assumptions "go stale as models improve" (resets became "dead weight" on Opus 4.5); design borrowed from OS virtualization — stable interfaces for "programs as yet unthought of" — [P](https://www.anthropic.com/engineering/managed-agents)
- OpenAI: harness design alone moved ARC-AGI-3 from 13.3% → 38.3% — [P](https://developers.openai.com/blog/codex-as-a-platform); App Server turned from an internal VS Code shim into a stable public protocol driven by JetBrains/Xcode/desktop-app demand — [P](https://openai.com/index/unlocking-the-codex-harness/)
- Cursor: "the prompts matter more" than harness/models; role-specific model choice (planner vs worker) — [P](https://cursor.com/blog/scaling-agents); always-on event-driven agents with /goal — [P](https://cursor.com/changelog/08-19-26)
- Claude Code agent teams (experimental) + cross-session messaging + auto mode classifier for inter-agent messages — [P](https://code.claude.com/docs/en/agent-teams); auto mode launched Mar 2026 — [P](https://www.anthropic.com/engineering/claude-code-auto-mode)
- Context-management debate: Factory's anchored incremental summaries vs Anthropic's regenerate-on-compress vs OpenAI's opaque encrypted compaction — [P](https://factory.ai/news/evaluating-compression); Amp's handoff-instead-of-compaction — [P](https://ampcode.com/news/oracle); Anthropic "session ≠ context window" durable log — [P](https://www.anthropic.com/engineering/managed-agents)
- Google consolidated Gemini CLI + Code Assist into Antigravity CLI/2.0 (May–June 2026) — [P](https://developers.googleblog.com/en/an-important-update-transitioning-gemini-cli-to-antigravity-cli/); SpaceX renamed Cursor to Grok Build (Nov 30 2026), Grok Build TUI gains Cursor's harness; Anthropic/Google models still supported — [S](https://americanbazaaronline.com/2026/12/01/spacex-rebrands-cursor-grok-build-ai-coding-493530/); [S](https://letsdatascience.com/news/spacexsi-renames-cursor-as-grok-build-rewrites-agents-window-3a1a7912)

### Inferences
- The center of gravity moved from "the agent" to "the harness + its runtime services" (durable log, sandbox fleet, policy/classifier, event subscriptions). Model vendors (Anthropic, OpenAI, Google) are productizing the harness as infrastructure; tool vendors (Cursor/Grok Build, Factory, Amp) differentiate on orchestration, context engineering and BYO compute.
- Ownership changes (SpaceX/Cursor; Google closing Gemini CLI source path in favor of a closed Go binary) may reduce the amount of open, inspectable harness code going forward; OpenAI's open-source Codex stack is now the main inspectable frontier harness.

### Gaps
- No primary 2026 posts retrieved from Cognition, Factory (beyond context), or Amp on architecture.
- Model naming in sources (GPT-5.6 Sol, Gemini 4 Neon, Gemini 3.6 Flash) appears in vendor pages but model details were not researched.
- Dates/claims from the Grok Build rename come mostly from press; Cursor's own "joining-spacex" post was seen only as a search result.
