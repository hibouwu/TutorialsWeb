# Multi-agent orchestration, agent frameworks/SDKs, and interoperability protocols (as of Dec 2026)

Notes compiled 2026-12-08. Pre-2025 material is labeled historical. Claims that come only from secondary or vendor sources are labeled as such. Where sources conflict, both are given.

## Q1. Orchestration patterns (orchestrator-worker, sub-agents, agent teams/swarms, handoffs, background agents, debate/verification): published results, costs, failure modes, counterpoints

### Takeaway
The evidence points one way. Multi-agent setups clearly help on breadth-first, parallelizable, read-heavy work such as research, review, and search: Anthropic reported +90.2% on its research system, and Google reported +80.9% for centralized coordination on Finance-Agent. They cost about 15x the tokens of a chat. They hurt on sequential or tightly coupled work: Google measured a 39–70% drop on PlanCraft for every multi-agent variant. By late 2026 the industry had settled on hierarchical patterns: a central lead/orchestrator, isolated workers, shared task lists, and verification gates such as CI or a reviewer. It had largely moved away from free-form peer swarms. Cognition's 2025 "don't build multi-agents" argument (share full context; avoid conflicting implicit decisions) is still the main counterpoint. Even Cognition shipped hierarchical manager agents ("Devin Bots") in Nov 2026.

### Cited Findings

**Orchestrator-worker: Anthropic Research system (June 13, 2025)**
- Architecture: a LeadResearcher agent plans, saves the plan to Memory (because context beyond 200k tokens is truncated), and spawns parallel subagents that search and evaluate results with interleaved thinking. A separate CitationAgent attaches citations at the end. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Result: multi-agent (Claude Opus 4 lead + Claude Sonnet 4 subagents) beat single-agent Claude Opus 4 by **90.2%** on Anthropic's internal research eval. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- On BrowseComp, three factors explained **95%** of performance variance, and token usage alone explained **80%**. The other two were number of tool calls and model choice. Upgrading to Sonnet 4 gave a bigger gain than doubling the token budget on Sonnet 3.7. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Cost: agents use about **4x** the tokens of chat, and multi-agent systems about **15x**. They are only economically viable for high-value tasks. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Poor fit: domains where all agents need the same context or where agents have many dependencies on each other; "most coding tasks", which have fewer truly parallelizable parts than research; and real-time coordination and delegation between agents. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Early failure modes: spawning 50 subagents for simple queries; searching endlessly for nonexistent sources; distracting each other with excessive updates; duplicate work and coverage gaps from vague delegation; continuing after results were already sufficient. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Mitigations: effort-scaling rules embedded in prompts (1 agent with 3–10 calls for simple facts; 2–4 subagents for comparisons; 10+ for complex research), and explicit subagent briefs covering objective, output format, tools/sources, and boundaries. The lead spawns 3–5 subagents in parallel and each subagent runs 3+ tools in parallel, which cut research time by **up to 90%** on complex queries. A tool-testing agent that rewrote a flawed tool description cut task completion time by **40%**. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Production issues: errors compound in stateful long-running agents, so the system resumes from checkpoints instead of restarting. Rainbow deployments avoid breaking in-flight agents. Synchronous execution is a bottleneck, because the lead can't steer subagents and subagents can't coordinate. Async execution is described as future work with state-consistency and error-propagation challenges. Subagents write outputs to external storage and pass back lightweight references to avoid a "game of telephone". — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Evals: start with about 20 real queries, because early effect sizes are large. A single LLM-judge prompt producing a 0.0–1.0 score plus pass/fail matched humans best. Judge end-state outcomes rather than the process. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)

**Counterpoint: Cognition "Don't Build Multi-Agents" (Walden Yan, June 12, 2025)**
- Two principles: (1) "Share context, and share full agent traces, not just individual messages"; (2) "Actions carry implicit decisions, and conflicting decisions carry bad results." — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- Flappy Bird example: parallel subagents build a Mario-style background and a mismatched bird. Sharing the original task does not fix it, because the subagents can't see each other's decisions. — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- Recommendation: a single-threaded linear agent by default. For very long tasks, add a dedicated (fine-tuned, smaller) model that compresses history into key details, events, and decisions. — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- As of June 2025 (historical), Claude Code subagents did not run in parallel with the main agent and mostly answered well-defined questions. Their value was keeping investigative work out of the main context. — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- The original post has no update note or follow-up. — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- Nov 17, 2026: Cognition launched **Devin Bots**, persistent manager agents over teams of Devin coding agents on projects lasting days to weeks. A Bot splits a project into tickets, assigns them to individual Devin sessions, and merges changes after CI and Devin Review pass. — [The New Stack](https://thenewstack.io/cognition-devin-bots-management/); [Fortune](https://fortune.com/2026/11/17/exclusive-cognition-bets-on-devin-bots-coding-agents-in-challenge-to-anthropics-duet-and-openais-dots/)
- Vendor claim, not independently verified: one mobile game studio runs about 20 bots reporting to a manager agent ("Super Jenny") and went from about 50 to 1,900 PRs/week. The New Stack said Cognition had not yet answered how bots coordinate parallel agents or decide when to escalate to humans. — [The New Stack](https://thenewstack.io/cognition-devin-bots-management/)

**Agent teams / swarms: Claude Code agent teams (released with Opus 4.6, Feb 2026)**
- Agent teams shipped alongside Opus 4.6. — [TechCrunch](https://techcrunch.com/2026/02/05/anthropic-releases-opus-4-6-with-new-agent-teams)
- Architecture: a **team lead** session, **teammates** (separate Claude Code instances with their own context windows), a **shared task list** (pending / in progress / completed, with dependencies; claiming uses file locking to avoid races), and a **mailbox** (per-agent JSON inbox files) for direct teammate-to-teammate messaging. Teammates load CLAUDE.md, MCP servers, and skills, but not the lead's conversation history. — [Claude Code docs](https://code.claude.com/docs/en/agent-teams)
- Subagents vs teams: subagents return results to the caller, and their token cost is lower because results are summarized back. Teammates message each other, self-coordinate, and cost more because each one is a full instance. — [Claude Code docs](https://code.claude.com/docs/en/agent-teams)
- Guidance: token costs scale linearly with active teammates. Start with 3–5 teammates and about 5–6 tasks per teammate ("three focused teammates often outperform five scattered ones"). Teams are worse than a single session for sequential tasks, same-file edits, or work with many dependencies. — [Claude Code docs](https://code.claude.com/docs/en/agent-teams)
- Debate/verification pattern built in: the docs' "competing hypotheses" example has 5 teammates trying to disprove each other's theories, to counter anchoring. Hooks (`TeammateIdle`, `TaskCreated`, `TaskCompleted`) act as quality gates. — [Claude Code docs](https://code.claude.com/docs/en/agent-teams)
- Status and limitations: experimental and off by default (`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`). No session resumption for in-process teammates, task status can lag, one team per session, no nested teams, and leadership can't be transferred. Headless/Agent SDK (`-p`) sessions don't spawn teammates. — [Claude Code docs](https://code.claude.com/docs/en/agent-teams)
- Cost multiplier estimates for teams range from about 3–4x to about 7x a single session. These come from secondary guides and conflict with each other. — [morphllm](https://www.morphllm.com/claude-code-agent-teams); [eirwin cost guide](https://eirwin.github.io/agent-team-topologies/docs/cost-guide.html)
- Case study (Nicholas Carlini, Anthropic): **16 agents** across about **2,000 Claude Code sessions** and about **$20,000** in API costs produced a 100,000-line Rust C compiler that builds Linux 6.9 on x86, ARM, and RISC-V. — [Anthropic Engineering](https://www.anthropic.com/engineering/building-c-compiler). A figure of about 2B input tokens appears only in secondary write-ups. — [BetterStack](https://betterstack.com/community/guides/ai/anthropic-ai-agents-c-compiler/)

**Background and proactive agents (late 2026)**
- Anthropic **Claude Duet** (research preview, Oct 21–22, 2026; outlets disagree on the date): a proactive agent that keeps working after the user closes the app. Invited US Pro/Max users only at launch. — [TechRepublic](https://www.techrepublic.com/article/news-anthropic-claude-duet-ai-agent-business-automation/); [AI Business](https://aibusiness.com/agentic-ai/anthropic-rolls-out-claude-duet-enterprises-aren-t-ready)
- OpenAI **Dots**: an always-on proactive agent integrated with Codex, described only in Fortune's framing of the Devin Bots launch. — [Fortune](https://fortune.com/2026/11/17/exclusive-cognition-bets-on-devin-bots-coding-agents-in-challenge-to-anthropics-duet-and-openais-dots/)
- Claude Managed Agents (public beta Apr 8, 2026): multi-agent coordination, where agents launch and direct other agents, is a research-preview feature. — [Claude Platform docs](https://platform.claude.com/docs/en/managed-agents/overview); [Help Net Security](https://www.helpnetsecurity.com/2026/04/09/claude-managed-agents-bring-execution-and-control-to-ai-agent-workflows/)

**Controlled scaling study: Google/MIT "Towards a Science of Scaling Agent Systems" (arXiv 2512.08296, Dec 2025; blog Jan 28, 2026)**
- Setup: 180 configurations, 5 architectures (single-agent; independent, centralized, decentralized, and hybrid multi-agent), 3 LLM families, and 4 benchmarks (Finance-Agent, BrowseComp-Plus, PlanCraft, Workbench). — [Google Research blog](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/); [arXiv](https://arxiv.org/abs/2512.08296)
- On parallelizable work, centralized coordination improved Finance-Agent by **+80.9%** over a single agent. On sequential work, **every** multi-agent variant degraded PlanCraft by **39–70%**. — [Google Research blog](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/)
- Error amplification: **17.2x** for independent multi-agent systems vs **4.4x** for centralized ones, where the orchestrator acts as a validation bottleneck. — [Google Research blog](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/)
- Tool-heavy tasks suffer disproportionately from coordination overhead under fixed budgets. A predictive model (R²=0.513) picked the best architecture for **87%** of held-out configurations. — [Google Research blog](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/)
- "Capability saturation": coordination returns diminish or turn negative once the single-agent baseline exceeds about 45%. This appears in the arXiv v2 abstract, as reported by search snippets, but **not** in the Google blog. Verify against the arXiv version before citing. — [arXiv v2](https://arxiv.org/html/2512.08296v2)

**Failure taxonomy: MAST, "Why Do Multi-Agent LLM Systems Fail?" (Cemri et al., UC Berkeley, arXiv 2503.13657; NeurIPS 2025)**
- 14 failure modes in 3 categories: (i) specification issues, (ii) inter-agent misalignment, and (iii) task verification. Examples include disobeying role spec, loss of conversation history, task derailment, ignoring another agent's input, premature termination, and no/incomplete/incorrect verification. Inter-annotator Cohen's κ = 0.88. — [arXiv](https://arxiv.org/html/2503.13657v3); [NeurIPS](https://neurips.cc/virtual/2025/poster/121528)
- The sources disagree on scale: the NeurIPS abstract cites 1,600+ annotated traces across 7 multi-agent frameworks, while the arXiv v3 text says the taxonomy was derived from 150 traces. The difference is probably taxonomy development vs the final dataset. — [NeurIPS](https://neurips.cc/virtual/2025/poster/121528); [arXiv v3](https://arxiv.org/html/2503.13657v3)

**Debate / verification agents**
- "Debate or Vote" (Choi, Zhu, Li; arXiv 2508.17536; NeurIPS 2025): across 7 NLP benchmarks, a majority vote over the agents' initial answers performs about as well as full multi-agent debate. Most gains come from aggregation (ensembling), not interaction. Debate is modeled as a martingale, so it does not raise expected correctness by itself. — [arXiv](https://arxiv.org/abs/2508.17536v1); [NeurIPS](https://neurips.cc/virtual/2025/poster/116557)
- Counterpoint for LLM-as-judge tasks: a debate framework with adaptive stability detection reportedly beats majority voting when agents share biases or the correct answer is a minority view. I did not read the full paper. — [arXiv 2510.12697](https://arxiv.org/html/2510.12697v1)

**Handoffs (OpenAI)**
- Handoffs, guardrails, and tracing remain core primitives of the OpenAI Agents SDK (secondary source). In OpenAI's own Apr 15, 2026 post, subagents and "code mode" are *planned* features. Some secondary guides describe subagents as already first-class, which conflicts with that. — [OpenAI](https://openai.com/index/the-next-evolution-of-the-agents-sdk/); conflicting: [alicelabs guide](https://alicelabs.ai/en/insights/openai-agents-sdk-guide-2026)

### Inferences
- The positive results (Anthropic Research, Google Finance-Agent, agent-teams review and debugging use cases) all come from **read-heavy, decomposable** tasks. The negative results (PlanCraft, Cognition's coding examples, Anthropic's "most coding tasks") come from **write-heavy, sequential** tasks. Task structure predicts outcomes better than "single vs multi".
- Coding multi-agent systems that work in production (C compiler, Devin Bots, agent teams) reconcile with Cognition's principles by **partitioning the write surface**: separate files or tickets, a shared task list, and CI or reviewer gates. Agents do not co-edit one artifact. In effect, CI and tests replace shared context as the consistency mechanism.
- Token spend is the dominant lever (80% of BrowseComp variance). Much of the multi-agent gain may therefore be "more total context and compute through parallel windows" rather than collaboration as such. "Debate or Vote" supports this reading for reasoning tasks.
- A centralized orchestrator with verification is the safest default: Google's 4.4x vs 17.2x error amplification, MAST's verification failure category, and Anthropic's CitationAgent and LLM judge all point that way.

### Gaps
- No independent, peer-reviewed measurement of token multipliers for Claude Code agent teams, Devin Bots, or OpenAI multi-agent setups. The available numbers are vendor or secondary.
- Per-failure-mode frequencies for MAST could not be extracted reliably from the figure text.
- No primary technical write-up was found on how Claude Duet or OpenAI Dots orchestrate internally.
- Could not confirm whether Anthropic has published updated (post-2025) quantitative results for its Research system.

## Q2. Frameworks/SDKs and runtime architectures; what is converging

### Takeaway
By late 2026 the major SDKs had settled on a common runtime shape:
- an **agent loop/harness** (model + tools + compaction/memory)
- an isolated **sandbox** for code and files
- a **durable session/event log or checkpointer** for resumption
- a **graph/workflow layer** for deterministic orchestration
- standard integrations via **MCP + Agent Skills + AGENTS.md**

The vendor harnesses (Anthropic Managed Agents, OpenAI Agents SDK sandbox harness) separate the "brain" (harness) from the "hands" (sandbox). The framework vendors (Google ADK 2.0, LangGraph 1.0, Microsoft Agent Framework 1.0) moved toward graph/workflow engines with human-in-the-loop and persistence.

### Cited Findings

**Anthropic: Claude Agent SDK / Claude Managed Agents**
- Claude Managed Agents: public beta Apr 8, 2026. A hosted harness plus infrastructure for state, memory, permissions, and scheduled runs. Offers an Anthropic-managed or self-hosted sandbox. Also available via Google Cloud and Claude Platform on AWS. — [Help Net Security](https://www.helpnetsecurity.com/2026/04/09/claude-managed-agents-bring-execution-and-control-to-ai-agent-workflows/); [Claude Platform docs](https://platform.claude.com/docs/en/managed-agents/overview)
- "Decoupling the brain from the hands" (Apr 8, 2026): three virtualized components.
  - **Session**: an append-only event log.
  - **Harness**: the loop that calls Claude and routes tool calls; it runs *outside* the container.
  - **Sandbox**: reached via `execute(name, input) → string` and provisioned lazily via `provision({resources})`.
  - The earlier all-in-one container was a hard-to-recover "pet". — [Anthropic Engineering](https://www.anthropic.com/engineering/managed-agents)
- Resumability: a crashed harness is replaced via `wake(sessionId)` + `getSession(id)` and resumes from the last event. Events are written durably via `emitEvent`. A dead container is treated as a tool-call error and retried on a fresh container. `getEvents()` recovers context lost to compaction. — [Anthropic Engineering](https://www.anthropic.com/engineering/managed-agents)
- Latency: not waiting for a container before inference cut p50 time-to-first-token by about **60%** and p95 by **over 90%**. — [Anthropic Engineering](https://www.anthropic.com/engineering/managed-agents)
- Security: credentials never enter the sandbox. Git tokens are used only at clone time, and MCP OAuth tokens sit in a vault behind a proxy. "Many brains, many hands": stateless harnesses scale horizontally, and sandboxes can be passed between brains. — [Anthropic Engineering](https://www.anthropic.com/engineering/managed-agents)
- The Agent SDK runs Claude Code non-interactively (`-p`). In that mode it does not spawn agent-team teammates; named subagents run as ordinary subagents. — [Claude Code docs](https://code.claude.com/docs/en/agent-teams)

**OpenAI: Agents SDK (Apr 15, 2026 "next evolution") / AgentKit**
- A model-native harness with configurable memory, sandbox-aware orchestration, and Codex-like filesystem tools. Standard integrations are **MCP** (tools), **skills via agentskills.io** (progressive disclosure), **AGENTS.md** (instructions), the shell tool, and apply_patch. — [OpenAI](https://openai.com/index/the-next-evolution-of-the-agents-sdk/)
- Native sandbox execution with built-in providers: Blaxel, Cloudflare, Daytona, E2B, Modal, Runloop, Vercel, or bring-your-own. A `Manifest` describes the workspace mounts (S3/GCS/Azure Blob/R2). Harness and compute are separated so credentials stay out of model-code environments. Built-in **snapshotting and rehydration** restore a run into a fresh container from the last checkpoint. — [OpenAI](https://openai.com/index/the-next-evolution-of-the-agents-sdk/)
- Python first, with TypeScript later. Subagents and code mode are planned. GA at standard API pricing. The example uses `openai-agents>=0.14.0` with `SandboxAgent`. — [OpenAI](https://openai.com/index/the-next-evolution-of-the-agents-sdk/)
- Secondary sources say sandbox agents are in beta and disagree on provider count (seven vs nine). — [DevOps.com](https://devops.com/openai-upgrades-its-agents-sdk-with-sandboxing-and-a-new-model-harness/); [ainewsdesk](https://ainewsdesk.app/openai-agents-sdk-2026-sandbox-harness-update/)
- AgentKit (DevDay, Oct 2025, historical) bundled Agent Builder, ChatKit, and a Connector Registry. A single secondary blog claims the visual Agent Builder is retired on Nov 30, 2026, with the Agents SDK as the migration path. **Unverified.** — [reactify-solutions](https://www.reactify-solutions.com/articles/openai-agents-sdk-agentkit-production-2026)

**Google: ADK 2.0**
- A graph-based execution engine for deterministic flows: routing, fan-out/fan-in, loops, retries, and human-in-the-loop. `BaseAgent` now subclasses `BaseNode`, so agents are nodes in a Workflow Graph. Breaking changes to the agent API, event model, and session schema; 2.0 sessions are readable by ADK 1.28+. — [PyPI google-adk 2.0.0](https://pypi.org/project/google-adk/2.0.0/); [adk.dev/2.0](https://adk.dev/2.0/); [Google Developers Blog](https://developers.googleblog.com/en/why-we-built-adk-20/)
- Rollout: Python workflows from about March 2026; Go 2.0 on Jun 30, 2026; TypeScript 2.0 GA on Aug 21, 2026. — [Google Developers Blog: ADK Go 2.0](https://developers.googleblog.com/en/announcing-adk-go-20/)
- Vendor benchmark (gemini-3.5-flash, mocked APIs): workflows used about 50% fewer tokens and had about 20% lower latency than a vanilla LLM agent. — [Google Developers Blog](https://developers.googleblog.com/en/why-we-built-adk-20/)

**LangChain: LangGraph 1.0 (Oct 2025, historical baseline)**
- Billed as "the first stable major release in the durable agent framework space". Durable execution with checkpointing, persistence, streaming, and human-in-the-loop interrupts are first-class. No breaking changes except deprecating `langgraph.prebuilt`, moved to LangChain 1.0's `create_agent`. Typed interrupts were added to `StateGraph`. — [LangChain blog](https://blog.langchain.com/langchain-langgraph-1dot0); [LangGraph v1 release notes](https://docs.langchain.com/oss/python/releases/langgraph-v1)

**Microsoft: Agent Framework**
- Introduced Oct 1, 2025 as the unification of Semantic Kernel (enterprise foundations) and AutoGen (multi-agent orchestration). — [Microsoft Foundry blog](https://devblogs.microsoft.com/foundry/introducing-microsoft-agent-framework-the-open-source-engine-for-agentic-ai-apps/)
- 1.0 GA for .NET and Python on Apr 3, 2026; InfoQ says Apr 2. Migration assistants for SK/AutoGen are provided. — [Microsoft devblog](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-version-1-0/); [Visual Studio Magazine](https://visualstudiomagazine.com/articles/2026/04/06/microsoft-ships-production-ready-agent-framework-1-0-for-net-and-python.aspx)
- Sources differ on predecessor status. Some say both SK and AutoGen are in maintenance mode. Visual Studio Magazine says AutoGen gets only bug and security fixes while SK "remains active". — [Visual Studio Magazine](https://visualstudiomagazine.com/articles/2026/04/06/microsoft-ships-production-ready-agent-framework-1-0-for-net-and-python.aspx)
- The Agent Harness and Foundry Hosted Agents later reached GA (InfoQ, Aug 2026). — [InfoQ](https://infoq.com/news/2026/08/agent-framework-harness-ga)

**Others (mostly secondary sources)**
- Pydantic AI: type-safe Python agents with durable execution via external engines (Temporal, DBOS, Prefect, Restate). Its Temporal integration is partner-built. — [Neon guide](https://neon.com/guides/best-agent-frameworks-2026); [Temporal blog](https://temporal.io/blog/ai-framework-integrations)
- Mastra: the leading TypeScript framework, with workflows that suspend/resume and built-in memory. Reported 1.0 in Jan 2026 (secondary). Partner-built Temporal integration. — [Neon guide](https://neon.com/guides/best-agent-frameworks-2026); [Temporal blog](https://temporal.io/blog/ai-framework-integrations)
- CrewAI: positioned for role-based multi-agent "crews" and fast prototypes. Its native memory is local (ChromaDB/SQLite). — [Neon guide](https://neon.com/guides/best-agent-frameworks-2026)
- DSPy: treated as a prompt/program optimization ("LM compilation") tool rather than an agent runtime. — [Neon guide](https://neon.com/guides/best-agent-frameworks-2026)
- AWS Strands, Vercel AI SDK, and the Gemini SDK all have GA Temporal integrations (Oct 30, 2026). — [Temporal blog](https://temporal.io/blog/ai-framework-integrations)
- Cloudflare Agents SDK: agents are Durable Objects with built-in SQLite that hibernate when idle, with zero idle cost per the docs. "Project Think" adds primitives for durable execution, sub-agents, sandboxed code execution, and persistent sessions. — [Cloudflare docs](https://developers.cloudflare.com/agents/concepts/long-running-agents/); [Cloudflare blog tag](https://blog.cloudflare.com/tag/durable-objects/)

### Inferences
- **Convergence 1: harness/compute split.** Anthropic (Managed Agents) and OpenAI (Agents SDK sandbox) independently moved the loop outside the sandbox, kept credentials out of model-code environments, and made sandboxes disposable and swappable. Their stated reasons are the same: prompt-injection containment and failure recovery.
- **Convergence 2: event log / checkpoint as source of truth.** These are the same idea at different layers: Anthropic's append-only session plus `wake()`, OpenAI's snapshot/rehydrate, LangGraph checkpointers, ADK 2.0 session schema, and Temporal event history.
- **Convergence 3: graphs for the deterministic parts, LLM loops for the open-ended parts.** ADK 2.0, LangGraph, and MAF workflows all wrap agents as nodes in a graph. Google's own benchmark claims token and latency savings from moving deterministic steps out of the LLM loop.
- **Convergence 4: the "context triad".** OpenAI's SDK explicitly adopts MCP (tools) + Agent Skills (procedural knowledge) + AGENTS.md (repo instructions), all now under AAIF. Vendor SDKs now differ mainly in model tuning and hosting, not in integration format.
- Multi-agent primitives (handoffs, agent-as-tool, subagents, teams) are present everywhere, but vendors still label them research preview, planned, or experimental (Managed Agents multi-agent; OpenAI subagents "planned"; Claude Code agent teams "experimental"). That suggests the single-agent harness is the mature product and multi-agent is the frontier.

### Gaps
- Could not re-fetch Anthropic's "Building agents with the Claude Agent SDK" post (redirect → 404), so specifics of the Claude Agent SDK rename and loop description are not cited here.
- No primary sources for CrewAI, DSPy, Mastra, or Pydantic AI 2026 release notes. Version numbers in secondary sources conflict.
- The AgentKit/Agent Builder deprecation claim is unverified against OpenAI.
- No independent benchmark compares frameworks on reliability or cost.

## Q3. Protocols: MCP, A2A, AG-UI, ACP (Agent Client Protocol), Agent Skills, AGENTS.md: status and adoption

### Takeaway
The protocol layer consolidated under the Linux Foundation's **Agentic AI Foundation (AAIF)**: MCP, goose, and AGENTS.md at founding (Dec 9, 2025), then agentgateway, **A2A** (Aug 17, 2026), and **Agent Skills** (Oct 22, 2026). MCP's **2026-07-28** revision made it **stateless**. It removed sessions and the initialize handshake, moved Tasks to an extension, replaced server-initiated requests with Multi Round-Trip Requests, and deprecated Roots, Sampling, and Logging. A2A hit v1.0 in March 2026. ACP (Zed/JetBrains) became the editor↔agent standard, with a registry launched Jan 2026. AG-UI is the agent↔frontend protocol but has thinner, mostly vendor-reported adoption data.

### Cited Findings

**Agentic AI Foundation (AAIF)**
- Formed Dec 9, 2025 under the Linux Foundation with founding projects MCP (Anthropic), goose (Block), and AGENTS.md (OpenAI). Platinum members at $350k each: AWS, Anthropic, Block, Bloomberg, Cloudflare, Google, Microsoft, and OpenAI. Technical steering committees set roadmaps, and no single member has unilateral control. — [Linux Foundation press release](https://linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation); [TechCrunch](https://techcrunch.com/2025/12/09/openai-anthropic-and-block-join-new-linux-foundation-effort-to-standardize-the-ai-agent-era/)
- AGENTS.md: released by OpenAI in Aug 2025 and adopted by **60,000+** open-source projects at AAIF launch. — [Linux Foundation press release](https://linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation)
- AAIF projects as of Aug 2026: AGENTS.md, goose, MCP, agentgateway (traffic mediation), and A2A. — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif)

**MCP spec evolution**
- **2025-11-25 revision**:
  - OpenID Connect Discovery for auth servers
  - icons metadata
  - incremental scope consent via `WWW-Authenticate`
  - tool-name guidance
  - **URL-mode elicitation**
  - **tool calling inside sampling** (`tools`/`toolChoice`)
  - **OAuth Client ID Metadata Documents (CIMD)** as the recommended client registration
  - **experimental Tasks** for durable requests with polling and deferred results
  - JSON Schema 2020-12 as the default dialect
  - Governance: formal governance structure, Working/Interest Groups, and SDK tiering. — [MCP changelog 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/changelog)
- **2026-07-28 revision** (current). Major changes:
  - Removes protocol-level sessions and `Mcp-Session-Id`. Cross-call state now uses explicit server-minted handles passed as tool arguments (SEP-2567).
  - Removes the `initialize` handshake. Every request carries its protocol version and capabilities in `_meta`. A new required `server/discover` RPC (SEP-2575).
  - `subscriptions/listen` replaces the GET endpoint and `resources/subscribe`.
  - Removes `ping`, `logging/setLevel`, and roots list_changed.
  - **Tasks move to an official extension** (`io.modelcontextprotocol/tasks`): poll with `tasks/get`, send client input with `tasks/update`, and servers may return task handles unsolicited (SEP-2663).
  - **Multi Round-Trip Requests (MRTR)** replace server-initiated `sampling/createMessage`, `elicitation/create`, and `roots/list`. The server returns `resultType: "input_required"` and the client retries with `inputResponses` (SEP-2322).
  - SSE resumability (`Last-Event-ID`) is removed. — [MCP changelog 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- 2026-07-28 minor changes:
  - an `extensions` capability field
  - OpenTelemetry `traceparent`/`tracestate`/`baggage` propagation in `_meta`
  - a recommended deterministic `tools/list` order to improve LLM prompt-cache hit rates
  - required `Mcp-Method`/`Mcp-Name` HTTP headers
  - `ttlMs`/`cacheScope` caching hints
  - RFC 9207 `iss` validation
  - `application_type` in Dynamic Client Registration
  - credentials bound to the issuing auth server
  - any JSON Schema 2020-12 keywords allowed in tool schemas. — [MCP changelog 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- 2026-07-28 deprecations: **Roots, Sampling, and Logging** (suggested replacements: tool params or resource URIs; direct LLM provider APIs; stderr/OpenTelemetry), the HTTP+SSE transport, and **Dynamic Client Registration (in favor of CIMD)**. A feature lifecycle policy now guarantees a **minimum 12-month deprecation window**, and the SEP process is formalized as PR-based. — [MCP changelog 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- Release timeline: RC on 2026-05-21, beta SDKs on 2026-06-29, final on 2026-07-28. SDKs include Python `mcp` 2.3.0 and TypeScript SDK 2.4.0. These come from secondary sources that sometimes disagree. — [futurecraft.pro](https://futurecraft.pro/blog/mcp-spec-2026-07-28/); [Praesidia](https://praesidia.ai/blog/mcp-2026-spec-revision-stateless-core-cimd)

**A2A (Agent2Agent)**
- Launched by Google in Apr 2025 and became a Linux Foundation project on Jun 23, 2025. Founding orgs were AWS, Cisco, Google, Microsoft, Salesforce, SAP, and ServiceNow. IBM's Agent Communication Protocol (ACP) **merged into A2A in Aug 2025**. — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif); [Linux Foundation](https://linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents)
- **v1.0** (first stable spec, Mar 2026; one secondary source gives Mar 12) added multi-protocol bindings, version negotiation, multi-tenancy, and **signed agent cards**. — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif)
- Adoption: **150+** organizations (LF release, Apr 9, 2026). Production uses include Huawei Celia on HarmonyOS, Tencent WeChat, Google Cloud, Azure AI Foundry, and AWS Bedrock AgentCore. It pairs with AP2 (Agent Payments Protocol) for agentic commerce. — [Linux Foundation](https://www.linuxfoundation.org/press/a2a-protocol-surpasses-150-organizations-lands-in-major-cloud-platforms-and-sees-enterprise-production-use-in-first-year); [AAIF blog](https://aaif.io/blog/a2a-joins-aaif)
- **Joined AAIF Aug 17, 2026.** — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif); [Axios](https://axios.com/2026/08/17/a2a-agentic-ai-foundation-open-ai-standards). Some secondary blogs give Aug 20 or Aug 27, which conflict with the primary source.

**Agent Skills**
- A skill is a folder with `SKILL.md` plus scripts and reference material. Launched Oct 2025, published as an open standard (agentskills.io) in Dec 2025, and **donated to AAIF on Oct 22, 2026** (name, logo, GitHub org, domain). — [Anthropic](https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation)
- Adoption: **70+ agent platforms** (including ChatGPT, Cursor, GitHub Copilot, VS Code), **1M skills published**, and **~280M installs**. Maintained by individual engineers from Anthropic, Google, OpenAI, and others. Lead maintainers are David Soria Parra and Mahesh Murag. The roadmap covers versioned releases, a proposal process, and security guidance. — [Anthropic](https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation)
- OpenAI's Agents SDK supports skills via agentskills.io for progressive disclosure. — [OpenAI](https://openai.com/index/the-next-evolution-of-the-agents-sdk/)

**ACP: Agent Client Protocol (Zed), editor ↔ coding agent**
- Created by Zed in Aug 2025 under Apache 2.0. JetBrains joined in Oct 2025. Often described as "LSP for agents". — [JetBrains blog](https://blog.jetbrains.com/ai/2025/10/jetbrains-zed-open-interoperability-for-ai-coding-agents-in-your-ide/); [Zed ACP](https://zed.dev/acp)
- The **ACP Registry** launched Jan 28, 2026 as a joint Zed/JetBrains effort (beta, curated agents that support auth). Agents register once for every ACP-compatible client. — [Zed blog](https://zed.dev/blog/acp-registry); [JetBrains blog](https://blog.jetbrains.com/ai/2026/01/acp-agent-registry/)
- Secondary and unverified: Cursor joined the registry in Mar 2026, and about 50 agents implemented the spec by Jun 2026. — [JetBrains zh blog](https://blog.jetbrains.com/zh-hans/ai/2026/03/acp-agent-registry/)
- Naming collision: IBM's "ACP" (Agent Communication Protocol) is a different protocol, merged into A2A in Aug 2025. — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif)

**AG-UI (Agent–User Interaction protocol, CopilotKit)**
- An open, event-based protocol for streaming agent state and events to user-facing apps, positioned as the agent↔user counterpart to MCP (agent↔tools) and A2A (agent↔agent). — [CopilotKit](https://www.copilotkit.ai/blog/introducing-ag-ui-the-protocol-where-agents-meet-users); [AG-UI README](https://raw.githubusercontent.com/ag-ui-protocol/ag-ui/HEAD/README.md)
- Vendor claims (undated post): 9,000+ GitHub stars and 2M+ agent-user interactions per week. — [CopilotKit blog](https://www.copilotkit.ai/blog/ag-ui-is-redefining-the-agent-user-interaction-layer)
- Integrations: Google published an ADK + AG-UI guide. Secondary: Microsoft Agent Framework added first-party AG-UI in Nov 2025, and AWS Bedrock AgentCore Runtime in Mar 2026. — [Google Developers Blog (ja)](https://developers.googleblog.com/ja/delight-users-by-combining-adk-agents-with-fancy-frontends-using-ag-ui/); [Qiita](https://qiita.com/Yushi88/items/c0848fb0942a3d91f742)
- AG-UI is **not** listed among AAIF projects (Aug 2026). — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif)

### Inferences
- The stack has layered roles:
  - MCP = agent↔tool/data (vertical)
  - A2A = agent↔agent (horizontal; cross-org, opaque agents)
  - ACP = agent↔editor/client
  - AG-UI = agent↔end-user UI
  - Agent Skills + AGENTS.md = context/knowledge packaging

  Everything except AG-UI and ACP now sits under one neutral foundation.
- MCP 2026-07-28 deliberately makes MCP look more like a plain stateless HTTP/RPC API that gateways and load balancers can cache and route. It drops the "smart bidirectional session" features (sampling, roots, server-initiated elicitation) that few clients implemented. Long-running work moves into the Tasks extension. This is a breaking change for remote MCP servers and gateways.
- MCP's deprecation of Sampling pushes "server calls the model" patterns toward direct provider APIs or toward A2A. That reinforces MCP as a tool protocol, not an agent-to-agent protocol.
- The deterministic `tools/list` ordering requirement, introduced for prompt-cache hits, shows protocol design now optimizing for LLM inference economics.

### Gaps
- Could not access an official MCP adoption count (servers, clients) for 2026, or the MCP Registry's status.
- No primary data on A2A v1.0 spec details beyond the AAIF blog summary. The exact v1.0 date (Mar 12) is secondary.
- AG-UI adoption numbers are vendor-only. No independent figures were found.
- No primary confirmation of ACP adoption counts after Jan 2026.
- No information on whether AGENTS.md has had spec changes since joining AAIF.

## Q4. Durable execution and workflow engines for agents (Temporal, Restate, Inngest, DBOS, Cloudflare): making agent loops resumable

### Takeaway
Resumability is now built in at three layers:
1. **Vendor harnesses**: Anthropic's session log + `wake()`, and OpenAI's sandbox snapshot/rehydrate.
2. **Frameworks**: LangGraph checkpointers, ADK 2.0 sessions, and Mastra/Cloudflare suspend-resume.
3. **General durable-execution engines**: Temporal is the most integrated, with GA plugins for the OpenAI Agents SDK, Google ADK, LangGraph, Strands, Vercel AI SDK, and the Gemini SDK as of Oct 30, 2026.

The common technique is to treat every model call and tool call as a recorded, replayable step (an "activity") and to wait for human approval without holding compute.

### Cited Findings
- Temporal × OpenAI Agents SDK: Python public preview on Jul 30, 2025; **Python GA on Mar 23, 2026**. — [Temporal changelog](https://temporal.io/changelog/open-ai-agents-sdk-integration-pp); [Temporal blog](https://temporal.io/blog/announcing-openai-agents-sdk-integration)
- Temporal AI integrations GA (Oct 30, 2026): Google ADK (Python/Go/TS), OpenAI Agents SDK (Python/TS), AWS Strands (Python/TS), LangGraph (Python), LangSmith (Python/TS), Vercel AI SDK (TS), and Gemini SDK (Python). Partner-built: Pydantic AI, Mastra, Braintrust. All are built on Temporal's Plugin API and live in `temporalio/ai-integrations`. — [Temporal blog](https://temporal.io/blog/ai-framework-integrations)
- How the Temporal integrations work:
  - Workflows hold coordination logic, and Activities handle model calls and side effects (e.g., `TemporalModel` runs each model call as an Activity).
  - On restart, Temporal replays the event history and **reuses recorded Activity results instead of re-calling the model or tools**.
  - Framework-level retries are disabled so Temporal owns retries and timeouts.
  - Agents wait for human approval without polling or holding a worker.
  - Token streaming via Workflow Streams is in public preview. — [Temporal blog](https://temporal.io/blog/ai-framework-integrations)
- Temporal also announced agentic sandbox support for the OpenAI Agents SDK (Replay 2026). — [Temporal blog](https://temporal.io/blog/introducing-temporal-and-agentic-sandboxes-openai-agents-sdk); [Replay 2026](https://temporal.io/blog/replay-2026-product-announcements)
- Anthropic Managed Agents: the harness is stateless and the session log lives outside it. Crash recovery uses `wake(sessionId)` + `getSession(id)`, and container death becomes a retryable tool error. — [Anthropic Engineering](https://www.anthropic.com/engineering/managed-agents)
- OpenAI Agents SDK: snapshotting and rehydration restore a run into a fresh container from the last checkpoint when a sandbox fails or expires. — [OpenAI](https://openai.com/index/the-next-evolution-of-the-agents-sdk/)
- LangGraph 1.0: checkpointing and persistence let a run resume after a server restart or after a human responds to an interrupt. — [LangGraph v1 release notes](https://docs.langchain.com/oss/python/releases/langgraph-v1)
- Anthropic Research system (2025): "resume from where the agent was when the errors occurred" via checkpoints, plus retry logic, rather than restarting. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Cloudflare:
  - Agents are Durable Objects that hibernate when idle ("an agent that is 99% dormant… still costs you 100% of a server" on a VM; the docs say Durable Objects idle cost is zero), with state in built-in SQLite.
  - Guidance by duration: seconds use request handling; minutes use `keepAlive()`/`startFiber()`; minutes to hours use Workflows; hours to days use start, hibernate, and wake on completion.
  - `waitForEvent()` pauses Workflows for hours or days for human approval. `AgentWorkflow` links a Workflow to its originating Agent.
  - Docs versions vary (agents 0.20–0.34). — [Cloudflare long-running agents docs](https://developers.cloudflare.com/agents/concepts/long-running-agents/); [Cloudflare durable agents](https://developers.cloudflare.com/workflows/get-started/durable-agents)
- MCP Tasks extension (2026-07-28): protocol-level durable requests using polling `tasks/get` and client input `tasks/update`. — [MCP changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- Restate, DBOS, and Inngest (secondary comparison blogs only):
  - Restate wraps LLM calls in `ctx.run`, has Vercel AI SDK and OpenAI Agents SDK integrations, and is described as BSL-licensed and the youngest option.
  - DBOS is Postgres-based, with OpenAI Agents and Pydantic AI integrations.
  - Inngest memoizes each model and tool call as a step. One comparison says step caps make it a poor fit for long loops; that is an opinion.

  — [reactify-solutions](https://www.reactify-solutions.com/articles/durable-ai-agents-2026); [Cadenya](https://cadenya.com/other-content/durable-execution-for-ai-agents); [beri.net](https://www.beri.net/article/temporal-vs-inngest-vs-restate-vs-dbos-durable-execution-agent-cost)

### Inferences
- The "replay with recorded LLM results" model fits non-deterministic LLM loops well: the LLM call is treated as a side effect whose output is journaled, so replay is deterministic.
- Two architectural families are visible. (a) **Journal/replay engines** (Temporal, Restate, DBOS, Inngest) wrap an existing SDK. (b) **Harness-native session logs** (Anthropic Managed Agents, OpenAI sandbox snapshots, LangGraph checkpointers) build durability into the agent runtime. Vendors are absorbing (b) into hosted offerings, while (a) serves teams that want cloud or model portability.
- Human-in-the-loop waits (hours to days) without holding compute are the killer feature across all of these systems. That matches the rise of background and proactive agents (Duet, Dots, Devin Bots).

### Gaps
- No primary-source confirmation of Restate, DBOS, or Inngest agent-integration status or dates for 2026. Comparison blogs conflict on details and pricing.
- No Temporal integration for the Claude Agent SDK appears in Temporal's GA list. Could not confirm whether one exists elsewhere.
- No published reliability numbers (e.g., resume success rates) from any vendor.

## Q5. Observability/evals infrastructure for agent traces (OpenTelemetry GenAI semconv, Langfuse, Braintrust, etc.): brief

### Takeaway
OpenTelemetry's GenAI semantic conventions are the de facto trace schema, built around `invoke_agent` → `chat` / `execute_tool` spans. As of 2026 they were still **Development (not Stable)** and were split into their own repo to iterate faster. MCP 2026-07-28 now standardizes OTel trace-context propagation through `_meta`, so traces can cross agent↔tool boundaries.

### Cited Findings
- The GenAI agent-span conventions define `invoke_agent` spans with client (remote) and internal (in-process) variants. Sub-agents nest as further `invoke_agent` spans with `chat` and `execute_tool` children. The page carries Development status. — [OpenTelemetry semconv: GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/index.md); [semantic-conventions-genai repo](https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/gen-ai-agent-spans.md)
- None of the `gen_ai.*` registry items were Stable as of mid-2026. The GenAI conventions moved to a separate `semantic-conventions-genai` repo on Jun 12, 2026 (v1.42.0) to iterate faster (secondary). — [DEV (azena-ai)](https://dev.to/azena-ai/opentelemetrys-genai-semantic-conventions-are-not-stable-yet-heres-what-actually-shipped-in-2026-3mke); [Dash0](https://www.dash0.com/knowledge/opentelemetry-genai-semantic-conventions-explained)
- MCP 2026-07-28 documents `traceparent`/`tracestate`/`baggage` propagation in `_meta` (SEP-414) and recommends OpenTelemetry in place of the deprecated MCP Logging feature. — [MCP changelog 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- Temporal ships GA integrations with LangSmith and a partner-built Braintrust integration, linking durable-execution history with eval/trace platforms. — [Temporal blog](https://temporal.io/blog/ai-framework-integrations)
- Anthropic's Research system relies on full production tracing of agent decision patterns and interaction structures without reading individual conversations, plus LLM-judge rubrics and human testing. — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- The OpenAI Agents SDK harness includes built-in tracing as a core primitive (secondary). — [DevOps.com](https://devops.com/openai-upgrades-its-agents-sdk-with-sandboxing-and-a-new-model-harness/)
- MAST's LLM-as-judge pipeline for labeling failure modes in traces is open-sourced, and can serve as an automated multi-agent trace classifier. — [arXiv](https://arxiv.org/html/2503.13657v3)

### Inferences
- For multi-agent systems, the key observability need is **cross-agent trace stitching**: nested `invoke_agent` spans, propagation across MCP and A2A, and durable-execution event history. The pieces exist but are not yet stable standards.
- Eval practice has converged on end-state, LLM-judge rubrics plus failure taxonomies such as MAST, rather than exact-trajectory matching.

### Gaps
- Did not fetch primary 2026 product updates for Langfuse, Braintrust, Arize/Phoenix, or LangSmith. No citable feature or adoption specifics for them here beyond the Temporal integration list.
- No source found for an OTel GenAI stabilization timeline.
- Could not confirm whether A2A v1.0 mandates OTel trace propagation.
