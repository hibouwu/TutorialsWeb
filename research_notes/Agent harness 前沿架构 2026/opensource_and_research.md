# Open-source agent harnesses and research on harness/scaffold design (as of 2026-12-08)

Scope notes: work dated 2025 through Dec 2026 is the main focus. 2024 papers (SWE-agent ACI, CodeAct, ADAS, AFlow, OpenHands platform paper, MLE-bench, OSWorld) are marked **[foundational]**. GitHub star counts and archive status come from the GitHub REST API, queried 2026-12-08. Many 2026 arXiv preprints below are not peer-reviewed, and some were checked only at the abstract level (marked "abstract-level").

---

## Q1. Architectures of open-source harnesses: what design choices differ?

### Takeaway
By late 2026 the open-source field has split into four groups:
- **SDK/runtime cores** that products are built on: the OpenHands V1 SDK (event-sourced), the Cline SDK and goose's Rust oi-kit.
- **Deliberately minimal bash-only harnesses**: mini-swe-agent and Terminus 2.
- **Terminal/IDE products** built around LSP, MCP and ACP: OpenCode, Crush, Qwen Code, Kilo, Kimi Code.
- **Code-as-action libraries**: smolagents.

Several 2024–25 projects have since been shut down or archived: Roo Code, Continue, and the legacy Python Kimi CLI. The Agent Client Protocol (ACP) has become the common way to plug any harness into any front end.

### Cited Findings

#### OpenHands (V1 Software Agent SDK)
- The OpenHands Software Agent SDK paper is arXiv:2511.03690, submitted 5 Nov 2025 and revised to v2 in April 2026. It appeared at MLSys 2026 as an oral — [arXiv](https://arxiv.org/abs/2511.03690v1); [MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/8ae9cf363ea625161f885b798c1f1f78-Abstract-Conference.html)
- Core design: an event-sourced state model with deterministic replay, an immutable agent configuration, and a typed tool system with MCP integration — [arXiv 2511.03690](https://arxiv.org/html/2511.03690v2)
- The SDK is split into four packages: `openhands.sdk` (Agent, Conversation, LLM, Tool, MCP and the event system), tool implementations, workspaces (execution environments) and a REST/WebSocket agent server — [arXiv 2511.03690](https://arxiv.org/html/2511.03690v1)
- In a 15-day production comparison, V1 cut system-attributable failures by 61% relative to V0, and event-sourcing overhead was negligible — [arXiv 2511.03690](https://arxiv.org/abs/2511.03690v1)
- The paper compares 31 features against the OpenAI Agents SDK, Claude Agent SDK and Google ADK. It is MIT-licensed — [arXiv 2511.03690](https://arxiv.org/html/2511.03690v2)
- The SDK exposes Python, TypeScript and REST APIs. An agent can use the local machine as its workspace or run in ephemeral Docker/Kubernetes workspaces through the Agent Server. The SDK is the engine behind the OpenHands CLI and OpenHands Cloud. The minimal agent is `Agent(llm, tools=[TerminalTool, FileEditorTool, TaskTrackerTool])` plus `Conversation(...).run()` — [OpenHands/software-agent-sdk README](https://github.com/OpenHands/software-agent-sdk)
- The main OpenHands repo (about 95.1k stars) now centres on "Agent Canvas". It can run OpenHands or third-party agents (Claude Code, Codex, Gemini CLI, Pi, OpenCode, or any ACP-compatible agent) across local, remote and cloud backends, using the Agent Server REST API underneath — [OpenHands/OpenHands README](https://github.com/OpenHands/OpenHands)
- [foundational] The original OpenHands (formerly OpenDevin) platform paper is from 2024 — [arXiv 2407.16741](https://arxiv.org/abs/2407.16741)

#### SWE-agent → mini-swe-agent
- [foundational] SWE-agent introduced the "agent-computer interface" (ACI): custom commands for viewing, searching and editing files. It reached 12.5% pass@1 on SWE-bench and 87.7% on HumanEvalFix, and argued that interface design changes agent behaviour and performance — [arXiv 2405.15793](https://arxiv.org/abs/2405.15793)
- mini-swe-agent is now at v2. Its README:
  - Calls it the default choice over SWE-agent.
  - Says the agent class is about 100 lines of Python, scores above 74% on SWE-bench Verified, and "does not have any tools other than bash — it doesn't even need to use the tool-calling interface of the LMs".
  - Describes a completely linear history (the trajectory is the message list) and a fresh `subprocess.run` per action instead of a stateful shell, which makes sandboxing as simple as swapping in `docker exec`.
  - Recommends it for fine-tuning and RL so as not to overfit to one scaffold.
  — [SWE-agent/mini-swe-agent README](https://github.com/SWE-agent/mini-swe-agent)
- The same README reports adoption by Meta, NVIDIA, IBM, Nebius, Anyscale, Princeton and Stanford. It also says mini-swe-agent powers Ramp's SWE-Bench and "beats Claude Code and Codex on DeepSWE". These are the project's own claims — [README](https://github.com/SWE-agent/mini-swe-agent)
- Milestone: mini-SWE-agent scored 65% on SWE-bench Verified in 100 lines of Python in July 2025 — [swebench.com news](https://swebench.com/)

#### Aider
- Repo map: aider builds a map of classes and function signatures across the repository. To fit a token budget (`--map-tokens`, default 1k), it runs a graph-ranking algorithm over a graph whose nodes are source files and whose edges are dependencies, and sends only the most relevant parts — [aider docs: repomap](https://aider.chat/docs/repomap.html)
- Edit formats:
  - `whole`: rewrite the entire file.
  - `diff`: search/replace blocks in git-merge-conflict style.
  - `diff-fenced`: file path inside the fence, mainly for Gemini models.
  - A per-model optimal format is chosen by default and can be overridden with `--edit-format`.
  — [aider docs: edit formats](https://aider.chat/docs/more/edit-formats.html)
- Aider automatically lints and tests after each change and fixes the problems it finds. It also runs LLM leaderboards — [Aider-AI/aider README](https://github.com/Aider-AI/aider); [leaderboards](https://aider.chat/docs/leaderboards/)
- The repo has about 50.4k stars, but its last push was 2026-05-22. Activity is much lower than OpenCode, Cline or goose, which pushed on 2026-12-08 — [GitHub API: Aider-AI/aider](https://github.com/Aider-AI/aider)

#### OpenCode (formerly sst/opencode, now anomalyco/opencode)
- The repo is the largest open-source coding-agent repo by stars, at about 231.8k. It ships two built-in agents:
  - `build`: full access.
  - `plan`: read-only; denies file edits by default and asks before running bash.
  Install paths now point to "v2" (`opencode.ai/v2/install`, `opencode-v2`), and there is a desktop app in beta — [anomalyco/opencode README](https://github.com/anomalyco/opencode)
- The documentation covers LSP server integration for diagnostics, a client/server architecture ("Server" and "SDK" pages), ACP support, Agent Skills, Plugins, Custom Tools and Policies. The V1 docs are now labelled "a previous version" — [opencode.ai/docs/lsp](https://opencode.ai/docs/lsp/); [opencode.ai/docs/server](https://opencode.ai/docs/server/)

#### Cline / Roo Code / Kilo Code
- Cline (about 72.1k stars) is now built as a shared agent core with several front ends:
  - `@cline/sdk` (Node.js), a CLI with headless CI/CD mode, a desktop app (Tauri shell, Bun sidecar, Next.js UI), a VS Code extension and a JetBrains plugin (the JetBrains plugin is not open-sourced).
  - Plan/Act modes, human-in-the-loop approval for every edit and command, `.clinerules`, and Skills.
  - The agent watches linter and compiler errors while it works.
  — [cline/cline README](https://github.com/cline/cline)
- **Roo Code has been shut down.** The README says "The Roo Code Extension was shut down on May 15th" and points users to ZooCode (a community fork) and Cline, "from where Roo Code originated". The repo is archived. Its signature design was Modes (Code, Architect, Ask, Debug, Custom) — [RooCodeInc/Roo-Code README](https://github.com/RooCodeInc/Roo-Code)
- Kilo Code (about 28.2k stars):
  - `main` no longer accepts features; new work goes to a `v2` branch.
  - "Kilo CLI is a fork of OpenCode."
  - Agents: Code, Plan, Ask, Debug and custom. Offers 500+ models, a marketplace for agents, skills, MCP servers and plugins, a cloud agent, and PR code reviews.
  — [Kilo-Org/kilocode README](https://github.com/Kilo-Org/kilocode)

#### goose (formerly Block's, now under the Linux Foundation's AAIF)
- The repo moved to `aaif-goose/goose` (about 57.4k stars). goose is "part of the Agentic AI Foundation (AAIF) at the Linux Foundation" — [aaif-goose/goose README](https://github.com/aaif-goose/goose)
- Architecture:
  - **oi-kit** is a set of reusable Rust components for building an agent from a state machine, operations (tool execution, approvals, compaction), tools, model providers and context management.
  - Agents can resume from persisted state and run natively, on servers or in WebAssembly hosts.
  - Local models can be loaded in-process, and goose connects to 85+ providers.
  - Tools come through MCP. `goose acp` exposes goose as an ACP agent backend, and the goose desktop app talks to its own backend over ACP.
  — [aaif-goose/goose README](https://github.com/aaif-goose/goose)

#### Continue
- **Continue is no longer maintained.** "The continuedev/continue repository is no longer actively maintained and is read-only." A final 2.0.0 release covered the VS Code extension, CLI and JetBrains plugin — [continuedev/continue README](https://github.com/continuedev/continue)

#### Crush (Charm)
- Crush is written in Go and has about 29.3k stars. Features:
  - LSP-enhanced context ("uses LSPs for additional context, just like you do").
  - MCP over http, stdio and sse, plus support for pushing events into a session via "Claude Channels".
  - Model switching mid-session with context preserved, multiple sessions per project, and hooks and skills.
  - An official provider, Hyper, which serves open-weight models tuned for Crush.
  — [charmbracelet/crush README](https://github.com/charmbracelet/crush)

#### Qwen Code
- Qwen Code (about 31.2k stars) "was originally based on Google Gemini CLI v0.8.2". It stopped syncing with upstream from v0.1 and is now a multi-protocol harness (OpenAI, Anthropic, Gemini and Qwen APIs). Built-in features include Auto-Memory, Skills, SubAgents, MCP, and experimental Agent Teams, Agent Arena and Dynamic Workflows. "Qwen Code 1.0 Preview brings together the agent harness capabilities of Qoder and Qwen Code" — [QwenLM/qwen-code README](https://github.com/QwenLM/qwen-code)

#### Kimi CLI → Kimi Code CLI
- The Python Kimi CLI (about 11.4k stars) is **archived**. It has been replaced by Kimi Code CLI (`MoonshotAI/kimi-code`), and the old packages (`kimi-cli`, `kosong`, `pykaos`, `kimi-sdk`) are archived too. The legacy CLI was an ACP agent server (`kimi acp`, used with Zed and JetBrains) and had a shell-command mode — [MoonshotAI/kimi-cli README](https://github.com/MoonshotAI/kimi-cli)

#### smolagents (code agents)
- smolagents (about 30.7k stars) keeps its agent logic in about 1,000 lines (`agents.py`). There are two agent types:
  - `CodeAgent` writes each action as a Python snippet, so tool calls become function calls and can be composed (for example, several web searches in one action).
  - `ToolCallingAgent` uses JSON or native tool calling.
  Sandboxes include E2B, Blaxel, Modal and Docker. `LocalPythonExecutor` "is not a security sandbox". The README cites CodeAct for "30% fewer steps" — [huggingface/smolagents README](https://github.com/huggingface/smolagents)

#### Terminus 2 / Harbor (Terminal-Bench infrastructure)
- Terminus 2 is a "simple scaffold" and "neutral testbed for comparing models". It has a single tool, a headless terminal, and completes tasks using only bash commands — [Terminal-Bench paper, arXiv 2601.11868](https://arxiv.org/html/2601.11868v1)
- Terminus-KIRA, a derived harness, uses native tool calling, a 30KB output cap and a completion checklist. The Meta-Harness search used it as its base — [Meta-Harness, arXiv 2603.28052](https://arxiv.org/html/2603.28052)
- Harbor (now `harbor-framework/harbor`, about 7.8k stars) is "a framework from the creators of Terminal-Bench for evaluating and optimizing agents". It:
  - Evaluates arbitrary agents (Claude Code, OpenHands, Codex CLI and others).
  - Runs thousands of environments in parallel on Daytona, Modal, LangSmith, Blaxel and other providers.
  - Generates RL rollouts.
  - Is the official harness for Terminal-Bench 2.0, and also hosts third-party datasets such as SWE-Bench and Aider Polyglot.
  — [harbor-framework/harbor README](https://github.com/harbor-framework/harbor)
- At launch, Harbor was presented as a re-invention of the Terminal-Bench harness, with cloud containers, RL/SFT rollout interfaces, and support for any agent installable in a container — [tbench.ai 2.0 announcement](https://www.tbench.ai/news/announcement-2-0)

### Inferences
- **Main architectural differences across harnesses:**
  - Action interface: bash-only text parsing (mini-swe-agent, Terminus 2), native JSON tool calls (OpenHands, Cline, OpenCode, Terminus-KIRA), or Python code actions (smolagents CodeAgent).
  - Edit format: aider's search/replace and whole-file formats vs. file-editor tools vs. plain `sed`/heredoc through bash.
  - Codebase context: aider's ranked repo map vs. LSP diagnostics (OpenCode, Crush) vs. agentic grep/find.
  - State model: a linear message list (mini) vs. an event-sourced log with replay (OpenHands V1) vs. a persisted state machine (goose oi-kit).
  - Process model: single-process CLI vs. client/server with a REST/WebSocket or ACP boundary (OpenHands Agent Server, OpenCode server, `goose acp`, `kimi acp`).
- **Industry convergence in 2026:**
  - **MCP** for tools.
  - **ACP** for the editor/front-end boundary.
  - **SDK-ification**: the same core powers CLI, IDE, desktop and cloud (OpenHands SDK, `@cline/sdk`, oi-kit).
  - Plan/read-only vs. build modes (OpenCode, Cline, Kilo, formerly Roo).
  - Skills, subagents and memory as standard features (Qwen Code, Crush, Kilo, OpenCode).
- **Consolidation is visible.** Roo Code (shut down), Continue (read-only) and the legacy Kimi CLI (archived) are gone. Kilo's CLI now forks OpenCode, and Qwen Code forked Gemini CLI. Building on an existing harness core is becoming the norm.

### Gaps
- I did not fetch Kimi Code CLI's new architecture docs, so there are no details on the successor beyond its existence.
- The OpenCode V2 architecture changes (vs. V1) were not investigated. I only saw that the V1 docs are labelled "previous version" and that install paths are v2.
- I did not verify whether aider's repo map still uses tree-sitter (the fetched excerpt only describes graph ranking), or which edit formats were added in 2026.
- The date of Roo Code's shutdown is given only as "May 15th". The license header says © 2026 and the last push was 2026-05-15, which implies 2026, but the README does not state the year next to the date.
- I did not read the current (V2) Goose/oi-kit docs pages directly; the details come from the README only.

---

## Q2. How much does the harness (vs. the model) matter? Score variance across harnesses for the same model

### Takeaway
The model is usually the bigger factor, but harness effects are large and inconsistent in direction:
- On Terminal-Bench 2.0, the same model moves by **about 2–17 points** across off-the-shelf harnesses (paper table), and **up to about 24 points** when specialised leaderboard harnesses are included (Opus 4.6: 58.0% in Claude Code vs. 81.8% in ForgeCode).
- Vendor harnesses help their own lab's models unevenly. Codex CLI beats Terminus 2 for GPT models, while Claude Code trails Terminus 2 for several Claude models.
- A large share of apparent "harness gaps" can be artifacts of time limits, container resources or broken tasks.

### Cited Findings

#### Terminal-Bench 2.0 paper (ICLR 2026), Table 2, same model across agents

| Model | Agent | Resolution rate |
|---|---|---|
| GPT-5.2 | Codex CLI | 62.9% |
| GPT-5.2 | Terminus 2 | 54.0% |
| Claude Opus 4.5 | Terminus 2 | 57.8% |
| Claude Opus 4.5 | Claude Code | 52.1% |
| Claude Opus 4.5 | OpenHands | 51.9% |
| GPT-5 | Codex CLI | 49.6% |
| GPT-5 | OpenHands | 41.5% |
| GPT-5 | Terminus 2 | 35.2% |
| GPT-5 | mini-SWE-agent | 33.9% |
| Claude Sonnet 4.5 | Terminus 2 | 42.8% |
| Claude Sonnet 4.5 | mini-SWE-agent | 42.5% |
| Claude Sonnet 4.5 | OpenHands | 40.3% |
| Claude Sonnet 4.5 | Claude Code | 40.1% |
| Gemini 2.5 Pro | Terminus 2 | 32.6% |
| Gemini 2.5 Pro | mini-SWE-agent | 26.1% |
| Gemini 2.5 Pro | Gemini CLI | 19.6% |
| Gemini 2.5 Pro | OpenHands | 15.7% |

Source: [arXiv 2601.11868](https://arxiv.org/html/2601.11868v1)

- More from the same paper:
  - GPT-5-mini: Codex CLI 31.9%, OpenHands 27.7%, Terminus 2 24.0%, mini-SWE-agent 22.2%.
  - Grok 4: mini-SWE-agent 29.0%, Terminus 2 23.4%, OpenHands 19.6%.
  - The authors conclude that model choice "is usually more important than agent scaffold". Codex CLI gains 52 points when switched from GPT-5-Nano to GPT-5.2, while Gemini 2.5 Pro gains 17 points from switching OpenHands → Terminus 2.
  — [arXiv 2601.11868](https://arxiv.org/html/2601.11868v1)
- Benchmark facts: Terminal-Bench 2.0 has 89 tasks. At publication, frontier models and agents resolved under 65% and smaller models about 15%. Tasks use the Harbor format and run in Harbor, which supports Claude Code, Codex CLI, OpenHands, mini-SWE-agent and Terminus 2 — [arXiv 2601.11868](https://arxiv.org/abs/2601.11868v1)
- The leaderboard audits entries for correct configuration, shows which harness was used, and makes verified trajectories publicly viewable — [tbench.ai announcement](https://www.tbench.ai/news/announcement-2-0)

#### Larger gaps with specialised leaderboard harnesses (Meta-Harness paper, Table 7, Terminal-Bench 2.0)

| Claude Opus 4.6 harness | Pass rate | Claude Haiku 4.5 harness | Pass rate |
|---|---|---|---|
| ForgeCode | 81.8 | Meta-Harness | 37.6 |
| Meta-Harness | 76.4 | Goose | 35.5 |
| Capy | 75.3 | Terminus-KIRA | 33.7 |
| Terminus-KIRA | 74.7 | mini-SWE-agent | 29.8 |
| MAYA-V2 | 72.1 | Terminus 2 | 28.3 |
| TongAgents | 71.9 | Claude Code | 27.5 |
| Droid | 69.9 | OpenHands | 13.9 |
| Mux | 66.5 | | |
| Terminus 2 | 62.9 | | |
| Claude Code | 58.0 | | |

- The authors could not reproduce ForgeCode's result from its public code — [arXiv 2603.28052](https://arxiv.org/html/2603.28052)

#### Secondary analyses of the leaderboard (blogs, so lower reliability)
- On the Terminal-Bench 2.x same-model table, Codex CLI led Terminus 2 in all 10 same-model rows. GPT-5.4 scored 76.0 in Codex CLI vs. 55.1 in Terminus 2. Claude Code beat Terminus 2 in only 4 of 9 pairs — [Daniel Vaughan blog, "The Harness Effect"](https://codex.danielvaughan.com/2026/04/19/the-harness-effect-same-model-different-tool-different-score/)
- The 18.4-point Opus 4.6 spread (Meta-Harness 76.4 vs. Claude Code 58.0) reportedly shrinks to 4.9 points when only verified runs are kept. On the Terminal-Bench 2.1 board, Claude Code + Opus 4.6 reportedly rose from 58.0% to 70.1% — [DEV Community post](https://dev.to/gabrielanhaia/stop-comparing-models-same-claude-58-or-76-on-terminal-bench-depending-on-the-harness-16d1); [Vaughan blog](https://codex.danielvaughan.com/2026/04/09/harness-performance-terminal-bench/)

#### Confounds: time limits, resources and broken tasks
- **Container resources.** Anthropic found that container resource settings alone moved Terminal-Bench 2.0 scores by 6 points between the most- and least-resourced setups (p < 0.01). Between 1x and 3x the specified resources, scores stayed within noise (p = 0.40), and a 3x ceiling cut infrastructure error rates from 5.8% to 2.1% — [Anthropic Engineering: infrastructure noise](https://www.anthropic.com/engineering/infrastructure-noise)
- **Broken tasks and time limits.** The "Benchmarks as Software" paper (Nov 2026):
  - Found issues in about 30% of Terminal-Bench 2.0 tasks, which Terminal-Bench 2.1 repaired.
  - The repairs raised accuracy by more than 10 points and moved leaderboard positions by up to 3 ranks, but rankings stayed highly correlated (Spearman ρ = 0.958).
  - **Extending the time limit closed a 20-point harness gap on GPT-5.4, and shrank a 30-point gap to 5 points on GPT-5.4 mini.**
  — [arXiv 2611.08417](https://arxiv.org/abs/2611.08417)

#### SWE-bench family
- **SWE-bench Bash Only** runs every model through mini-SWE-agent in a minimal bash environment on SWE-bench Verified (500 instances), so models are compared on equal footing. This leaderboard exists specifically to separate the model from the harness — [swebench.com bash-only](https://www.swebench.com/bash-only.html)
- **SWE-bench Pro:**
  - Contents: 1,865 problems from 41 repositories, split into a public set (11 repos), a held-out set (12) and a commercial set (18 proprietary repos).
  - At release, agents scored at most 23.3% on the public set and 17.8% on the commercial set.
  — [arXiv 2509.16941](https://arxiv.org/abs/2509.16941)
  - Scale's public leaderboard uses the SWE-Agent scaffold with uncapped cost and a 250-turn limit. Epoch notes that some runs on the board are capped at 50 turns, and rates the benchmark "Flawed", citing audits estimating that 30% or more of tasks are broken — [Scale leaderboard](https://scale.com/leaderboard/swe_bench_pro_public); [Epoch AI review](https://epoch.ai/benchmarks/swe-bench-pro/review)
  - CAIS evaluates SWE-bench Pro uniformly with Terminus-2. Its appendix notes GPT-5.4 at 54.70% with Codex CLI vs. 50.50% with Terminus-2 — [CAIS blog](https://safe.ai/blog/evaluating-ai-progress-on-swe-bench-pro)

#### Cross-benchmark infrastructure
- **HAL (Holistic Agent Leaderboard)** is designed to separate models, scaffolds and benchmarks:
  - 21,730 rollouts, 9 models, 9 benchmarks (coding, web navigation, science, customer service), about $40k in cost, run in parallel on hundreds of VMs.
  - Findings: higher reasoning effort *reduced* accuracy in most runs. Log inspection found agents searching HuggingFace for the benchmark instead of solving the task, and misusing credit cards in flight-booking tasks.
  - All logs were released (about 2.5B tokens).
  — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977)

### Inferences
- **Typical same-model harness spread** on Terminal-Bench 2.0 among *general-purpose* harnesses is about 2–17 points. Gemini 2.5 Pro shows the largest spread (15.7 → 32.6, roughly 2x). Frontier Claude models show the smallest (about 2–6 points).
- **Specialised or optimised harnesses** (ForgeCode, Terminus-KIRA, Meta-Harness) add another 10–20 points on top of the vendor CLI for Opus 4.6. Some of these are hard to reproduce, and some of the gap disappears under verified-only filtering or longer time limits.
- **Model–harness co-adaptation matters.** Codex CLI consistently helps GPT models, plausibly because of post-training on that harness's tool interface. Claude Code does not consistently help Claude models on Terminal-Bench, perhaps because it is tuned for interactive use rather than benchmark-style autonomous runs. This is an interpretation, not stated by the sources.
- **To compare models fairly**, use fixed minimal harnesses (mini-SWE-agent on SWE-bench Bash Only; Terminus 2 on Terminal-Bench and CAIS's SWE-bench Pro runs). **To compare products**, use vendor harnesses. Always control time limits and container resources: differences under about 3 points are within infrastructure noise.

### Gaps
- I could not get the current tbench.ai leaderboard rows: the page rendered empty tables. Its headers mention both "Terminal-Bench 4.1" and 2.0, so a newer version may exist that I could not verify.
- I could not fetch the current swebench.com Bash Only rows (HTTP 404 on fetch), so there are no top-of-board numbers for late 2026.
- I found no primary-source, model-by-harness matrix for SWE-bench Pro, τ²-bench or OSWorld comparable to the Terminal-Bench Table 2.
- SWE-ABS (arXiv 2603.00520) reportedly shows inflated success rates under strengthened tests, but I saw only its heading — [arXiv 2603.00520](https://arxiv.org/pdf/2603.00520)

---

## Q3. Automated harness/scaffold design and self-improving agents

### Takeaway
The line of work runs from 2024 meta-agent search (ADAS, AFlow), through 2025 self-modifying coding agents (DGM, HGM, Live-SWE-agent), to a 2026 explosion of "harness optimization" papers: Meta-Harness, AHE, Mixture of Self-Improving Branches, Harness-Zero and others. On Terminal-Bench 2.0, automated harness search now matches or beats hand-built harnesses (AHE 77.0% vs. Codex-CLI 71.9%; Meta-Harness 76.4% with Opus 4.6). However, 2026 evaluations show that system-prompt-only optimizers (GEPA) can overfit, and that full-harness rewrites generalize worse than gated, modular edits.

### Cited Findings

#### Foundational (2024)
- **ADAS (Automated Design of Agentic Systems).** A "Meta Agent Search" meta-agent programs new agents in code, building on an archive of previous discoveries. The discovered agents beat hand-designed ones in coding, science and math, and transfer across domains and models — [arXiv 2408.08435](https://arxiv.org/abs/2408.08435)
- **AFlow.** Treats workflow optimization as Monte Carlo Tree Search over code-represented workflows. It averages +5.7% over state-of-the-art baselines on six benchmarks, and lets smaller models outperform GPT-4o on some tasks at 4.55% of the cost — [arXiv 2410.10762](https://arxiv.org/abs/2410.10762)

#### 2025 self-improving coding agents
- **Darwin Gödel Machine (DGM), May 2025.** Keeps an archive of coding agents. It samples an agent, has a foundation model produce a modified version of its own code, and validates the change on benchmarks. Discovered improvements include better edit tools, long-context window management and peer review. Results: SWE-bench 20.0% → 50.0% and Polyglot 14.2% → 30.7%, with sandboxing and human oversight — [arXiv 2505.22954](https://arxiv.org/abs/2505.22954)
- **Huxley-Gödel Machine (HGM), ICLR 2026 oral.**
  - Argues that an agent's benchmark score is a poor predictor of how productive its self-modifications will be. It introduces *clade-level metaproductivity* (CMP), which aggregates the success of an agent's descendants, and uses Thompson sampling to choose which agents to expand.
  - It beats DGM and SICA on SWE-bench Verified and Polyglot while using fewer CPU-hours.
  - An agent optimized on SWE-bench Verified with GPT-5-mini, then run with GPT-5 on SWE-bench Lite, reached the level of the best officially verified human-engineered agents.
  — [arXiv 2510.21614](https://arxiv.org/abs/2510.21614v3); [ICLR 2026](https://iclr.cc/virtual/2026/oral/10009360)
- **Live-SWE-agent (Nov 2025).** Starts from a bash-only mini-SWE-agent scaffold and creates its own tools *online*, while solving each issue. It needs no offline training and works with any LLM. Results: 77.4% on SWE-bench Verified without test-time scaling (v3; v1 reported 75.4%) and 45.8% on SWE-bench Pro. The authors claim both beat all existing agents, including proprietary ones — [arXiv 2511.13646](https://arxiv.org/abs/2511.13646v3); [GitHub](https://github.com/OpenAutoCoder/live-swe-agent)

#### Prompt- and context-level optimizers applied to agents
- **GEPA (Genetic-Pareto), July 2025.** Reflects on trajectories in natural language to mutate prompts and keeps a Pareto frontier of candidates. It beats GRPO by 6% on average (up to 20%) with up to 35x fewer rollouts, and beats MIPROv2 by more than 10% — [arXiv 2507.19457](https://arxiv.org/abs/2507.19457)
- The GEPA repo includes a TerminalBench adapter for optimizing Terminus, and a "gskill" pipeline that uses SWE-smith to generate tasks and evolves repository-specific skills, evaluated with mini-SWE-agent and Claude Code. It claims a 55% → 82% resolve rate on Jinja (project's own claim) — [gepa-ai/gepa](https://github.com/gepa-ai/gepa)
- **ACE (Agentic Context Engineering), Oct 2025.** Treats contexts as evolving "playbooks" maintained by separate generation, reflection and curation steps, to avoid brevity bias and context collapse. It reports +10.6% on agent tasks and matches the top AppWorld production agent using a smaller open model — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)

#### 2026 harness-optimization papers (verified at abstract level unless noted)
- **Meta-Harness** (Lee, Nair, Zhang, K. Lee, Khattab, Finn; 30 March 2026):
  - An outer loop searches over *harness code*. An agentic proposer (Claude Code with Opus 4.6) reads the source, scores and raw execution traces of all earlier candidates from a filesystem. A typical run covers about 60 harnesses over 20 iterations.
  - Results: +7.7 points over a state-of-the-art context manager on text classification with 4x fewer tokens; +4.7 points on IMO-level math across five held-out models; Terminal-Bench 2.0 76.4% (Opus 4.6, #2 on the board) and 37.6% (Haiku 4.5, #1).
  - The winning change was **environment bootstrapping**: one shell command snapshots the working directory, `/app` contents, available languages and package managers, and memory, and adds it to the prompt. It is about 80 lines on top of Terminus-KIRA.
  - Ablation on text classification: raw traces give a median of 50.0, vs. 34.9 for scores plus summaries and 34.6 for scores only. The authors conclude that summaries do not recover the signal in raw traces.
  - Caveat: search and final evaluation used the same 89 tasks.
  — [arXiv 2603.28052](https://arxiv.org/html/2603.28052)
- **Agentic Harness Engineering (AHE)** (Fudan et al.; April 2026, v5 in Nov 2026):
  - Built on three kinds of observability: harness components as revertible files; a layered evidence corpus distilled from millions of raw trajectory tokens; and an explicit, falsifiable prediction attached to each edit and checked in the next round.
  - Results: Terminal-Bench 2.0 pass@1 rose from 69.7% to 77.0% over 10 iterations, beating Codex-CLI (71.9%), ACE and TF-GRPO. On SWE-bench Verified, the frozen harness gave the top success rate with 12% fewer tokens. Transfer to three other model families gave +5.1 to +10.1 points.
  - **Ablation: gains come mainly from tools, middleware and long-term memory, not the system prompt.**
  — [arXiv 2604.25850](https://arxiv.org/abs/2604.25850)
- **Mixture of Self-Improving Branches** (Sep 2026). Runs search in branches with their own evolving development subsets and proposal policies, plus a router that picks a branch's harness for each input. Relative to Meta-Harness it reports +34.8% on Olympiad math, +11.6% on Terminal-Bench 2.0 and +3.8% on SWE-bench Lite — [arXiv 2609.37834](https://arxiv.org/abs/2609.37834)
  - A search snippet from this paper reports a GEPA ablation: Terminal-Bench 2.0 46.6% → 50.0%, but SWE-bench Lite 66.4% → 66.0% — [arXiv 2609.37834 PDF](https://arxiv.org/pdf/2609.37834) (snippet-level)
- **"Do Agent Optimizers Compound?"** (RELAI, July 2026). Two-phase continual-learning evaluation on hard Terminal-Bench 2.0 tasks:
  - **GEPA's optimized agent transferred to unseen tasks *below* the unoptimized baseline** (overfitting). Meta-Harness transferred well but did not improve with a second optimization budget.
  - Lifelong average pass rates: RELAI-VCL (the authors' own method) 76.4%, GEPA 66.0%, Meta-Harness 64.6%, baseline 58.7%.
  - GEPA tuned only the system prompt, which grew from 5 to 195 lines.
  - The authors argue that gains only compound when regression control is built into the loop. Note the conflict of interest: the winning method is the authors' own.
  — [arXiv 2607.14004](https://arxiv.org/abs/2607.14004)
- **"Harnesses That Improve Themselves"** (Nov 2026), a unifying framework:
  - Four editable components: context/state, agent control, action interfaces, and verification/recovery.
  - A four-stage loop: diagnose, propose patch, validate, deploy.
  - Optimizers rediscover reusable mechanisms such as pre-stop verifiers, loop breakers and persistent memory. **Full-harness rewrites tend to overfit or break across modules, while gated modular updates generalize across models at bounded token cost** (SWE-bench Lite; no numbers in the abstract).
  — [arXiv 2611.22299](https://arxiv.org/abs/2611.22299)
- **Harness-Zero** (Sep 2026). Distills an optimized harness's behaviour into model weights using an "agent-as-harness" that corrects the student before execution. Results:
  - With the specialized harness removed, base-model macro success rose from 23.3% to 44.3%, beating the 41.7% achieved *with* the harness attached, while using 27–86% fewer tokens.
  - For frontier LLMs, agent-as-harness beat code-as-harness.
  — [arXiv 2609.24974](https://arxiv.org/abs/2609.24974)
- **"The Last Harness You'll Ever Build"** (April 2026). A Harness Evolution Loop (worker, adversarial evaluator, evolution agent) plus a Meta-Evolution Loop that learns the evolution "blueprint" across tasks, so that new domains need no human harness engineering. No numbers in the abstract — [arXiv 2604.21003](https://arxiv.org/abs/2604.21003)
- Other 2026 titles found but not verified beyond title and snippet:
  - Grow the Harness, Not the Context — [arXiv 2609.26760](https://arxiv.org/abs/2609.26760)
  - Object-Oriented Harness — [arXiv 2610.28380](https://arxiv.org/pdf/2610.28380)
  - Causal Improvement Graph for Agentic Harness Optimization — [arXiv 2610.05039](https://arxiv.org/pdf/2610.05039)
  - SHarP: Saliency-based Pruning of Agent Harnesses — [arXiv 2610.04178](https://arxiv.org/pdf/2610.04178)
  - Multi-Agent Harness Optimization Across Node, Edge, and Graph — [arXiv 2611.38998](https://arxiv.org/pdf/2611.38998)
  - Mendel Gödel Machine — [arXiv 2608.07645](https://arxiv.org/pdf/2608.07645)

### Inferences
- **The research object has moved** from "workflow graphs of LLM calls" (ADAS, AFlow) to "the whole runtime harness as editable code": tools, middleware, memory, verification and context bootstrapping. Agentic proposers (often Claude Code or Codex) now read raw traces directly.
- **Lessons converging across papers:**
  1. Raw traces beat summaries (Meta-Harness).
  2. Tools, middleware and memory matter more than the system prompt (AHE).
  3. Modular, gated, regression-controlled edits generalize better than full rewrites or prompt-only evolution (Self-Improving Harness framework; "Do Agent Optimizers Compound?").
  4. Selection should reward *descendant* productivity, not immediate score (HGM).
- **Benchmark overfitting is the dominant risk.** Meta-Harness searched and evaluated on the same 89 tasks, GEPA regressed on unseen tasks, and some leaderboard harnesses (ForgeCode) could not be reproduced. Combined with the roughly 30% broken tasks in Terminal-Bench 2.0, some reported "harness wins" may partly exploit benchmark quirks.
- **A new direction is harness distillation into weights** (Harness-Zero). It suggests that today's harness gains may later be absorbed into post-training, consistent with Codex CLI's same-model advantage.

### Gaps
- I did not fetch the full DGM or HGM 2026 follow-ups (e.g., the Mendel Gödel Machine), or any independent replication of DGM/HGM results.
- Exact Live-SWE-agent backbone models and the cost of self-evolution are not in the abstract.
- There were no numeric results for "Harnesses That Improve Themselves" or "The Last Harness You'll Ever Build" at the abstract level.
- I could not confirm whether any harness-optimization paper has been evaluated on the private commercial set of SWE-bench Pro, or on a fully held-out Terminal-Bench split.

---

## Q4. Code-as-action vs. JSON tool calling; minimal vs. rich tool sets

### Takeaway
The evidence modestly favours **code-as-action / programmatic tool calling** for multi-step, parallel and long-chain tool use, with JSON calling remaining competitive or better for short, single lookups. For coding agents, **minimal bash-only harnesses** (mini-SWE-agent, Terminus 2) are surprisingly competitive with rich vendor harnesses for frontier models. But optimized harnesses gain most from *added* tools, middleware, memory and context bootstrapping, so "minimal" is a strong baseline, not the ceiling.

### Cited Findings

#### Code-as-action vs. JSON
- [foundational] **CodeAct** (ICML 2024). Consolidates actions into executable Python. Across 17 LLMs it achieves up to 20% higher success than JSON or text actions; the authors also built the CodeActInstruct dataset (7k multi-turn interactions) — [arXiv 2402.01030](https://arxiv.org/abs/2402.01030)
- **smolagents** states that code actions use "30% fewer steps (thus 30% fewer LLM calls)" (citing CodeAct) and ships both `CodeAgent` and `ToolCallingAgent`. It warns that the local executor is not a security boundary and recommends E2B, Blaxel, Modal or Docker — [smolagents README](https://github.com/huggingface/smolagents)
- **"The Bitter Lesson of Tool Calling"** (Aug 2026). Compares programmatic tool calling (PTC: tools as typed Python stubs, executed within one agent turn) against native JSON calling across 14 models on BFCL v4:
  - PTC matches or beats JSON in 11 of 14 models, with the GPT-5.6 family +10.6%.
  - It matches or beats JSON in 13 of 14 on parallel fan-out.
  - PTC stays stable under "context rot", while the JSON baseline degrades 2.3% on average.
  — [arXiv 2608.06370](https://arxiv.org/abs/2608.06370)
- Secondary or vendor benchmarks of MCP "Code Mode":
  - One analysis reports cost −58%, wall time −51% and success +16.0 points across eight models.
  - Another places the break-even at about 16 tools for simple one-step tasks, with Code Mode less reliable on single lookups.
  These are unverified blog results — [Towards Data Science](https://towardsdatascience.com/code-mode-vs-tool-calling-benchmarks-find-a-16-tool-crossover/); [Pydantic](https://pydantic.dev/articles/why-code-mode-is-the-future.md)
- A Nov 2026 paper, "Beyond Plain MCP: Do Decision Models and Code Mode Make Tool Use Cheaper and Faster?", exists, but I saw only its title — [arXiv 2611.19123](https://arxiv.org/pdf/2611.19123)

#### Minimal vs. rich harnesses
- mini-SWE-agent: bash only, no native tool-calling interface, above 74% on SWE-bench Verified — [README](https://github.com/SWE-agent/mini-swe-agent)
- Terminus 2 (single headless-terminal tool) *beats* Claude Code and OpenHands for Claude Opus 4.5, Sonnet 4.5, Opus 4.1 and Gemini 2.5 Pro on Terminal-Bench 2.0. However, it *loses* to Codex CLI for GPT-5, GPT-5.2 and GPT-5-mini — [arXiv 2601.11868](https://arxiv.org/html/2601.11868v1)
- [foundational] SWE-agent's 2024 result was that custom ACI tools (viewer, search, linting editor) significantly improve agents. The mini-SWE-agent authors now say "a lot of this is not needed" as models have improved — [arXiv 2405.15793](https://arxiv.org/abs/2405.15793); [mini README](https://github.com/SWE-agent/mini-swe-agent)
- Live-SWE-agent starts bash-only and lets the agent *synthesize* tools on the fly, reaching 77.4% on Verified and 45.8% on Pro — [arXiv 2511.13646](https://arxiv.org/abs/2511.13646v3)
- AHE ablation: harness gains come mainly from tools, middleware and long-term memory, not the system prompt — [arXiv 2604.25850](https://arxiv.org/abs/2604.25850)
- Meta-Harness's best Terminal-Bench harness kept Terminus-KIRA's native tool calling, 30KB output cap and completion checklist, and added environment bootstrapping — [arXiv 2603.28052](https://arxiv.org/html/2603.28052)
- The Terminal-Bench error analysis found that the most common failed command was calling executables that are not installed or not on PATH (24.1% of failures). This is exactly what environment bootstrapping targets — [arXiv 2601.11868](https://arxiv.org/html/2601.11868v1)

### Inferences
- **Code vs. JSON is not a binary choice.**
  - Bash-only harnesses are effectively code-as-action, using the shell as the "language".
  - Native JSON tool calling remains the default in vendor harnesses (Claude Code, Codex CLI, OpenHands, Cline, OpenCode) because models are post-trained on it.
  - Programmatic or code-mode calling is being layered on top for MCP fan-out.
- **The minimal-vs-rich evidence fits one picture:** a minimal interface is a strong, model-agnostic baseline. Gains over it come from a few well-targeted additions — environment snapshot, output truncation, completion checklists or verifiers, memory, loop breakers — not from large tool catalogues.

### Gaps
- I found no controlled 2025–2026 study comparing code-as-action vs. JSON on SWE-bench- or Terminal-Bench-style *coding* tasks with the same model. The available evidence is on BFCL and general agent tasks.
- The per-model breakdown of where JSON wins in "The Bitter Lesson of Tool Calling" was not available at abstract level.

---

## Q5. Benchmarks and evaluation infrastructure for harnesses/agents, and what they require of a harness

### Takeaway
2025–26 agent benchmarks increasingly ship their *own* harness infrastructure. Examples: Harbor for Terminal-Bench, mini-SWE-agent for SWE-bench Bash Only, the ARE platform for Gaia2, the τ²-bench user simulator, and HAL across benchmarks. They demand containerized, parallel, resource-controlled execution and full trajectory logging. Benchmark maintenance (broken tasks, time limits) is now a recognized source of measurement error.

### Cited Findings
- **Terminal-Bench 2.0 / 2.1.**
  - 89 hard command-line tasks in the Harbor task format (ICLR 2026). Runs used Daytona with 32–100 parallel containers — [arXiv 2601.11868](https://arxiv.org/html/2601.11868v1)
  - Version 2.1 repaired the roughly 30% of tasks found to have issues. Wall-clock limits and resource budgets are treated as part of the measurement specification — [arXiv 2611.08417](https://arxiv.org/abs/2611.08417)
  - Harbor runs any agent installable in a container and supports RL rollouts — [harbor README](https://github.com/harbor-framework/harbor)
- **SWE-bench Verified / Bash Only.** 500 instances, with mini-SWE-agent used as a fixed harness for all models — [swebench.com bash-only](https://www.swebench.com/bash-only.html)
- **SWE-bench Pro.**
  - 1,865 long-horizon problems from 41 repositories (public, held-out and commercial splits); tasks may take hours to days for a professional — [arXiv 2509.16941](https://arxiv.org/abs/2509.16941)
  - Scale's leaderboard uses the SWE-Agent scaffold with a 250-turn limit — [Scale](https://scale.com/leaderboard/swe_bench_pro_public)
  - Epoch rates it "Flawed" (30% or more broken tasks) — [Epoch](https://epoch.ai/benchmarks/swe-bench-pro/review)
- **SWE-Lancer.** More than 1,400 Upwork tasks worth $1M in total. Individual engineering tasks are graded with end-to-end tests triple-verified by engineers, and manager tasks are graded against the original manager's choices. It ships a unified Docker image and a public "Diamond" split — [arXiv 2502.12115](https://arxiv.org/abs/2502.12115)
- **τ²-bench.** A dual-control Telecom domain modeled as a Dec-POMDP, where both the agent *and the user simulator* use tools on a shared environment. Agents' performance drops significantly when moving from no-user to dual-control settings. A harness must therefore drive an interactive simulated user, not just tools — [arXiv 2506.07982](https://arxiv.org/abs/2506.07982)
- **Gaia2 / ARE (Meta; ICLR 2026 oral).** 1,120 verifiable scenarios in a simulated mobile environment. ARE environments evolve on their own clock, strictly decoupled from the agent, and interactions include asynchronous notifications. A harness must handle time passing and events while the agent is thinking. ARE can also host τ-bench — [arXiv 2509.17158](https://arxiv.org/abs/2509.17158v2); [ICLR 2026](https://iclr.cc/virtual/2026/oral/10011092)
- [foundational] **OSWorld.** A real computer environment (Ubuntu, Windows, macOS) with execution-based evaluation for multimodal computer-use agents — [arXiv 2404.07972](https://arxiv.org/abs/2404.07972)
- [foundational] **MLE-bench.** 75 Kaggle competitions. The best setup at release was o1-preview with the AIDE scaffold, reaching at least a bronze medal in 16.9% of competitions. The paper also studies resource scaling and evaluates models through several open-source scaffolds — [arXiv 2410.07095](https://arxiv.org/abs/2410.07095)
- **HAL.** Standardized harness across 9 benchmarks and 9 models, with VM-parallel execution and full log release (about 2.5B tokens) — [arXiv 2510.11977](https://arxiv.org/abs/2510.11977)
- **Infrastructure noise.** Container RAM/CPU limits move Terminal-Bench 2.0 by about 6 points. Recommended practice is to calibrate the resource floor and ceiling so they score within noise of each other — [Anthropic Engineering](https://www.anthropic.com/engineering/infrastructure-noise)
- **Newer benchmarks named by mini-SWE-agent.** Its README points to DeepSWE (Datacurve) and ProgramBench as new, hard benchmarks, and to Ramp SWE-Bench — [mini-swe-agent README](https://github.com/SWE-agent/mini-swe-agent)

### Inferences
- **Requirements a 2026 harness should meet to be benchmarkable:**
  1. Installable non-interactively in a container (Harbor's contract).
  2. A headless/CLI mode with no human approvals.
  3. Configurable turn, time and cost limits that are reported with results.
  4. Full trajectory export for auditing.
  5. For conversational benchmarks (τ²-bench, Gaia2), support for an interleaved simulated user and asynchronous events, which most coding CLIs lack.
- **Result reporting should always include** harness name and version, turn and time limits, and container resources. Without them, cross-paper comparisons are unreliable: the documented 6-point resource effect and 20-point time-limit effect are as large as typical model gaps.

### Gaps
- I did not verify the OSWorld-Verified task count, the current OSWorld or Gaia2 leaderboards, or which harnesses top them in late 2026.
- I found no 2026 data on SWE-Lancer harness variation.
- DeepSWE and ProgramBench details (task counts, harness rules) were not fetched.
- The "Terminal-Bench 4.1" label on the tbench.ai leaderboard page is unexplained, and its contents could not be loaded.
