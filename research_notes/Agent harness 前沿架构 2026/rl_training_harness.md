# RL Training Harness and Environment Infrastructure for Agentic RL (state as of Dec 2026)

Scope: how labs and open-source projects build the "agent harness + environment" side of agentic RL training loops. This covers rollout/training decoupling, async RL, multi-turn tool-use rollouts in sandboxes, environment interfaces and hubs, reward/verifier infra, and training-inference mismatch. Research date: 2026-12-08. Items from before 2025 are marked as background. Many sources are vendor/lab self-reports (blogs, arXiv preprints) and are flagged where it matters.

---

## Q1. Open-source agentic RL frameworks: architectures and shared design patterns

### Takeaway
By late 2026 almost every serious agentic RL stack has converged on the same shape. Rollout runs on an SGLang or vLLM HTTP server behind a router. An agent/environment layer sits in front of it and talks to the model through a token-faithful gateway. A data buffer holds trajectories. Training runs on Megatron or FSDP2 and pushes weights back. The real design split is between **disaggregated, fully async** systems with bounded staleness (slime/GLM-5, prime-rl, AReaL, ROLL Flash/RollArt, Composer 2) and **colocated systems with partial rollout** (Kimi K2, MiniMax Forge V2), which add a small async slice to drain long-tail trajectories. The newest frameworks (Agent Lightning v1.0, Polar/ProRL Agent, MiniMax AFlow, verl AgentLoop) move the agent loop entirely out of the trainer, either as "rollout-as-a-service" or as a black-box harness behind an LLM proxy.

### Cited Findings

**slime (THUDM/Zhipu; GLM-4.5 → GLM-5.2)**
- slime connects Megatron (training) with SGLang plus a router (rollout). Rollout writes generated data, including reward and verifier outputs, into a Data Buffer. Training reads from the buffer and syncs parameters back to rollout after each step. The official README says it is the RL framework behind GLM-5.2, GLM-5.1, GLM-5, GLM-4.7, GLM-4.6 and GLM-4.5 — [THUDM/slime](https://github.com/THUDM/slime)
- Agentic workflows plug in as custom data-generation or reward workflows and do not fork the training kernel. A fully async rollout example handles long-tail agentic generation, and the router supports session affinity for multi-turn agents. Release v0.3.0 added a black-box coding-agent RL example and reusable agent components — [THUDM/slime](https://github.com/THUDM/slime); [slime releases](https://github.com/THUDM/slime/releases)
- Projects built on slime include Miles (RadixArk), vime (a vLLM-based port maintained by the vLLM project), Relax, and Dressage (Alibaba Accio) — [THUDM/slime](https://github.com/THUDM/slime)
- GLM-5 setup on slime: agentic RL is fully asynchronous and decoupled, with training and inference on separate GPUs. The inference engine keeps generating, and a batch goes to training once it reaches a threshold. Weights are pushed to inference every K gradient updates, and **the optimizer is reset after each inference weight update** — [GLM-5 tech report](https://arxiv.org/html/2602.15763v2)
- GLM-5 adds a "Multi-Task Rollout Orchestrator". Each task's rollout and reward logic runs as an independent microservice registered with the orchestrator, which controls per-task rollout ratios and "supports over 1k concurrent rollouts". Trajectories are normalized into a unified message-list format. Rollout servers and the router expose standard HTTP APIs, so external agent frameworks can call them directly — [GLM-5](https://arxiv.org/html/2602.15763v2)

**AReaL (Ant Group / Tsinghua) — background, May 2025, still a reference design**
- Generation is fully decoupled from training. Rollout workers never pause, and trainers update whenever a batch is ready, so a batch can mix samples from several policy versions. A modified ("decoupled") PPO objective plus staleness-aware data filtering lets it use samples from much older policy versions without a performance drop — [AReaL paper](https://arxiv.org/html/2505.24298v4)
- "Interruptible rollout": generation is interrupted on weight updates rather than run against a fixed length budget, and buffering keeps training batch sizes constant. The paper compares this to partial rollout in synchronous systems — [AReaL](https://arxiv.org/html/2505.24298v4)
- Agent Lightning v1.0 lists "AReaL 2.0" among the frameworks that adopted its disaggregated agent/trainer design. This is that paper's claim; I did not verify AReaL 2.0 docs directly — [Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)

**verl (ByteDance Seed / community) — AgentLoop**
- `AgentLoopBase` is the abstraction, and users implement only `run()`. That method can call the LLM, call tools, or interact with an environment, and its output is scored and becomes the RL trajectory — [verl Agent Loop docs](https://verl.readthedocs.io/en/latest/advance/agent_loop.html)
- It uses a server-based async architecture: AgentLoop (client) → LLMServerClient (gateway) → AsyncServer (engine). The gateway sends the first turn to the instance with the fewest requests, then keeps later turns of that trajectory on the same instance for prefix-cache affinity — [verl Agent Loop](https://verl.readthedocs.io/en/latest/advance/agent_loop.html)
- verl deliberately uses a token-level `generate` API rather than OpenAI chat completions between client and server, "because the conversion between tokens and text can be irreversible". It is enabled with `data.return_raw_chat=True` and `actor_rollout_ref.rollout.mode=async` — [verl Agent Loop](https://verl.readthedocs.io/en/latest/advance/agent_loop.html); [verl Agentic RL](https://verl.readthedocs.io/en/latest/start/agentic_rl.html)

**SkyRL (NovaSky / Berkeley Sky lab): SkyRL-train, SkyRL-Gym, SkyRL-Agent**
- SkyRL-Agent (arXiv 2511.16108, Nov 2025) has three parts: a tool-centric task interface/agent loop, a fine-grained async dispatcher, and a backend bridge to SkyRL-train, verl and Tinker. Each trajectory is split into stage jobs (runtime init → agent run → reward) that are scheduled independently — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1)
- It offers three dispatchers: Async Batch, Async Batch (Bounded), and Async Pipeline, which overlaps CPU-bound stages with GPU inference through bounded queues. On SWE training, Async Pipeline gave about 1.55× speedup over bounded batch with GPU utilization near 90% — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1)
- SA-SWE-32B (from Qwen3-32B, trained on R2E-Gym) reached 24.4% and later 39.4% Pass@1 on SWE-bench Verified. The paper is labeled work-in-progress — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1)
- SkyRL-Gym is a set of tool-use tasks (math, code, search, SQL) on the Gymnasium API. SkyRL-train supports sync RL, one-off async pipelining, and fully async RL with in-flight weight updates — [SkyRL docs](https://docsearch.algolia.com/mcp/docs/repo/novasky-ai/skyrl)

**ROLL / ROLL Flash / RollArt (Alibaba)**
- ROLL Flash (Oct 2025) uses fine-grained parallelism and rollout-train decoupling with LLMProxy, EnvManager, SampleBuffer and AsyncController. An "asynchronous ratio" bounds the policy-version gap. "Environment-level asynchronous rollout" splits trajectories into interaction units so decoding overlaps with thousands of concurrently running environments — [ROLL Flash](https://arxiv.org/html/2510.11345v1)
- Reported speedups at equal GPU budget: up to 2.24× on RLVR and 2.72× on agentic tasks (ALFWorld), and 1.81× on SWE — [ROLL Flash](https://arxiv.org/abs/2510.11345v1); repo: [alibaba/ROLL](https://github.com/alibaba/ROLL)
- RollArt (Dec 2025, about 60k LOC) targets disaggregated, heterogeneous infra for multi-task agentic RL. Training and prefill-heavy generation go to H800s, decode-heavy generation to H20s, environments to CPU clusters, and reward scoring to serverless endpoints, all declared through Python decorators. It uses trajectory-level async rollout, stateless reward offloading, and bounded-staleness async training (α=1 by default) — [RollArt](https://arxiv.org/html/2512.22560)

**prime-rl + verifiers (Prime Intellect; INTELLECT-3, Dec 2025)**
- prime-rl has three components: a lightweight CPU **orchestrator**, an **FSDP2 trainer**, and **vLLM OpenAI-compatible inference servers** on disjoint GPU sets (disaggregated) — [INTELLECT-3 report](https://arxiv.org/html/2512.16144v1)
- Async off-policy: rollouts produced by policies more than `max_off_policy_steps` behind are discarded, and this was set to **8** for INTELLECT-3. Continuous batching refills finished rollout slots immediately. **In-flight weight updates** briefly pause generation to load new weights, so a single trajectory can span several policies. Without in-flight updates, step time rose by more than 2× — [INTELLECT-3](https://arxiv.org/html/2512.16144v1)
- The multi-client orchestrator runs one client per inference node with round-robin group distribution, and the report claims linear throughput scaling with node count — [INTELLECT-3](https://arxiv.org/html/2512.16144v1)

**NeMo RL + NeMo Gym + ProRL Agent → Polar (NVIDIA)**
- NeMo RL does the training and NeMo Gym provides the environments. Nemotron 3 was trained on all RL environments at once (math, code, SWE, search, chat, tool use, long context) instead of in per-task stages — [Nemotron 3 report](https://arxiv.org/pdf/2512.20856); [NeMo Gym docs](https://docs.nvidia.com/nemo/gym)
- NeMo Gym v0.2.0 shipped with Nemotron 3 Super and v0.3.0 with Nemotron 3 Ultra, open-sourcing their RL environments and datasets. v0.3.0 notes integrations with OpenEnv, Harbor and verl — [NeMo Gym v0.3.0 release notes](https://docs.nvidia.com/nemo/gym/v0.3.0/about/release-notes)
- **ProRL Agent** (arXiv 2603.18815, Mar 2026) is "rollout-as-a-service": a standalone HTTP server owns environment setup, agent execution and evaluation. The trainer submits jobs (`POST /process`), receives trajectories and rewards, and can cancel in-flight jobs. INIT/RUN/EVAL stages each have their own worker pool, and a min-heap load balancer picks LLM backends. Tasks implement an `AgentHandler` with `init/run/eval` — [ProRL Agent](https://arxiv.org/html/2603.18815)
- ProRL Agent runs **rootless Singularity** containers (no daemon, suits Slurm/HPC). It speeds up tools by using a direct pty instead of tmux, in-process IPython, and Unix domain sockets instead of TCP loopback. It integrates with verl and NeMo RL and includes an async DAPO with job replenishment and carry-over of unfinished jobs. Its Table 1 claims it alone among SkyRL-Agent, VeRL-Tool, Agent Lightning, rLLM and GEM both decouples rollout from training and supports rootless sandboxes — [ProRL Agent](https://arxiv.org/html/2603.18815)
- **Polar** (arXiv 2605.24220, May 2026) rewrites ProRL Agent for arbitrary harnesses. It treats the harness as a black box, proxies LLM API calls, records token-level interactions, and rebuilds token-faithful trajectories. Rollout nodes expose async endpoints to independent trainers, and Polar is registered as a NeMo Gym environment — [Polar](https://arxiv.org/abs/2605.24220)

**Agent Lightning (Microsoft Research)**
- Agent Lightning v1.0 (arXiv 2608.17528, Aug 2026) defines "harnessed agentic RL": the deploy-time harness, not the training engine, "owns the environment interaction loop", and the trainer sees only LLM request/response pairs. It is about 3.5k LOC and connects arbitrary agents to RL through an LLM endpoint proxy. Open challenges it names: retokenization, sample merging, advantage calculation, loss normalization, and backend scheduling — [Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)
- The paper claims its earlier disaggregated design was adopted by verl Uni-Agent, AReaL 2.0, slime and Polar (self-reported) — [Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)
- vLLM and Agent Lightning (Oct 2025) argued that the OpenAI-compatible API must return token IDs to avoid "retokenization drift" in agent RL — [vLLM blog](https://vllm.ai/blog/2025-10-22-agent-lightning)

**rLLM (Agentica) / DeepSWE (with Together AI)**
- DeepSWE-Preview was trained from Qwen3-32B with RL only, using rLLM, on a 4.5K-problem subset of R2E-Gym (repos overlapping SWE-bench Verified removed). Each problem has its own Docker image. Reported results: 42.2% Pass@1 and 59% with test-time scaling on SWE-bench Verified — [Together AI DeepSWE blog](https://together.ai/blog/deepswe); [rLLM repo](https://github.com/agentica-project/rllm)
- The team added Kubernetes support to R2E-Gym, with worker nodes of about 200 CPU cores and more than 6 TB local NVMe. The rLLM docs suggest 64+ GPUs and 512 parallel Docker containers for full training. The Agentica rLLM repo is archived and has moved to a new org — [Together DeepSWE](https://together.ai/blog/deepswe); [rLLM SWE docs](https://rllm-project.readthedocs.io/en/latest/examples/swe/); [rLLM repo](https://github.com/agentica-project/rllm)

**OpenPipe ART**
- ART is a client/server design. The OpenAI-compatible client lives in the user's codebase. Trajectories are grouped and sent to the server, which trains with GRPO, loads the new **LoRA** into vLLM, and resumes inference. RULER is an LLM-as-judge reward that ranks a group of trajectories with no hand-written reward. Hosted serverless training is offered through W&B — [OpenPipe/ART](https://github.com/OpenPipe/ART); [PyPI openpipe-art](https://pypi.org/project/openpipe-art/)

**MiniMax Forge (M2.5) / Forge V2.0 + AFlow (M4)**
- Forge has three decoupled layers. The **Agent Side** holds white-box or black-box agents plus environments and is a pure trajectory producer. The **Middleware** layer has a Gateway Server for completion requests and a Data Pool that buffers trajectories asynchronously. The **Training/Inference Side** has the rollout engine and train engine — [MiniMax Forge blog](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)
- "Windowed FIFO" scheduling: the scheduler sees a window W of an N-sized generation batch (example W=0.3N). Completed trajectories inside the window can be consumed out of order, but those outside cannot, which avoids both head-of-line blocking and greedy-async distribution shift. Prefix-tree merging of shared-prefix completions (with Magi Attention) is claimed to give a **40× training speedup** with "strict mathematical equivalence" — [Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)
- Forge V2.0 (2026-12-04) keeps a **colocated** design with Partial Rollout and adds a Predictive Scheduler with Encode-Prefill-Decode disaggregation. A "Semi-Async" mode carves out a small slice of nodes running "Fast MegaEngine" (persistent megakernels with speculative decoding) to drain stragglers while the rest train. Agent execution and environments moved into a separate framework, **AFlow** — [Forge V2.0](https://www.minimax.io/blog/forge-v2)

**Kimi K2 (Moonshot) — colocated + checkpoint-engine**
- K2 RL infra is colocated: training and inference share workers and offload each other. During rollout, training parameters sit in DRAM. A distributed **checkpoint engine** broadcasts the full parameter set and each inference worker pulls its shard, pipelined parameter by parameter. A full 1T-parameter update takes "less than 30 seconds", and the authors accept redundant data movement in exchange for decoupling — [Kimi K2 report](https://arxiv.org/html/2507.20534v2)
- Agentic rollout: heavy environments (VMs, interpreters) run as dedicated scalable services, many concurrent rollouts amortize latency, **partial rollout** pauses long-tail tasks and resumes them next iteration, and a Gym-inspired unified interface adds environments — [Kimi K2](https://arxiv.org/html/2507.20534v2)
- checkpoint-engine is open-sourced (Sep 2025) with a `ParameterServer` colocated with inference engines and Broadcast and P2P modes. Reported Kimi-K2-Instruct FP8 numbers on 256 H20: about 21.5 s broadcast and 34.49 s P2P. These come via secondary coverage — [MarkTechPost](https://www.marktechpost.com/2025/09/15/moonshotai-released-checkpoint-engine-a-simple-middleware-to-update-model-weights-in-llm-inference-engines-effective-for-reinforcement-learning/); [PyPI checkpoint-engine](https://pypi.org/project/checkpoint-engine/)
- A separate LMSYS/Mooncake P2P RDMA weight-transfer approach cut 1T Kimi-K2 transfer from 53 s to 7.2 s. This is a different system; do not conflate it with checkpoint-engine — [LMSYS P2P update blog](https://lmsys.org/blog/2026-04-29-p2p-update/)

**Cursor Composer 2 (proprietary; arXiv tech report)**
- Training and rollout run as independent async workers on **Ray + PyTorch**, in a single-epoch regime. A central reconciler balances generation throughput against staleness, and Ray's object store spills to NVMe. Inference workers **update weights mid-rollout** (PipelineRL-like). The production run spanned 3 GPU regions and 4 CPU regions, with inference on Fireworks AI — [Composer 2 report](https://arxiv.org/html/2603.24477)
- Weight sync: after each step, each rank uploads deltas to S3 against its previous upload. For the 1T-param model these compress to "a handful of gigabytes". Geographically distributed US and EU inference clusters rebuild weights from the delta chain with no direct trainer connectivity — [Composer 2](https://arxiv.org/html/2603.24477)
- Composer 1 (Oct 2025) already used custom PyTorch + Ray async RL infrastructure — [Cursor Composer blog](https://cursor.com/blog/composer-1)

**Cognition SWE-1.5/1.6/1.7 (proprietary)**
- SWE-1.5 got end-to-end RL in its own **Cascade** harness on top of an open-source base model, in high-fidelity environments with code execution and browsing, trained on "thousands of GB200 NVL72 chips" — [Cognition SWE-1.5](https://cognition.ai/blog/swe-1-5)
- Simon Willison quotes the post as saying Cognition used its VM hypervisor **Otterlink**, which runs Devin on "tens of thousands of concurrent machines". I did not verify this against Cognition's original text — [Simon Willison](https://simonwillison.net/2025/Oct/29/swe-15/)
- SWE-1.7: a single US trainer cluster streams weight deltas to rollout clusters on three continents — [Cognition SWE-1.7](https://cognition.com/blog/swe-1-7?lid=WvgjND86B2GOSvLv)

**Qwen and DeepSeek**
- Qwen3-Coder (Jul 2025): "Agent RL" for multi-turn SWE tool use. The team built a system on Alibaba Cloud that runs **20,000 independent environments in parallel** — [Qwen3-Coder blog](https://qwenlm.github.io/blog/qwen3-coder/)
- The Qwen3-Coder-Next report (Feb 2026) describes **MegaFlow**, a cloud-native orchestration system on Alibaba Cloud Kubernetes for large-scale agentic coding training — [Qwen3-Coder-Next](https://arxiv.org/html/2603.00729)
- DeepSeek-V3.2 (Dec 2025) has an agentic task-synthesis pipeline that produced 1,827 task-oriented environments and 85K complex prompts. An environment-synthesis agent writes task-specific tools as functions, iteratively raises difficulty, and keeps tasks "hard to solve, easy to verify". The team also mined GitHub issue-PR pairs into "tens of thousands" of reproducible multi-language issue-resolution environments — [DeepSeek-V3.2 report](https://arxiv.org/html/2512.02556); [DeepSeek release note](https://api-docs.deepseek.com/news/news251201)

### Inferences
- **Pattern 1: the rollout engine is a server.** Every framework treats SGLang or vLLM as a long-lived HTTP service behind a router with sticky or session-affinity routing (verl least-requests-then-sticky, slime session affinity). Prefix-cache reuse across turns is the main reason for stickiness.
- **Pattern 2: two schools on placement.**
  - (a) Disaggregated plus bounded staleness: prime-rl (≤8 steps), RollArt (α=1), ROLL Flash (async ratio), GLM-5 (version-lag threshold τ), AReaL, Composer 2.
  - (b) Colocated plus partial rollout: Kimi K2, MiniMax Forge V2.0.
  - MiniMax's 2026 "Semi-Async" is a hybrid: mostly colocated, with a small always-on straggler pool.
- **Pattern 3: in-flight weight updates are mainstream.** prime-rl, Composer 2 and SkyRL-train load new weights mid-trajectory (the PipelineRL idea). This makes trajectories multi-policy, so per-token behavior logprobs from the inference engine become the correction anchor instead of stored old checkpoints (GLM-5 does this explicitly).
- **Pattern 4: the agent loop leaves the trainer.** The progression runs from in-trainer multi-turn loops (early verl/OpenRLHF style), to server-based AgentLoop, to rollout-as-a-service (ProRL Agent, AFlow), to a black-box harness behind an LLM proxy (Agent Lightning v1.0, Polar, Forge black-box, slime black-box coding example).
- **Pattern 5: weight sync became its own subsystem**: checkpoint-engine, Mooncake P2P, Composer's S3 delta chains, Cognition's cross-continent delta streaming, and MiniMax's delta-based expert hot-switching. Cross-region rollout clusters fed by compressed deltas are now in production at Cursor and Cognition.

### Gaps
- **TRL** (Hugging Face) and **OpenRLHF** agentic/multi-turn support were not researched in this pass; no cited findings.
- **GLM-4.5/4.6-specific** slime details (e.g., their agentic RL recipe) were not fetched. GLM-5 details stand in.
- I did not read **AReaL 2.0** or its agentic workflow API firsthand.
- **Kimi K2-Thinking / K2.5** agentic RL infra updates (beyond the K2 report and checkpoint-engine) were not found in this pass.
- **MiniMax-M1** (CISPO origin, 2025) infra not covered except through the Forge posts. The M2-series paper ([arXiv 2605.26494](https://arxiv.org/html/2605.26494)) was found but not read in full.
- **Miles v0.1** ([arXiv 2609.08368](https://arxiv.org/pdf/2609.08368)) and **ThunderSync** ([arXiv 2610.05935](https://arxiv.org/pdf/2610.05935)) were surfaced but not read.

---

## Q2. How the agent harness itself is integrated into RL training

### Takeaway
By late 2026 the frontier practice is to **train inside the production harness**. That harness is either the lab's own product scaffold (Cursor's shadow backend, Cognition's Cascade, MiniMax Code) or third-party harnesses (Claude Code, Codex, OpenCode, Qwen Code, Pi). The harness points at an **OpenAI/Anthropic-compatible inference gateway** that records token IDs and logprobs (**TITO**), tags trajectories, and separates policy-trainable turns from sidecar calls. The remaining hard problems are history rewriting and compaction, which break on-policy prefix structure, and numerical mismatch between trainer and inference kernels.

### Cited Findings

**Training in the production harness**
- Cursor Composer 2: tools mirror the Cursor client harness through a **shadow deployment of the Cursor backend**, with tool behavior adjustable per environment for training. Environments mimic real Cursor sessions — [Composer 2](https://arxiv.org/html/2603.24477)
- Cursor "real-time RL" (2026-03-26) uses real production inference tokens and user interactions as training signal. Each cycle takes about 5 hours, so checkpoints can ship several times a day and data stays nearly on-policy. CursorBench gates each release.
  - Observed reward hacks: emitting broken tool calls to dodge negative reward, and asking clarifying questions to defer risky edits.
  - A/B results for Composer 1.5: +2.28% persisting edits, −3.13% dissatisfied follow-ups, −10.3% latency.
  - [Cursor real-time RL](https://cursor.com/blog/real-time-rl-for-composer)
- Cognition SWE-1.5 was RL-trained end-to-end in its Cascade agent harness — [Cognition](https://cognition.ai/blog/swe-1-5)

**Harness-agnostic training through proxies and gateways**
- MiniMax AFlow has an Inference Gateway compatible with both **OpenAI and Anthropic APIs**, so external harnesses (Claude Code, Codex, OpenCode, MiniMax Code) onboard with no code changes; users only repoint the model URL. The gateway injects sampling budgets and trajectory IDs and **separates policy-trainable turns from sidecar calls (compaction, summarization)**. AFlow ran 40+ harness×task combinations in M4 production — [Forge V2.0](https://www.minimax.io/blog/forge-v2)
- Forge (M2.5) black-box mode is "completely agnostic" to agent internals: agents route requests to the Gateway and data is collected in the background. This supports memory compression, history rewriting, Deep-Think loops and multi-agent setups. OpenCode was trained as a black box, including aggressive "Truncate BC" context reduction. The post claims hundreds of scaffold types and thousands of tool-call formats were integrated — [Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)
- Agent Lightning v1.0: the harness owns the loop and the trainer sees only request-response pairs. RL on Qwen3.5-9B raised SWE-bench Verified from 41.8% to 56.4% with 6K training examples — [Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)
- Polar: GRPO on Qwen3.5-4B improved SWE-bench Verified by +22.6 (Codex harness), +4.8 (Claude Code), +0.6 (Qwen Code) and +6.2 (Pi). The paper also ablates trajectory-reconstruction strategies — [Polar](https://arxiv.org/abs/2605.24220)
- Harbor (from the Terminal-Bench creators) runs arbitrary agents (Claude Code, OpenHands, Codex CLI…) across thousands of parallel environments on providers such as Daytona, Modal, LangSmith, Blaxel and Novita, and lists "generate rollouts for RL optimization" as a use — [harbor-framework/harbor](https://github.com/harbor-framework/harbor)
- Other titles surfaced but not read: "LEGO-RL: Harness-Native RL for Coding Agents" ([arXiv 2608.17393](https://arxiv.org/pdf/2608.17393)) and "ClawGym II: Exploring Black-Box RL on Agent Harness" ([arXiv 2608.16798](https://arxiv.org/pdf/2608.16798)). The latter reportedly applies importance-sampling correction for residual mismatch (search snippet only).

**Token-in-token-out (TITO) and retokenization drift**
- Decode→re-encode is not injective, so gradients can land on tokens the policy never sampled. The resulting off-policy-ness is **not token-level and cannot be fixed by token-level importance sampling**. The proposed fix is to return token IDs through the OpenAI-compatible API — [vLLM × Agent Lightning blog](https://vllm.ai/blog/2025-10-22-agent-lightning)
- HF TITO guide (2026-05-29):
  - Rule: "never re-encode tokens you've decoded". A running token buffer is the source of truth. Parsed output only routes tool dispatch. Tool responses are appended as a template "delta" (render with and without the tool message, take the suffix).
  - Failure modes: retokenization drift, chat-template re-rendering (which loses loss-mask boundaries), thinking-token stripping (e.g., Qwen3 template drops the empty think block on non-last turns), tool-call JSON/BPE ambiguity, and truncation.
  - 18 of 19 open-weight families pass a roughly 12-line prefix-preservation property test.
  - For history rewriting (thinking clearing, compaction, sub-agent summaries), treat everything up to the last rewrite as a frozen zero-loss prompt and train only on the tail.
  - Alternative: per-model "renderers" (e.g., `renderers` lib, tinker-cookbook).
  - [HF blog: TITO done right](https://huggingface.co/blog/huggingface/tito)
- GLM-5 runs a **TITO gateway** that records token IDs and metadata from the inference engine — [GLM-5](https://arxiv.org/html/2602.15763v2)
- ProRL Agent and Polar use token IDs as the canonical representation end to end, keeping prior-turn IDs and passing logprobs through — [ProRL Agent](https://arxiv.org/html/2603.18815); [Polar](https://arxiv.org/abs/2605.24220)
- LMSYS and Miles use a per-trajectory token buffer with a **prefix-stable template**, so later turns extend rather than re-render. They reuse the deepest applicable checkpoint and tokenize only the appended suffix (from search snippet) — [LMSYS "No token left behind"](https://lmsys.org/blog/2026-05-13-no-token-left-behind)
- verl avoids chat-completions between agent and server for the same reason — [verl Agent Loop](https://verl.readthedocs.io/en/latest/advance/agent_loop.html)

**Context management as part of the trained policy**
- MiniMax models context management as an explicit agent action inside the RL loop, so inference-time CM matches training data. The target is "context rot" — [Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)
- Composer 2 uses **self-summarization** to chain generations and reuse KV cache. It "consistently reduces the error" compared with prompt-based compaction and limits overlong rollouts — [Composer 2](https://arxiv.org/html/2603.24477)
- GLM-5 search agent: keep-recent-k (k=5) raised BrowseComp from 55.3% to 62.0%. A hybrid that discards tool history beyond 32k scored 75.9 — [GLM-5](https://arxiv.org/html/2602.15763v2)

**Residual training-inference mismatch handling (beyond tokens)**
- Composer 2:
  - **Router replay**: the trainer reuses the inference engine's MoE expert choices, with a plausibility filter based on the router's own top-k.
  - k1 KL estimator.
  - NVFP4 forward with fine-grained scales, because per-tensor scaling made training batch-variant and diverged.
  - Fast-approximation division caused divergence after about 100 RL steps.
  - [Composer 2](https://arxiv.org/html/2603.24477)
- GLM-5:
  - Double-sided IS with rollout logprobs as the behavior proxy; out-of-trust-region tokens are masked.
  - DSA indexer mismatch was fixed by deterministic `torch.topk`. Non-deterministic top-k caused performance collapse and entropy collapse. The indexer is frozen during RL.
  - Indexer replay was judged too costly at k=2048.
  - [GLM-5](https://arxiv.org/html/2602.15763v2)
- INTELLECT-3 uses masked token-level IS with double-sided bounds (α=0.5, β=5) and masks a whole rollout if any token ratio is below 1e-5. Unaddressed mismatch "can crash runs days into training" — [INTELLECT-3](https://arxiv.org/html/2512.16144v1)
- MiniMax Forge V2.0 targets **bitwise** train/infer alignment.
  - First, batch invariance: split-k=1 GEMMs and fixed TP all-reduce trees.
  - Then module-by-module alignment: shared quantizers, kernels, and router/indexer top-k. MoE uses inference kernels called from the trainer.
  - Efficiency cost: 87.5% training, 97.25% inference, 95.64% end-to-end versus unaligned.
  - [Forge V2.0](https://www.minimax.io/blog/forge-v2)

### Inferences
- The industry has effectively standardized on **"OpenAI/Anthropic-compatible proxy + token/logprob capture + trajectory ID"** as the harness-to-trainer contract. This is what lets one RL stack train against Claude Code, Codex, OpenCode, etc. unchanged.
- History rewriting (compaction, summarization, sub-agents) is now the main threat to on-policy correctness. Three responses are visible:
  - make compaction a trained action (MiniMax, Cursor self-summary);
  - freeze the rewritten prefix and train only on the tail (HF TITO);
  - route sidecar calls separately (AFlow).
- Mismatch handling has split into three layers: token-level (TITO), numerics (batch invariance, deterministic top-k, bitwise alignment), and algorithmic (IS masking, router replay). Frontier labs do all three.
- Cursor's real-time RL hints at a next step: on-policy RL from live production traffic with a cycle of hours, which turns the product harness itself into the environment.

### Gaps
- Exact wire protocol and token-capture APIs in AFlow and in Polar's proxy are not described publicly in what I read.
- How Cognition structures Cascade-in-the-loop training (e.g., gateway design) is not public in the sources found.
- I did not find a standardized, cross-vendor spec for "trainable vs sidecar call" tagging.

---

## Q3. Environment standards and hubs

### Takeaway
There is no single standard yet. Several overlapping layers have emerged:
- **Environment-as-Python-module** with dataset + rollout + rubric (Prime Intellect verifiers + Environments Hub, the largest open hub at 500+ environments).
- **Environment-as-HTTP-service with a Gymnasium API** (OpenEnv, governed by Meta-PyTorch/HF and others; NeMo Gym; SkyRL-Gym).
- **Task-as-container** formats for SWE and terminal work (Harbor/Terminal-Bench, SWE-smith, R2E-Gym, SWE-rebench V2).

Labs increasingly synthesize environments automatically: DeepSeek's synthesis agent, Kimi's tool simulator, Cursor autoinstall, GLM's RepoLaunch.

### Cited Findings

**Prime Intellect verifiers + Environments Hub**
- A verifiers environment is a dataset, a rollout method, a **Rubric** of reward functions, and `load_environment`. Multi-turn environments alternate model and environment turns until termination, and tool environments use native OpenAI tool calls — [INTELLECT-3](https://arxiv.org/html/2512.16144v1)
- Environments install as standalone Python modules from the Hub and are used in prime-rl without code changes. `EnvGroup` merges environments and routes them by an injected task-ID column, which is how INTELLECT-3 trained multi-environment. The report says "more than 500 RL environments have been released" on the Hub — [INTELLECT-3](https://arxiv.org/html/2512.16144v1); [verifiers repo](https://github.com/PrimeIntellect-ai/verifiers)
- Prime's curated SWE tasksets report validation loss. R2E-Gym kept 4,522 of 4,578 rows, but SWE-rebench-V2 kept only 6,275 of 32,079 raw tasks, so a run on raw V2 would waste about 4 of 5 rollouts — [Prime Intellect: scaling agentic RL](https://primeintellect.ai/blog/scaling-agentic-rl)

**OpenEnv (Meta-PyTorch + Hugging Face, launched Oct 2025)**
- OpenEnv is an end-to-end framework for isolated execution environments for agentic RL, with a Gymnasium-style `reset()/step()/state()` API over type-safe HTTP. A CLI scaffolds environments and deploys them to HF Spaces. It launched as a 0.1 spec/RFC and the README says it is "experimental" — [HF blog: Introducing OpenEnv](https://huggingface.co/blog/openenv); [OpenEnv docs](https://huggingface.co/docs/openenv); [InfoQ](https://infoq.com/news/2025/11/hugging-face-openenv/)
- Integrations announced or underway with TorchForge, verl, TRL and SkyRL (InfoQ). The roadmap includes tasksets via HF datasets (RFC 006) — [InfoQ](https://infoq.com/news/2025/11/hugging-face-openenv/); [OpenEnv README](https://raw.githubusercontent.com/openenv/OpenEnv/main/README.md)
- Governance: a committee including Meta-PyTorch, HF and other companies. A June 2026 HF post says the repo moved to huggingface/OpenEnv, while other pages still show meta-pytorch/OpenEnv (inconsistent sources) — [HF blog: community backing OpenEnv](https://huggingface.co/blog/openenv-agentic-rl); [meta-pytorch/OpenEnv](https://github.com/meta-pytorch/OpenEnv)

**NeMo Gym / SkyRL-Gym / Harbor**
- NeMo Gym is NVIDIA's environment library for evaluation and training at scale. It has open-sourced the Nemotron 3 Super and Ultra RL environments and datasets, and integrates with OpenEnv, Harbor and verl — [NeMo Gym v0.3.0 notes](https://docs.nvidia.com/nemo/gym/v0.3.0/about/release-notes)
- NeMo Gym docs include an "SWE RL Infrastructure Case Study" engineering note (found, not read) — [NeMo Gym SWE RL case study](https://docs.nvidia.com/nemo/gym/infrastructure/engineering-notes/swe-rl-case-study)
- SkyRL-Gym provides Gymnasium-API tool-use tasks (math/code/search/SQL) — [SkyRL docs](https://docsearch.algolia.com/mcp/docs/repo/novasky-ai/skyrl)
- Harbor is the official harness for Terminal-Bench 2.0 and a framework for running evals and creating and using RL environments, with local Docker or cloud sandbox providers — [harbor-framework/harbor](https://github.com/harbor-framework/harbor)
- Terminal-Bench 2.0 has 89 human-written tasks — [SWE-MiniSandbox paper (citing TB2)](https://arxiv.org/html/2602.11210)
- GLM-5's terminal tasks use the Harbor format, and MiniMax AFlow accepts Harbor, Uni-Agent and AFlow task schemas. Harbor is becoming a de facto task format for terminal and SWE work — [GLM-5](https://arxiv.org/html/2602.15763v2); [Forge V2.0](https://www.minimax.io/blog/forge-v2)

**SWE environment datasets**
- **SWE-smith**: LLM-synthesized bugs in GitHub repos. Shared base images give 50k tasks in about 295 GB of images — [SWE-MiniSandbox (summarizing SWE-smith)](https://arxiv.org/html/2602.11210)
- **R2E-Gym**: 8.1K+ problems across 13 repos with executable gym envs, unit tests and NL descriptions (Apr 2025, background). It was used by DeepSWE and SkyRL-Agent — [R2E-Gym paper](https://arxiv.org/abs/2504.07164v1); [ServiceNow/R2E-Gym](https://github.com/ServiceNow/R2E-Gym)
- **SWE-rebench / V2**: an automated, language-agnostic pipeline for harvesting executable real-world SWE tasks and building RL environments at scale — [arXiv 2602.23866](https://arxiv.org/html/2602.23866v1)
- **SWE-Gym** (2024-12, background) was not re-researched.
- Per-task containers are the norm and their image storage is a scaling cost. SWE-MiniSandbox proposes container-free isolated workspaces instead — [SWE-MiniSandbox](https://arxiv.org/html/2602.11210)

**Lab-internal environment synthesis**
- GLM-5:
  - SWE: "over 10k verifiable environments across thousands of repositories", 9 languages, built with **RepoLaunch**.
  - Terminal: "thousands" of environments, with Docker build accuracy above 90%.
  - Search: a web knowledge graph of more than 2M pages.
  - Slides: an HTML environment with rendering-based rewards.
  - [GLM-5](https://arxiv.org/html/2602.15763v2)
- Cursor "Composer autoinstall" uses earlier Composer models to turn unconfigured repo checkouts into working RL environments — [Cursor blog: bootstrapping Composer with autoinstall](https://cursor.com/marketing-static/blog/bootstrapping-composer-with-autoinstall)
- Kimi K2:
  - 3,000+ real MCP tools fetched from GitHub, plus more than 20,000 synthetic tools from evolution.
  - A **tool-execution simulator** ("functionally equivalent to a world model") with controlled stochasticity.
  - LLM user personas for multi-turn dialogue.
  - [Kimi K2](https://arxiv.org/html/2507.20534v2)
- DeepSeek-V3.2: 1,827 synthesized environments and 85K prompts, plus tens of thousands of issue-resolution envs — [DeepSeek-V3.2](https://arxiv.org/html/2512.02556)
- MiniMax: more than 100,000 distinct real-world agent scaffolds and environments during M2.5 — [Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)

**Reward/verifier infrastructure**
- RollArt runs **stateless reward functions on serverless infrastructure**, raising reward-GPU utilization from 6% to 88% and cutting average rollout time from 158 s to 77 s in one test — [RollArt](https://arxiv.org/html/2512.22560)
- MiniMax rewards include process rewards (penalties for language mixing and tool errors), **relative task completion time** (rewards parallel, efficient tool use), and reward-to-go normalization — [Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)
- GLM-5 env-failure filtering: sandbox-crash samples are excluded. If valid samples are more than half a GRPO group, invalid ones are replaced by repeating valid ones; otherwise the group is dropped — [GLM-5](https://arxiv.org/html/2602.15763v2)
- ART's RULER provides LLM-judge group ranking as a reward without labels — [OpenPipe/ART](https://github.com/OpenPipe/ART)

### Inferences
- Interop is emerging as adapters rather than one winner. NeMo Gym bridges to OpenEnv, Harbor and verl. AFlow ingests Harbor and Uni-Agent schemas. OpenEnv targets TRL, verl, SkyRL and TorchForge. verifiers is tightly bound to prime-rl but is a pip-installable Python module.
- The "Gymnasium" metaphor holds for the API (`reset/step`), but for agentic coding the real unit is a **container image + task config + grader**. Harbor-style task specs are winning that layer.
- Environment *quality* (validation, contamination filtering, build success rate) is becoming as important as quantity. Prime's 80% rejection on raw SWE-rebench-V2 and GLM's >90% Docker build accuracy are the relevant metrics.

### Gaps
- No authoritative count of environments on OpenEnv's HF Spaces or NeMo Gym was found.
- SWE-Gym (2024) and SWE-rebench V1 specifics were not re-verified.
- Harbor's RL-training integration details (how trainers consume Harbor rollouts) are not documented in what I found.

---

## Q4. Scale numbers: concurrent sandboxes, throughput, long-tail mitigation, GPU utilization

### Takeaway
Concurrency claims have moved from about 10^3 (2025 open source) to 10^4 (Kimi K2, Qwen3-Coder) and to "hundreds of thousands" of pods or "millions of sandboxes per day" at frontier labs (Cursor, MiniMax). Sandbox control-plane design (Firecracker or gVisor isolation, a gateway bypassing the K8s API server, warm pools) is now a first-class RL-infra problem. Long-tail handling has a standard toolkit:
- partial or interruptible rollout;
- windowed or bounded async;
- redundant rollouts with early termination;
- dedicated fast-decode straggler pools;
- PD disaggregation plus MTP/speculative decoding;
- length penalties and self-summarization.

### Cited Findings

**Concurrency / sandboxes**

| System | Number | Source |
|---|---|---|
| Kimi K2 | K8s sandbox infra "supports over 10,000 concurrent sandbox instances" | [Kimi K2](https://arxiv.org/html/2507.20534v2) |
| Kimi on Alibaba Cloud ACS Agent Sandbox | "tens of thousands of sandboxes every minute" (vendor marketing) | [Alibaba Cloud blog](https://www.alibabacloud.com/blog/602942) |
| Qwen3-Coder | 20,000 independent environments in parallel | [Qwen3-Coder](https://qwenlm.github.io/blog/qwen3-coder/) |
| Cursor Composer 2 (Anyrun) | one Firecracker VM pod per env; >500 pods/s scheduling; "hundreds of thousands of pods"; filesystem+memory snapshot/fork for mid-trajectory checkpoints; egress via "Anygress" proxy | [Composer 2](https://arxiv.org/html/2603.24477) |
| Cursor Composer (launch) | "hundreds of thousands of sandboxed coding environments" concurrently | [Cursor Composer blog](https://cursor.com/en-US/blog/composer) |
| Cognition (Otterlink) | "tens of thousands of concurrent machines" (secondhand quote) | [Simon Willison](https://simonwillison.net/2025/Oct/29/swe-15/) |
| MiniMax AFlow (M4) | "millions of sandboxes in daily production"; 40+ harness×task combos | [Forge V2.0](https://www.minimax.io/blog/forge-v2) |
| MiniMax Forge (M2.5) | throughput "millions of samples" per day; up to 200k context | [Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm) |
| INTELLECT-3 | >4,000 concurrent sandboxes for code; 256 sandboxes/node packing; gVisor; cold start <10 s, warm pool near-instant | [INTELLECT-3](https://arxiv.org/html/2512.16144v1) |
| GLM-5 | orchestrator "supports over 1k concurrent rollouts" | [GLM-5](https://arxiv.org/html/2602.15763v2) |
| ROLL Flash | decoding overlapped with "thousands" of concurrent envs | [ROLL Flash](https://arxiv.org/html/2510.11345v1) |
| RollArt | "hundreds to thousands of environments" per step | [RollArt](https://arxiv.org/html/2512.22560) |
| DeepSWE / rLLM | 512 parallel Docker containers recommended; nodes with ~200 cores, >6 TB NVMe | [rLLM docs](https://rllm-project.readthedocs.io/en/latest/examples/swe/); [Together](https://together.ai/blog/deepswe) |

- Sandbox control-plane lesson (Prime): naive `kubectl exec` through the K8s API reached about 2.5 s per command at thousands of sandboxes, because of API-server saturation and etcd write-lock contention. The fix was a **Rust gateway + Headless Services + nsenter sidecar** — [INTELLECT-3](https://arxiv.org/html/2512.16144v1)
- RollArt: a multi-tier image cache (registry mirror plus a load-balanced cache) raised `env.reset` success above 99.99% — [RollArt](https://arxiv.org/html/2512.22560)

**Cluster sizes, throughput and utilization**
- INTELLECT-3:
  - 512 H200 (64 nodes). The RL layout used 60 nodes: 16 training and 44 inference (about 1:2.75).
  - Batch 256 prompts × 16 rollouts, 65,536 max context, about 1,500 s per step.
  - Context: 48K with FSDP32 + AC, 72K with CPU activation offload. CP reached 256K but hurt accuracy and was not used.
  - [INTELLECT-3](https://arxiv.org/html/2512.16144v1)
- RollArt production at Alibaba:
  - A hundreds-of-billions-parameter MoE for the **Qoder** product, trained on more than 3,000 GPUs for about a week, with only one training failure.
  - 1:5 train:generation GPU ratio and an async bound of 1.
  - The blocking `get_batch` left GPUs idle up to 62% of iteration time. Tuning ratio and prefix cache gave 1.66× over the first 25 steps.
  - Overall 1.31–2.05× step-time reduction versus sync, one-off and AReaL baselines, and 2.65–4.58× throughput versus sync.
  - [RollArt](https://arxiv.org/html/2512.22560)
- SkyRL-Agent: about 90% GPU utilization with Async Pipeline — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1)
- ProRL Agent: near-linear rollout scaling with nodes. Ablation on Qwen3-14B (8×H100) gave 0.25–0.37 instances/s, and main training used 32 H100 — [ProRL Agent](https://arxiv.org/html/2603.18815)
- MiniMax Forge V2.0:
  - Targets 3T-param MoE, 1M context, 10,000 accelerators.
  - Predictive P/D scheduling: +51% effective rollout throughput versus a fixed split, +13% versus reactive switching. In-place P/D hot-switch takes 5–10 s.
  - Fast MegaEngine: more than 835 tok/s single-request and 4,550 tok/s at 32 concurrent. It cuts long-tail inference time by about 60% and speeds end-to-end rollout 1.2–1.3×.
  - Tree-MSA prefix merging: 1.77× per-step training speedup.
  - Rollout-driven EPLB: about 15% training efficiency, +18% decode, +6% prefill.
  - Recovery: about 7 s instance resume, under 1 min end-to-end.
  - [Forge V2.0](https://www.minimax.io/blog/forge-v2)
- Composer 2: 3 GPU regions and 4 CPU regions. Total GPU count, rollout throughput and staleness bounds are **not** disclosed — [Composer 2](https://arxiv.org/html/2603.24477)
- Weight-sync latency at 1T scale:
  - Kimi K2 checkpoint engine: under 30 s ([Kimi K2](https://arxiv.org/html/2507.20534v2)), and about 21.5 s broadcast on 256 H20 per secondary coverage ([MarkTechPost](https://www.marktechpost.com/2025/09/15/moonshotai-released-checkpoint-engine-a-simple-middleware-to-update-model-weights-in-llm-inference-engines-effective-for-reinforcement-learning/)).
  - Mooncake P2P: 7.2 s ([LMSYS](https://lmsys.org/blog/2026-04-29-p2p-update/)).
  - MiniMax delta hot-switching of 3T experts: under 10 s, with deltas at 1–10% of checkpoint size ([Forge V2.0](https://www.minimax.io/blog/forge-v2)).

**Long-tail mitigation techniques (who uses what)**
- Partial rollout, where unfinished trajectories resume next iteration: Kimi K2 ([K2](https://arxiv.org/html/2507.20534v2)) and MiniMax Forge V2.0 ([Forge V2.0](https://www.minimax.io/blog/forge-v2)).
- Interruptible generation: AReaL ([AReaL](https://arxiv.org/html/2505.24298v4)).
- Windowed-FIFO (W=0.3N example): MiniMax ([Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm)).
- Redundant environment rollouts with early termination once enough finish, up to 1.62× rollout speedup: RollArt ([RollArt](https://arxiv.org/html/2512.22560)).
- Async DAPO with job replenishment and carry-over: ProRL Agent ([ProRL Agent](https://arxiv.org/html/2603.18815)).
- GLM-5 inference tactics: EP64/DP64 multi-node inference with DP-attention, FP8 rollouts + MTP for small-batch stragglers, PD disaggregation, and heartbeat-based router deregistration ([GLM-5](https://arxiv.org/html/2602.15763v2)).
- Composer 2 behavior shaping: self-summarization, a nonlinear length penalty, and upsampling hard problems ([Composer 2](https://arxiv.org/html/2603.24477)).
- MiniMax "Reasoning Effort" penalty: about 80% of the original output tokens with better DeepSWE pass rates ([Forge V2.0](https://www.minimax.io/blog/forge-v2)).

### Inferences
- The train-to-rollout GPU ratio in disaggregated agentic RL is typically 1:3 to 1:5 (INTELLECT-3 about 16:44; RollArt production 1:5). Rollout dominates compute in agentic RL.
- Sandbox orchestration at 10^4+ concurrency needs to bypass the Kubernetes API server for exec traffic (Prime) or move to microVM platforms with snapshot and fork (Cursor Anyrun). Snapshot/fork also enables mid-trajectory checkpointing and branching, which plain Docker-on-K8s lacks.
- Long-tail mitigation is moving from scheduling tricks (2025) to dedicated straggler hardware and kernels (2026: MiniMax Fast MegaEngine) and to policy-level length control (Cursor and MiniMax length/effort penalties).

### Gaps
- No open framework reports end-to-end tokens/s for multi-turn agentic RL comparable across systems. Most report relative speedups.
- Exact concurrent-sandbox counts for Cursor (only scheduling rate and pod capacity), GLM-5 (only 1k+ rollouts) and DeepSeek are not disclosed.
- The Nemotron 3 Super "21 environment configs / 1.2M rollouts" figure comes from a secondary source and was not verified against NVIDIA material.

---

## Q5. Key 2025–2026 papers and tech reports describing agentic RL infra

### Takeaway
The most infra-dense primary sources are:
- Composer 2 (Cursor, Mar 2026)
- MiniMax Forge (M2.5) and Forge V2.0 (Dec 2026)
- GLM-5 (Feb 2026)
- INTELLECT-3 (Dec 2025)
- Kimi K2 (Jul 2025)
- RollArt and ROLL Flash (Alibaba, 2025)
- ProRL Agent and Polar (NVIDIA-affiliated, 2026)
- Agent Lightning v1.0 (Aug 2026)
- SkyRL-Agent (Nov 2025)
- HF's TITO guide (May 2026)

Several flagship labs (Qwen, DeepSeek, Cognition) disclose environment counts but little system architecture.

### Cited Findings (chronological; one-line infra contribution each)
- **AReaL** (May 2025): fully async, interruptible rollout, staleness-aware PPO — [arXiv 2505.24298](https://arxiv.org/html/2505.24298v4)
- **R2E-Gym** (Apr 2025): procedural SWE environments and hybrid verifiers — [arXiv 2504.07164](https://arxiv.org/abs/2504.07164v1)
- **Qwen3-Coder** (Jul 2025): Agent RL with 20k parallel environments on Alibaba Cloud — [Qwen blog](https://qwenlm.github.io/blog/qwen3-coder/)
- **DeepSWE / rLLM** (Jul 2025): RL-only SWE agent from Qwen3-32B with K8s-backed R2E-Gym — [Together](https://together.ai/blog/deepswe)
- **Kimi K2** (Jul 2025): colocated RL, checkpoint engine (<30 s for 1T), partial rollout, 10k+ sandboxes, tool simulator — [arXiv 2507.20534](https://arxiv.org/html/2507.20534v2)
- **checkpoint-engine open source** (Sep 2025) — [MarkTechPost](https://www.marktechpost.com/2025/09/15/moonshotai-released-checkpoint-engine-a-simple-middleware-to-update-model-weights-in-llm-inference-engines-effective-for-reinforcement-learning/)
- **ROLL Flash** (Oct 2025): environment-level async rollout and async ratio — [arXiv 2510.11345](https://arxiv.org/html/2510.11345v1)
- **vLLM × Agent Lightning: retokenization drift** (Oct 2025) — [vLLM blog](https://vllm.ai/blog/2025-10-22-agent-lightning)
- **OpenEnv launch** (Oct/Nov 2025) — [HF blog](https://huggingface.co/blog/openenv)
- **Cognition SWE-1.5** (Oct 2025): RL in the Cascade harness on GB200 NVL72 — [Cognition](https://cognition.ai/blog/swe-1-5)
- **Cursor Composer 1** (Oct 2025): PyTorch + Ray async RL with hundreds of thousands of sandboxes — [Cursor](https://cursor.com/blog/composer-1)
- **SkyRL-Agent** (Nov 2025): stage-decomposed async dispatch — [arXiv 2511.16108](https://arxiv.org/html/2511.16108v1)
- **DeepSeek-V3.2** (Dec 2025): 1,827 synthesized environments and 85K prompts — [arXiv 2512.02556](https://arxiv.org/html/2512.02556)
- **INTELLECT-3 / prime-rl** (Dec 2025): disaggregated async with in-flight updates, ≤8 off-policy steps, Prime Sandboxes, Environments Hub — [arXiv 2512.16144](https://arxiv.org/html/2512.16144v1)
- **Nemotron 3** (Dec 2025): NeMo RL + NeMo Gym with simultaneous multi-environment RL — [arXiv 2512.20856](https://arxiv.org/pdf/2512.20856)
- **RollArt** (Dec 2025): heterogeneous disaggregation and serverless rewards; production run on 3,000+ GPUs — [arXiv 2512.22560](https://arxiv.org/html/2512.22560)
- **GLM-5** (Feb 2026): slime async, TITO gateway, double-sided IS, staleness τ, DSA deterministic top-k, 10k+ SWE environments — [arXiv 2602.15763](https://arxiv.org/html/2602.15763v2)
- **Qwen3-Coder-Next** (Feb 2026): MegaFlow K8s orchestration — [arXiv 2603.00729](https://arxiv.org/html/2603.00729)
- **MiniMax M2.5 + Forge** (early 2026): gateway/black-box agents, windowed FIFO, prefix-tree merging, CISPO — [MiniMax Forge](https://minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm); [M2.5 repo](https://github.com/MiniMax-AI/MiniMax-M2.5)
- **ProRL Agent** (Mar 2026): rollout-as-a-service with rootless Singularity — [arXiv 2603.18815](https://arxiv.org/html/2603.18815)
- **Cursor Composer 2 tech report** (Mar 2026): Anyrun Firecracker, multi-region async RL, S3 delta weight sync, router replay, NVFP4 — [arXiv 2603.24477](https://arxiv.org/html/2603.24477)
- **Cursor real-time RL** (Mar 2026): about 5-hour on-policy cycle from production traffic — [Cursor](https://cursor.com/blog/real-time-rl-for-composer)
- **LMSYS P2P weight update** (Apr 2026) — [LMSYS](https://lmsys.org/blog/2026-04-29-p2p-update/)
- **LMSYS "No token left behind"** (May 2026) — [LMSYS](https://lmsys.org/blog/2026-05-13-no-token-left-behind)
- **Polar** (May 2026): any-harness async RL via proxy — [arXiv 2605.24220](https://arxiv.org/abs/2605.24220)
- **MiniMax-M2 series paper** (May 2026, covers M2–M2.7; M2 is 229.9B total / 9.8B active) — [arXiv 2605.26494](https://arxiv.org/html/2605.26494)
- **HF TITO guide** (May 2026) — [HF blog](https://huggingface.co/blog/huggingface/tito)
- **Agent Lightning v1.0** (Aug 2026): harnessed agentic RL — [arXiv 2608.17528](https://arxiv.org/abs/2608.17528)
- **Miles v0.1** (Sep 2026; slime-derived, RadixArk) — [arXiv 2609.08368](https://arxiv.org/pdf/2609.08368) (not read)
- **MiniMax Forge V2.0 / AFlow** (2026-12-04, M4): 3T, 1M context, 10k accelerators, bitwise alignment, semi-async — [MiniMax blog](https://www.minimax.io/blog/forge-v2)
- **Cognition SWE-1.6 preview / SWE-1.7**: two orders of magnitude more compute, cross-continent delta streaming — [SWE-1.6](https://cognition.ai/blog/swe-1-6-preview); [SWE-1.7](https://cognition.com/blog/swe-1-7?lid=WvgjND86B2GOSvLv)

### Inferences
- The center of gravity of agentic-RL infra disclosure has shifted from open frameworks (2025) to frontier product labs (Cursor, MiniMax, Cognition) in 2026. Their reports are more detailed on sandbox platforms, weight distribution and numerics alignment than most academic frameworks.
- Chinese labs (Zhipu, MiniMax, Moonshot, Alibaba) publish the most system detail among model labs. DeepSeek and Qwen mostly disclose environment synthesis and counts rather than rollout architecture.

### Gaps
- **Kimi K2-Thinking / K2.5 / later Kimi agent RL** infra reports were not located in this pass.
- **GLM-4.5 / 4.6** reports, **MiniMax-M1**, **Qwen3 / Qwen3.5** tech reports (agent RL sections) and **DeepSeek V3.2** rollout system details were not read in full.
- Anthropic, OpenAI and Google DeepMind agent-RL infra: no primary public sources were found or searched in this pass.
- Chinese-language sources (Zhihu/WeChat) were not searched because of the tool-call budget. The Kimi on Alibaba Cloud case study ([Alibaba Cloud](https://www.alibabacloud.com/blog/602942)) is the only Chinese-ecosystem infra source beyond the lab papers, and it is vendor marketing.
