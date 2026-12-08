# Agent 沙箱与代码执行运行时基础设施 (Sandbox & Code-Execution Runtime Infra for AI Agents), 2025 – Dec 2026

> Scope: isolation tech, startup latency, snapshot/fork, density, statefulness, egress/credential control, vendor + OSS landscape, security. Research date: 2026-12-08.
> Labels: **[VC]** = vendor-claimed (vendor marketing or vendor-run benchmark, not independently verified). **[3P]** = third-party or competitor comparison, which may be biased. **[OLD]** = from before 2025, or a long-standing spec.

---

## Q1. Isolation technologies and their trade-offs (Firecracker / Cloud Hypervisor microVMs, gVisor, Kata, Wasm, V8 isolates, containers + seccomp/landlock)

### Takeaway
By late 2026 the market has settled into four tiers:
1. **Hardware-virtualized microVMs** (Firecracker, Cloud Hypervisor via Kata, Hyper-V, custom KVM). This is the default for multi-tenant untrusted agent code. Used by E2B, Vercel, AWS AgentCore and Lambda MicroVMs, Fly Sprites, Runloop, Blaxel and Northflank.
2. **gVisor user-space kernels.** Used by Modal (the default, and required for GPU) and GKE Agent Sandbox. gVisor allows checkpoint/restore and GPU access, but it is weaker than a VM.
3. **Language-level isolates** (V8 isolates, Wasm). Startup is milliseconds and memory is a few MB, but there is no full OS.
4. **OS-level sandboxes on a shared kernel** (bubblewrap + seccomp, Seatbelt, Landlock, Windows MXC/AppContainer). These are used by local coding-agent harnesses such as Claude Code and Codex, where the goal is to constrain the user's own machine rather than to provide multi-tenancy.

Security guidance (NVIDIA AI Red Team) ranks shared-kernel sandboxes below microVMs/Kata/full VMs, and puts gVisor as "a weaker intermediate option".

### Cited Findings
**Firecracker (microVM) — baseline numbers [OLD spec, still current]**
- The spec targets ≤125 ms from the InstanceStart API call to guest `/sbin/init` with a minimal kernel and rootfs. VMM memory overhead is ≤5 MiB for a 1 vCPU / 128 MiB VM. The VMM starts within 8 CPU-ms (wall-clock about 12 ms, range 6–60 ms). Guest CPU runs at >95% of bare metal. Virtualization adds about 0.06 ms network latency (test pending). Measured on M5D.metal / M6G.metal — [Firecracker SPECIFICATION.md](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md)
- A third-party write-up quotes upstream Firecracker figures: about 125 ms boot, <5 MiB overhead per VM, and up to 150 microVMs per second per host. These are Firecracker numbers, not measurements of the AWS Lambda MicroVMs product — [AWS Builder Center article on Lambda MicroVMs](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product)
- Marc Brooker (AWS) wrote in 2025 that booting from scratch takes "a couple hundred milliseconds, probably", and that snapshot restore is "orders of magnitude faster". Cloned microVMs share unchanged memory pages, "significantly reducing memory demand". Firecracker can grow and shrink VM CPU and memory in place, which made per-session microVMs economical for AgentCore Runtime — [brooker.co.za 2025-09-18](https://brooker.co.za/blog/2025/09/18/firecracker)
- An older Brooker post (2022, about Lambda SnapStart) says restore can take as little as about 4 ms, or about 10 ms for a decent-sized Linux system [OLD]. Firecracker's own docs flag snapshot caveats when many VMs resume from one snapshot: entropy, replayable randomness, and unique state that must be regenerated, which the VM generation ID handles — [Brooker SnapStart 2022](https://brooker.co.za/blog/2022/11/29/snapstart/); [Firecracker snapshot-support.md](https://github.com/firecracker-microvm/firecracker/blob/master/docs/snapshotting/snapshot-support.md)
- Lambda MicroVMs isolate each session with KVM hardware virtualization, Firecracker's jailer, seccomp filtering, and a per-VM guest kernel: "no shared kernel" — [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product)

**gVisor**
- Modal offers both "VM sandboxes and gVisor sandboxes". gVisor intercepts syscalls in user space, and GPU sandboxes run on gVisor [VC] — [Modal RL rollouts page](https://modal.com/resources/best-sandboxes-parallel-rl-rollouts)
- Modal recommends memory snapshots with `runtime="vm"` — [Modal VM memory snapshots docs](https://modal.com/docs/guide/vm-memory-snapshots)
- GKE Agent Sandbox is "primarily intended for gVisor". Kata is an OSS addition outside Google support and SLAs — [GKE Agent Sandbox concepts](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/machine-learning/agent-sandbox)
- GKE Pod Snapshots (memory + rootfs checkpoint) work only for pods in GKE Sandbox (gVisor), not microVMs. The gVisor checkpoint captures open FDs, threads, CPU registers, memory, the container rootfs, EmptyDir and tmpfs, and also GPU memory — [GKE Pod snapshots concepts](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/pod-snapshots); [InfoQ 2026-09-27](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)
- NVIDIA AI Red Team says shared-kernel sandboxes (Seatbelt, AppContainer, Bubblewrap, Docker) expose the host kernel. It recommends microVMs, Kata or full VMs, and calls gVisor "a weaker intermediate option" — [NVIDIA practical sandboxing guidance](https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk)

**Kata Containers / Cloud Hypervisor**
- kubernetes-sigs/agent-sandbox hands low-level isolation to "Sandbox Runtimes (like gVisor or Kata Containers)" via `RuntimeClass` — [agent-sandbox GitHub](https://github.com/kubernetes-sigs/agent-sandbox)
- Northflank uses Kata + Cloud Hypervisor as its primary microVM isolation and gVisor for GPU [3P] — [Upstash 15-provider comparison, Sep/Nov 2026](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)
- Tensorlake uses Firecracker / Cloud Hypervisor [3P] — [Upstash comparison](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)

**Hyper-V**
- Azure Container Apps dynamic sessions: each code-interpreter session is "fully isolated by a Hyper-V boundary" and designed for untrusted code — [Azure dynamic sessions overview](https://learn.microsoft.com/azure/container-apps/sessions); [Azure code interpreter sessions](https://learn.microsoft.com/azure/container-apps/sessions-code-interpreter)

**V8 isolates (Cloudflare Dynamic Workers)**
- Dynamic Workers run agent code in V8 isolates, not Linux containers. Open beta since 2026-03-24 — [Cloudflare changelog](https://developers.cloudflare.com/changelog/post/2026-03-24-dynamic-workers-open-beta); [Cloudflare blog: Dynamic Workers](https://blog.cloudflare.com/dynamic-workers)
- Isolates "start in a few milliseconds and use a few megabytes of memory", described as about 100x faster boot and 10–100x more memory-efficient than containers [VC, relayed by InfoQ] — [InfoQ 2026-04](https://infoq.com/news/2026/04/cloudflare-dynamic-workers-beta)
- Caveat: isolates "are not full computers" — [VentureBeat](https://venturebeat.com/infrastructure/cloudflares-new-dynamic-workers-ditch-containers-to-run-ai-agent-code-100x)
- In Cloudflare's Claude Managed Agents integration, a Dynamic Worker starts in milliseconds and is cheaper than a container session, but has no Linux shell or processes. Containers back the microVM sandboxes — [Cloudflare docs: Claude Managed Agents tutorial](https://developers.cloudflare.com/sandbox/tutorials/claude-managed-agents/index.md)

**WebAssembly**
- NVIDIA suggests running LLM-generated Python in the browser via Pyodide (CPython compiled to Wasm), so it inherits the browser sandbox. NVIDIA frames this as lighter than Firecracker, which it calls "resource and engineering intensive" — [NVIDIA: Sandboxing agentic AI workflows with WebAssembly](https://developer.nvidia.com/blog/sandboxing-agentic-ai-workflows-with-webassembly/)
- LangChain (June 2026) runs an interpreter inside a Wasm sandbox (QuickJS-in-Wasm) to get a hard boundary without leaving the process — [LangChain: running untrusted agent code without a sandbox](https://langchain.com/blog/running-untrusted-agent-code-without-a-sandbox)
- Wasmtime/Wasmer/WasmEdge/Spin overview. Its "cannot escape" framing is marketing [3P/VC] — [morphllm WebAssembly sandbox guide](https://www.morphllm.com/webassembly-sandbox)

**OS-level sandboxes (local harnesses)**
- Anthropic `sandbox-runtime` (srt) uses `sandbox-exec` with dynamically generated Seatbelt profiles on macOS, and bubblewrap with network-namespace isolation on Linux. HTTP(S) goes through an HTTP proxy and other TCP through a SOCKS5 proxy. It is a research preview — [anthropic-experimental/sandbox-runtime](https://github.com/anthropic-experimental/sandbox-runtime); [Claude Code sandboxing docs](https://code.claude.com/docs/en/sandboxing)
- Codex uses each OS's built-in sandbox to "constrain commands running in the user's existing environment" rather than VMs or containers:
  - macOS: Seatbelt with a `(deny default)` SBPL profile.
  - Linux: bubblewrap mount namespace, seccomp-bpf (compiled with the seccompiler crate) and `no_new_privs`. Blocks `connect`/`bind` when networking is off.
  - Windows: moving to Microsoft MXC (Microsoft eXecution Container).
  - The 2026-11-18 post does not mention Landlock — [OpenAI: Inside the Codex sandbox](https://openai.com/index/inside-the-codex-sandbox/)
- In November 2025, Codex CLI on Linux used Landlock for the filesystem and seccomp for network. Landlock is now a legacy fallback (`features.use_legacy_landlock`) behind bubblewrap — [Simon Willison 2025-11-09](https://simonwillison.net/2025/Nov/9/codex-sandbox-investigation/); [OpenAI Codex sandboxing docs](https://developers.openai.com/codex/concepts/sandboxing)

**Containers as default**
- Daytona: container sandboxes share the host kernel. VM sandboxes have their own kernel, and the hardware boundary enables pause/resume, fork and hot snapshots — [Daytona isolation docs](https://www.daytona.io/docs/en/isolation)
- Daytona defaults to containers, with VM classes for Linux, Windows and macOS. Upstash Box is container-only. Beam runs gVisor + runc, with microVM opt-in [3P] — [Upstash comparison](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)
- Runloop: each devbox is a microVM with a container layer inside, giving "two layers of isolation" [VC] — [Runloop sandboxes](https://runloop.ai/product/sandboxes)

### Inferences
- **"Container inside microVM" is the dominant multi-tenant pattern.** Vercel ("isolated container inside a Firecracker microVM"), Runloop and Cloudflare all do it. Users keep OCI-image ergonomics while the VM provides the boundary.
- **gVisor survives where checkpoint/restore or GPU passthrough matters more than the strongest boundary.** Examples are Modal GPU sandboxes and GKE Pod Snapshots. VMs win on boundary strength and memory-page sharing across clones.
- **Isolates and Wasm are a separate niche.** They suit "code mode" or tool-composition snippets (JS/TS, limited Python) where millisecond startup and MB-scale memory matter. They do not replace full Linux sandboxes for coding agents that need `apt`, `git`, compilers or browsers.
- **Local harness sandboxes have a different job.** They confine an agent on the developer's machine and are not multi-tenant isolation. Their weak points are the shared kernel and files written now but executed later by trusted host tools (see Q5).

### Gaps
- No independent 2025–26 benchmark directly compared gVisor, Kata and Firecracker on syscall-heavy agent workloads (e.g., `npm install`, compilers). Overhead claims come from vendors.
- Microsoft MXC internals (Windows Codex sandbox) beyond OpenAI's description were not researched.
- No Cloudflare primary source confirms that Cloudflare Containers run on Firecracker. Upstash says "Firecracker microVM (container inside)" [3P]. Cloudflare's own blog only says it "restores a prepared virtual machine" ([Cloudflare blog](https://blog.cloudflare.com/faster-agent-sandboxes/)). Anthropic's partner page describes Cloudflare as "microVMs and isolates" ([Claude Managed Agents updates](https://claude.com/resources/articles/claude-managed-agents-updates)).

---

## Q2. Vendor and open-source landscape and architectures

### Takeaway
The landscape splits into:
- **(a) Pure-play sandbox APIs:** E2B, Daytona, Modal, Morph, Blaxel, Runloop (reported to be winding down), Tensorlake, Beam, Freestyle, Upstash Box, Namespace and Koyeb.
- **(b) Edge and serverless platforms that added sandboxes:** Cloudflare Sandbox/Containers (GA 2026-04-13), Vercel Sandbox (GA 2026-01-30, Firecracker/"Hive"), Fly.io Sprites (Jan 2026, persistent and checkpointable).
- **(c) Hyperscalers:**
  - AWS: AgentCore Runtime (one microVM per session, up to 8 h), AgentCore Runtime *Instances* (EC2 in the customer account, up to 14 days, GPUs), Lambda MicroVMs (GA 2026-06-22).
  - Google: GKE Agent Sandbox plus Pod Snapshots (GA May 2026).
  - Azure: Container Apps dynamic sessions (Hyper-V, still preview).
- **(d) OSS control planes:** kubernetes-sigs/agent-sandbox (SIG Apps, v1.0.x).
- **(e) Model-vendor-hosted execution:**
  - OpenAI: Responses API hosted shell containers with a sidecar egress proxy, plus the Codex local sandbox.
  - Anthropic: Claude Managed Agents with its "brain/hands" split, and self-hosted sandboxes on Cloudflare, Daytona, Modal or Vercel (public beta, May 2026).
- **(f) Browser sandboxes:** Browserbase, Steel.

### Cited Findings
**kubernetes-sigs/agent-sandbox (OSS)**
- CRDs:
  - `Sandbox`: a single stateful pod with stable identity and persistent storage.
  - `SandboxTemplate`.
  - `SandboxClaim`: a sandbox from a warm pool, hiding the configuration.
  - `SandboxWarmPool`: pre-warmed sandboxes.
- The controller manages creation, scheduled deletion, pausing and resuming.
- "Deep hibernation" (state saved to persistent storage) and auto-resume on network connection are listed as *desired*, not shipped.
- An optional Sandbox Router (HTTP reverse proxy) handles traffic where port-forwarding is unavailable (Kata/gVisor).
- Python SDK `k8s-agent-sandbox`, plus a Go client. Install examples pin v1.0.2. About 4.9k stars. Requires K8s 1.25+ (1.29+ recommended).
- Source — [kubernetes-sigs/agent-sandbox](https://github.com/kubernetes-sigs/agent-sandbox)
- Kubernetes blog post by Janet Kuo and Justin Santa Barbara, 2026-03-20. The project sits under SIG Apps — [Kubernetes blog](https://kubernetes.io/blog/2026/03/20/running-agents-on-kubernetes-with-agent-sandbox)
- Warm pool: a pod "can be assigned in milliseconds rather than waiting for a cold start" — [agent-sandbox overview docs](https://agent-sandbox.sigs.k8s.io/docs/getting_started/overview/)
- Docs describe a `PodSnapshotSandboxClient` to freeze and resume gVisor sandboxes on GKE — [agent-sandbox snapshots docs](https://agent-sandbox.sigs.k8s.io/docs/sandbox/snapshots/)

**Google GKE**
- GKE Agent Sandbox and Pod Snapshots reached GA in May 2026 on GKE ≥1.35.3-gke.1234000. Agent Sandbox uses Pod Snapshots to *suspend idle agents instead of keeping compute warm* — [InfoQ 2026-09-27](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)
- Snapshots go to a GCS bucket via `PodSnapshotStorageConfig`. `PodSnapshotPolicy` handles the trigger and retention — [InfoQ](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)
- Agent Sandbox has no extra charge on GKE — [GKE Agent Sandbox concepts](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/machine-learning/agent-sandbox)
- Conflict: Google's launch blog said Pod Snapshots was in "limited preview", while InfoQ reports GA in May 2026 — [Google Cloud blog](https://cloud.google.com/blog/products/containers-kubernetes/agentic-ai-on-kubernetes-and-gke/) vs. [InfoQ](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)
- Pod snapshots do not support E2 machine types (N2 is recommended) — [GKE: agent sandbox with Pod snapshots](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/agent-sandbox-pod-snapshots)
- "Agent Substrate" is a related OSS project for higher-density suspend/resume. Its repo says it is not production-ready — [InfoQ](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)

**AWS**
- **AgentCore Runtime (microVM type)**
  - Each session gets "its own dedicated microVM with isolated compute, memory, and filesystem resources".
  - `maxLifetime` is 8 h (28,800 s) by default and at most. The idle timeout defaults to 900 s.
  - Session state is ephemeral. AgentCore Memory is used for durability.
  - Sources — [AgentCore runtime sessions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html); [lifecycle settings](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html)
  - The microVM is destroyed at session end — [Brooker 2025](https://brooker.co.za/blog/2025/09/18/firecracker)
- **AgentCore Code Interpreter**
  - Each tool session runs in a dedicated microVM. Timeout is configurable up to 8 h — [Code Interpreter session characteristics](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-session-characteristics.html)
- **AgentCore Runtime "Instances" compute type**
  - Runs on EC2 managed instances in the customer's account. Sessions last up to 14 days (vs 8 h for microVMs).
  - Supports GPU families g4dn/g5/g6/g6e/g7/g7e/inf2, with drivers provisioned for you, plus nested virtualization.
  - Multiple agents per session (1:N) share a filesystem.
  - EBS volumes persist across session stops and are re-attached on the next invoke with the same `runtimeSessionId`. VPC-only networking. Customers use their own Savings Plans and ODCRs.
  - The microVM type is arm64 Linux containers. Instances support x86_64 and arm64.
  - Source — [AgentCore Runtime Instances docs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)
- **Lambda MicroVMs** (GA 2026-06-22, per a third-party write-up)
  - A separate Lambda resource type. You build a Dockerfile image; Lambda snapshots running memory + disk as a "MicroVM Image" and launches via `run-microvm`.
  - Each session gets a dedicated HTTPS endpoint (HTTP/2, gRPC, WebSockets). Idle sessions are suspended and resumed "with all state intact".
  - Limits: up to 16 vCPU / 32 GB RAM / 32 GB disk, 8 h total runtime. ARM64/Graviton only, no GPU. Five regions.
  - Customer owns authentication, secrets injection, network policy and cleanup.
  - Source — [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product); official announcement title only: [AWS News Blog](https://aws.amazon.com/blogs/aws/run-isolated-sandboxes-with-full-lifecycle-control-aws-lambda-introduces-microvms/)

**Azure**
- Container Apps dynamic sessions keep a pool of "ready but unallocated sessions" for subsecond allocation. Session types are PythonLTS, NodeLTS, Shell and CustomContainer. `--max-sessions` is at most 600. Still preview. Egress, if enabled, lets code reach the internet — [Azure session pools](https://learn.microsoft.com/azure/container-apps/session-pool); [Azure dynamic sessions overview](https://learn.microsoft.com/azure/container-apps/sessions)

**Cloudflare**
- Sandboxes and Containers went GA on 2026-04-13 (Agents Week); Sandbox first launched June 2025 — [Cloudflare changelog](https://developers.cloudflare.com/changelog/post/2026-04-13-containers-sandbox-ga/); [Cloudflare blog: Sandbox GA](https://blog.cloudflare.com/sandbox-ga)
- A Sandbox is "a persistent, isolated environment powered by Cloudflare Containers". It sleeps when idle and is addressed by ID through a Durable Object, reachable "from anywhere in the world" — [Sandbox GA blog](https://blog.cloudflare.com/sandbox-ga)
- Features:
  - PTY over WebSocket (xterm.js-compatible, output replay on reconnect).
  - Persistent code interpreters (Python/JS/TS, Jupyter-like state).
  - `sandbox.watch()` (inotify over SSE).
  - `exposePort` preview URLs.
  - SDK 0.8.9.
  - Source — [Sandbox GA blog](https://blog.cloudflare.com/sandbox-ga)
- Containers runtime rebuilt (2026-09-30):
  - New `durable_object` scheduling policy that prefers same-machine, then same-location capacity.
  - Restores "a prepared virtual machine" instead of booting.
  - Pre-distributes the `cloudflare/debian-trixie` base image.
  - The legacy `Container`/`Sandbox` classes freeze after 2026-12-31.
  - Source — [Cloudflare: Containers rebuilt to scale agent sandboxes](https://blog.cloudflare.com/faster-agent-sandboxes/)

**Vercel Sandbox**
- GA 2026-01-30, with the CLI and SDK open-sourced — [Vercel GA blog](https://vercel.com/blog/vercel-sandbox-is-now-generally-available); [@IT (JP)](https://atmarkit.itmedia.co.jp/ait/spv/2603/10/news049.html)
- "Each sandbox is an isolated container inside a Firecracker microVM." It shares infrastructure with Hive, Vercel's builds product, on metal instances with NVMe ("several terabytes of fast local storage") — [Vercel: optimizing sandbox snapshots, 2026-04-02](https://vercel.com/blog/optimizing-vercel-sandbox-snapshots)
- Sandboxes are persistent by default. A stopped sandbox's filesystem is snapshotted and restored on resume — [Vercel snapshot docs](https://vercel.com/docs/vercel-sandbox/concepts/snapshots)

**Fly.io Sprites** (launched Jan 2026)
- "Stateful sandbox environments with checkpoint & restore" — [Simon Willison 2026-01-09](https://simonwillison.net/2026/Jan/9/sprites-dev/)
- Durable, with "100GB capacity to start". Created in about 1–2 s. Restoring a checkpoint takes "about one second".
- Idle Sprites stop metering. "An entirely new storage stack" (no details). Each Sprite has an HTTPS URL via Anycast. "No Dockerfiles."
- Source — [Fly.io: Code And Let Live](https://fly.io/blog/code-and-let-live/)
- Checkpoints are auto-versioned v0, v1, …; restore rolls the filesystem back in place and checkpoints do not expire [VC] — [Fly checkpoint-restore](https://fly.io/sprites/checkpoint-restore/)
- Thoughtworks Radar lists Sprites as a persistent alternative to ephemeral sandboxes — [Thoughtworks Radar](https://www.thoughtworks.com/radar/platforms/sprites)
- Upstash lists Sprites as Firecracker with disk-only checkpoints, no fork, and 100–500 ms warm wake [3P] — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)

**Modal Sandboxes**
- VM or gVisor runtimes. Filesystem, directory and memory snapshots (memory snapshots alpha). GPU sandboxes on gVisor. Per-second billing on max(requested, actual), with burst above requests [VC] — [Modal RL page](https://modal.com/resources/best-sandboxes-parallel-rl-rollouts)
- Memory-snapshot limitations:
  - Snapshotting terminates the sandbox, and restore creates "an exact clone".
  - Snapshots expire after 7 days. Open TCP connections are closed.
  - No GPUs. No snapshot while an exec is running.
  - Restore only on the same instance type. A snapshot-enabled sandbox cannot pin its region.
  - Source — [Modal VM memory snapshots](https://modal.com/docs/guide/vm-memory-snapshots)
- The Abundant case study (2026-11-19) runs over 2M sandboxes per month. Its rollout loop is launch → attempt → verify → report, with an in-sandbox heartbeat every 30 s. The control plane retries 3 times before killing a quiet sandbox. It took about 2 weeks to build — [Modal blog: Abundant](https://modal.com/blog/abundant-efficient-rollout-architecture-with-modal-sandboxes)

**E2B**
- Firecracker microVMs. Persistence covers disk, memory and processes. Memory + disk snapshots and `fork()`. Max session 1 h on Hobby and 24 h on Pro [3P] — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)
- More than 100,000 teams have run a sandbox. "94 of the Fortune 100 have signed up." Sandbox starts passed 1B in June 2026 and 2B in October 2026. Customers include Manus ("virtual computers for agents"), Hugging Face (Open R1), LM Arena, Genspark and Lindy [VC] — [E2B customers](https://e2b.dev/customers)
- Paper Instruments runs RL rollouts with one E2B sandbox per trajectory — [E2B blog: Paper Instruments](https://e2b.dev/blog/paperinstruments)

**Daytona**
- Containers by default; VM sandboxes for pause/resume, fork and hot snapshots. Sandbox-to-sandbox networking is off unless sandboxes are explicitly linked — [Daytona isolation docs](https://www.daytona.io/docs/en/isolation)
- Sub-90 ms creation claimed [VC] — [Daytona architecture (Mintlify mirror)](https://www.mintlify.com/daytonaio/daytona/concepts/architecture)

**Morph Cloud (Infinibranch)**
- "Snapshot, branch, and restore entire computational environments in under 250ms", "unlimited parallel branches", and "near-zero overhead". The tutorial shows running processes preserved across snapshot → new instance [VC] — [Morph Cloud developers docs](https://cloud.morph.so/docs/developers)
- Branching launches N instances from the latest snapshot. To branch live state, call `instance.snapshot()` first — [Morph branch docs](https://cloud.morph.so/docs/documentation/instances/branch)
- Independent measurement: 176 ms median resume/wake (n=38). This is a resume figure, not branch latency — [Agent37 comparison](https://www.agent37.com/compare/morph)
- AI Engineer World's Fair 2025 talk (Jesse Han) [2025] — [ai.engineer](https://ai.engineer/talks/the-infrastructure-for-the-singularity)

**Runloop, Blaxel, Northflank, and others**
- Runloop devboxes: microVM + container, suspend/resume, disk-only snapshots for branching [VC] — [Runloop](https://runloop.ai/product/sandboxes). Upstash says Runloop is "being wound down" [3P] — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)
- Blaxel "perpetual standby" snapshots filesystem + memory + processes, with resume from standby in about 25 ms [VC] — [Blaxel sandboxes](https://blaxel.ai/products/sandboxes); [Blaxel: keep sandboxes warm](https://blaxel.ai/blog/how-to-keep-sandbox-warm)
- Northflank: Kata + Cloud Hypervisor; volume-backed persistence only, so processes rebuild on resume [3P, Blaxel-authored] — [Northflank vs Blaxel](https://northflank.com/blog/northflank-vs-blaxel)
- Freestyle (KVM; fork a running VM; ~65 ms provision), Tensorlake (Firecracker/CH; clone), Beam (gVisor+runc; fs + memory snapshots; fork), Namespace, Koyeb [3P] — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)

**OpenAI hosted execution**
- Responses API hosted shell containers (2026-03-11 post):
  - The model proposes commands and the API runs them in "an isolated environment with a filesystem".
  - Skills are versioned folder bundles copied into the container.
  - Server-side compaction.
  - "We built hosted containers to use a sidecar egress proxy." All outbound traffic goes through "a centralized policy layer that enforces allowlists".
  - Domain-scoped secrets: the model and container "only see placeholders".
  - Source — [OpenAI: Equip Responses API with a computer environment](https://openai.com/index/equip-responses-api-computer-environment)
- Network policy layering: the org allowlist is set by an admin in the dashboard, and per-request `allowed_domains` can only narrow it. `domain_secrets` inject auth headers per domain — [OpenAI shell tool docs](https://developers.openai.com/api/docs/guides/tools-shell)
- Users have reported proxy failures, e.g., `curl: (7) Failed to connect to proxy port 8080` even with the domain allowlisted — [OpenAI community thread](https://community.openai.com/t/hosted-shell-container-cannot-clone-from-github-com-even-though-github-com-is-allowlisted-in-network_policy/1377854)

**Anthropic hosted execution**
- Claude Managed Agents (2026-04-08 engineering post):
  - Splits **session** (an append-only event log outside the harness), **harness** (a stateless "brain") and **sandbox** ("hands", exposed via `execute(name, input) → string` and `provision({resources})`).
  - The old design ran all three in one container, which made containers "pets". The new design makes sandboxes "cattle".
  - Containers are provisioned lazily only when a tool call needs one. Result: "p50 TTFT dropped roughly 60% and p95 dropped over 90%".
  - Source — [Anthropic Engineering: Managed Agents](https://anthropic.com/engineering/managed-agents)
- Self-hosted sandboxes (public beta, 2026-05-19):
  - The agent loop stays on Anthropic infrastructure; tool execution runs in your sandbox.
  - Providers: Cloudflare ("microVMs and isolates", zero-trust secrets injection, custom egress proxies), Daytona (pause/restore), Modal (CPU/GPU), Vercel (VM, firewall-based credential injection).
  - MCP tunnels use an outbound-only gateway (research preview).
  - Source — [Claude Managed Agents updates](https://claude.com/resources/articles/claude-managed-agents-updates)
- Shared responsibility: in self-hosted mode the customer's VPC and firewall set egress. "Without egress restrictions, a compromised tool execution can reach arbitrary external hosts" — [Claude Platform docs: self-hosted sandbox security](https://platform.claude.com/docs/en/managed-agents/self-hosted-sandboxes-security)
- Red Hat OpenShell integration for Claude self-hosted sandboxes (vendor perspective) — [Red Hat blog](https://redhat.com/en/blog/bringing-claude-self-hosted-sandboxes-to-openshell-on-red-hat-ai)

**Browser sandboxes**
- Browserbase is a managed Chromium-over-CDP layer (proxies, stealth, CAPTCHA, recordings, live human takeover). It launched "Browserbase Agents" on 2026-06-30 and integrates with Vercel Sandbox, with agent logic on Vercel and the browser hosted separately [VC/3P] — [Browserbase Agents changelog](https://browserbase.com/changelog/introducing-browserbase-agents); [Browserbase + Vercel Marketplace](https://www.browserbase.com/blog/browserbase-vercel-marketplace); [WorkOS AIE 2026 talk recap](https://workos.com/blog/paul-klein-browserbase-agent-stack-aie-2026)
- Steel is an OSS-first browser sandbox (self-host or cloud) with isolated sessions, stealth, CAPTCHA solving and session persistence [VC] — [steel-dev GitHub](https://github.com/steel-dev/); [Steel vs Browserbase (Steel-authored)](https://llms.steel.dev/articles/browserbase-vs-steel/)
- AWS AgentCore also has a managed Browser tool with its own session characteristics — [AgentCore browser session docs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-session-characteristics.html)

### Inferences
- **The model vendors converged on the same architecture.** Anthropic (Managed Agents, Claude Code on the web) and OpenAI (hosted shell, sidecar egress proxy) both keep the harness and credentials *outside* the sandbox and treat sandboxes as disposable, lazily provisioned "hands". Anthropic explicitly lets third-party sandbox vendors plug in as the "hands" layer.
- **Hyperscalers now cover both ends of the lifecycle.** Short-lived per-session microVMs: AgentCore, Lambda MicroVMs. Long-lived persistent hosts with GPUs: AgentCore Instances, up to 14 days. This mirrors the startup split between ephemeral (E2B, Modal) and persistent (Sprites, Daytona, Blaxel).
- **Kubernetes now has a standard control-plane abstraction** (Sandbox / Claim / WarmPool). On GKE it is paired with gVisor checkpoint/restore, which signals that DIY "sandbox-as-a-service on your own cluster" is a mainstream option.
- **The market is consolidating:** Runloop reportedly winding down, a Blaxel acquisition rumored (see Gaps), Daytona's core reportedly going closed. Vendor churn is a real risk for teams that build on a single provider's snapshot or fork API.

### Gaps
- E2B's internal architecture (orchestrator, snapshot storage format, per-host density) was not found in a 2025–26 primary source.
- Unverified claims found only in aggregated search, with no primary source:
  - "Blaxel acquired by Baseten on 2026-09-10".
  - "Daytona core development moved to a private codebase as of June 2026".
  - "Daytona: ~60 ms single sandbox, ~75 s for 50,000 concurrent (May 2026 interview)".
  - "LM Arena runs 600,000 E2B sandboxes a day" (not on E2B's customers page).
  - "Browserbase 36.9M unique sessions in March 2026".
- Default isolation of Anthropic-hosted Managed Agents containers and of OpenAI hosted containers (gVisor? VM?) is not publicly documented in the sources found.
- Google Vertex AI / Gemini code execution sandbox internals were not researched.
- Primary AWS blog bodies (Lambda MicroVMs announcement; "Scaling RL rollouts with Firecracker on Amazon EC2 metal") could not be fetched (page bodies truncated). Lambda MicroVMs details rely on an AWS Builder Center community article.

---

## Q3. Key infrastructure techniques: snapshot/restore, CoW fork, warm pools, checkpointing, persistent volumes, egress proxies, credential injection

### Takeaway
1. **Persistence is now a lifecycle, not a binary.** Most platforms run running → idle-suspend (no metering) → snapshot → resume or clone. The key distinctions are:
   - **Disk-only vs disk + memory + process snapshots.** Disk-only: Vercel, Fly, Runloop, Cloudflare (live memory is "planned"), Northflank. Full: E2B, Morph, Blaxel, Freestyle, Beam, Modal-alpha, GKE/gVisor, Daytona VMs.
   - **Restore-in-place vs fork-N-clones.**
2. **Warm pools of pre-booted, unassigned VMs or pods are universal.** Azure, k8s agent-sandbox, Cloudflare and GKE (300 alloc/s) all use them. Snapshot-restore increasingly replaces warm compute for idle agents (GKE, Lambda MicroVMs, Blaxel).
3. **For security, the dominant pattern is a proxy outside the sandbox that enforces a domain allowlist and injects credentials at the network layer.** OpenAI, Anthropic, Cloudflare, Vercel and Codex all do this, so the agent only ever sees placeholders or scoped tokens.

### Cited Findings
**Snapshot / restore and clone**
- Firecracker snapshot = VM memory + registers + device state written to a file; many VMs can be created from one file. Cloned VMs share unchanged memory pages — [Brooker 2025](https://brooker.co.za/blog/2025/09/18/firecracker); [Firecracker snapshot docs](https://github.com/firecracker-microvm/firecracker/blob/master/docs/snapshotting/snapshot-support.md)
- Lambda MicroVMs use the snapshot as the *image*: a "MicroVM Image" is a snapshot of running memory + disk taken after app init, which avoids seconds of initialization — [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product)
- Vercel snapshot pipeline:
  - The raw disk `.img` is compressed into a custom `.vhs` format (header + a frame per allocated region) and stored in S3. Snapshots are about 200 MB to a few GB.
  - Restore speedups: parallel S3 range GETs (2–5x), parallel decompression (2–4x), streaming download into decompress (~2x).
  - An LRU NVMe cache of decompressed images gives a 95% hit rate because customers reuse "base" snapshots.
  - Results: p75 restore went from >40 s to sub-second; p95 from 50 s to about 5 s.
  - Cache-affinity scheduling is considered but feared to cause thundering herds.
  - Source — [Vercel blog 2026-04-02](https://vercel.com/blog/optimizing-vercel-sandbox-snapshots)
  - Later: snapshot creation median <0.4 s (from 4.4 s); restore p50 250 ms (from 500 ms) [VC] — [Vercel changelog](https://vercel.com/changelog/vercel-sandbox-snapshot-creation-is-now-up-to-10x-faster)
- Cloudflare:
  - Containers snapshots via `snapshotContainer({name})` are stored in Durable Object storage. They are immutable and reusable, so many containers can start from one. The scheduler prefers hosts that already hold the image or snapshot — [Cloudflare 2026-09-30](https://blog.cloudflare.com/faster-agent-sandboxes/)
  - Sandbox snapshots go to R2 in the customer's account and capture disk, OS config, deps and modified files. An example forks one base sandbox into 4.
  - Clone + `npm install` takes about 30 s vs about 2 s to restore from backup. Live memory capture is "planned for future releases" — [Cloudflare Sandbox GA](https://blog.cloudflare.com/sandbox-ga)
- GKE Pod Snapshots:
  - Checkpoint/restore of gVisor pods, including GPU memory. On restore the gVisor kernel returns within a few seconds while application memory loads in the background.
  - Up to 89% startup reduction. A 70B model loads in 37 s; an 8B model in 15 s. Codeway's startup went from about 1 min to 8 s [VC via InfoQ].
  - Source — [InfoQ](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)
- Modal memory snapshots: restore = exact clone with processes still running. 7-day expiry, TCP closed, no GPU — [Modal docs](https://modal.com/docs/guide/vm-memory-snapshots)
- Morph Infinibranch: snapshot, branch and restore in <250 ms; unlimited parallel branches; aimed at agents that "explore thousands of parallel paths" [VC] — [Morph docs](https://cloud.morph.so/docs/developers)
- Fly Sprites: "first-class checkpoint and restore… like git, but for the whole system". Restore takes about 1 s — [Fly blog](https://fly.io/blog/code-and-let-live/)
- Daytona VM sandboxes support pause/resume, fork and hot snapshots — [Daytona isolation](https://www.daytona.io/docs/en/isolation)
- E2B `fork()`, Freestyle "fork a running VM", Beam fork, Tensorlake clone, Blaxel fork (private preview) [3P] — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)

**Warm pools and allocation**
- k8s `SandboxWarmPool` + `SandboxClaim` assign a pre-warmed pod "in milliseconds" — [agent-sandbox docs](https://agent-sandbox.sigs.k8s.io/docs/getting_started/overview/); [GitHub](https://github.com/kubernetes-sigs/agent-sandbox)
- On GKE the warm pool allocates up to 300 sandboxes per second per cluster, with 90% of allocations within 200 ms [VC via InfoQ] — [InfoQ](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks)
- Azure keeps a pool of "ready but unallocated sessions" for subsecond allocation — [Azure session pools](https://learn.microsoft.com/azure/container-apps/session-pool)
- Cloudflare restores "prepared, unassigned VMs", reuses network and filesystem setup, batches operations, and pre-distributes the base image "before requests arrive" — [Cloudflare blog](https://blog.cloudflare.com/faster-agent-sandboxes/)
- Anthropic Managed Agents go the other way: lazy provisioning (no sandbox until the first tool call) cut TTFT p50 by about 60% and p95 by over 90% — [Anthropic Engineering](https://anthropic.com/engineering/managed-agents)

**Idle suspend, checkpointing long-running agents, persistent volumes**
- AgentCore microVM: idle timeout 900 s by default, `maxLifetime` ≤8 h. State is ephemeral, so durable context goes to AgentCore Memory — [AgentCore lifecycle settings](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html); [runtime sessions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)
- A community re:Post article recommends monitoring `maxLifetime` so long-running agents checkpoint before the forced restart [3P] — [AWS re:Post](https://www.repost.aws/articles/ARr12gviwcQYStNRlawgMmTA/amazon-bedrock-agentcore-runtime-pre-monitor-maxlifetime-so-long-running-agents-checkpoint-before-the-restart-resume-cleanly-on-v2-and-after-deploys-and-plan-cold-starts-per-region)
- AgentCore Instances: at the 14-day maximum the EC2 instance is terminated but the EBS volumes are retained. Re-invoking with the same session ID re-attaches them on a possibly freshly patched instance — [AgentCore Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)
- Lambda MicroVMs suspend idle sessions and resume "with all state intact" — [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product)
- Cloudflare Sandbox: `sleepAfter="5m"` and `persistAcrossSessions={type:"disk"}` — [Cloudflare Sandbox GA](https://blog.cloudflare.com/sandbox-ga)
- Anthropic decouples durability from the sandbox entirely. The session event log lives outside harness and sandbox, so "nothing in the harness needs to survive a crash" — [Anthropic Engineering](https://anthropic.com/engineering/managed-agents)

**Egress proxies and credential injection**
- OpenAI hosted containers use a sidecar egress proxy and a central allowlist policy layer. Secrets are placeholder-substituted at egress for approved domains only — [OpenAI](https://openai.com/index/equip-responses-api-computer-environment); [OpenAI shell docs](https://developers.openai.com/api/docs/guides/tools-shell)
- Codex local `codex-network-proxy`:
  - HTTP + SOCKS5 listeners. Exact and wildcard domain rules, deny over allow.
  - Unmatched requests can be suspended pending approval. DNS resolves only *after* a request is allowed, so hostnames cannot leak.
  - On Linux, a relay outside the network namespace bridges a loopback listener to the proxy.
  - Warning: "broad wildcard rules or access to DNS services can still permit DNS-based exfiltration."
  - Source — [OpenAI: Inside the Codex sandbox](https://openai.com/index/inside-the-codex-sandbox/)
- Claude Code: network access goes "through a unix domain socket connected to a proxy server running outside the sandbox", which enforces domain rules and asks the user about new domains — [Anthropic: Claude Code sandboxing, 2025-10-20](https://www.anthropic.com/engineering/claude-code-sandboxing)
- Claude Code on the web keeps git credentials and signing keys outside the sandbox:
  - The in-sandbox git client authenticates to a proxy with a scoped credential.
  - The proxy validates the request (e.g., push only to the configured branch).
  - The proxy then attaches the real token — [Anthropic: Claude Code sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing)
- Managed Agents:
  - The git token is used only at sandbox initialization to clone and configure the remote.
  - MCP OAuth tokens live in a vault. A dedicated MCP proxy takes a session-bound token, fetches the credentials and calls the service.
  - The harness is "never made aware of any credentials".
  - Source — [Anthropic Engineering](https://anthropic.com/engineering/managed-agents)
- Cloudflare Sandbox "inject[s] credentials at the network layer using a programmable egress proxy", per host. The Durable Object can update the container's Outbound Request Handler at runtime to grant new credentials, enforce policy or log — [Cloudflare Sandbox GA](https://blog.cloudflare.com/sandbox-ga); [Cloudflare Containers rebuild](https://blog.cloudflare.com/faster-agent-sandboxes/)
- The Vercel Sandbox firewall injects credentials at the network boundary "so they never enter the sandbox" — [Claude Managed Agents updates](https://claude.com/resources/articles/claude-managed-agents-updates)

**Parallel exploration and RL rollouts**
- The Abundant architecture on Modal runs one sandbox per rollout with heartbeat and liveness reaping. CPU/memory bursting means teams request average rather than peak usage, which reduces throttling and OOMs — [Modal blog](https://modal.com/blog/abundant-efficient-rollout-architecture-with-modal-sandboxes)
- Paper Instruments gives each concurrent RL trajectory its own E2B sandbox and filesystem — [E2B blog](https://e2b.dev/blog/paperinstruments)
- Modal pitches memory snapshots for "running large-scale experiments with the same initial state" and "branching your Sandbox's state to test different code changes" — [Modal docs](https://modal.com/docs/guide/vm-memory-snapshots)

### Inferences
- **Fork/branch of *running* state (memory + processes) is the key differentiator for tree search and RL.** Restoring N clones from one memory snapshot avoids re-running environment setup per rollout. Only a subset of vendors (Morph, E2B, Freestyle, Beam, Blaxel, Daytona-VM, Modal-alpha) expose it. Disk-only snapshot vendors still need app re-init.
- **Snapshot storage and locality is now the bottleneck, not hypervisor boot.** Firecracker boots in ≤125 ms, but Vercel's p95 restore was 50 s until it fixed S3 download, decompression and caching. Cloudflare's scheduler prefers hosts holding the snapshot.
- **Credential handling has converged on a "placeholder in sandbox, real secret at the egress proxy" design.** It structurally removes the "prompt-inject the agent to `env | curl`" class of exfiltration. It does not stop exfiltration through *allowed* channels (see Q5).

### Gaps
- No public data was found on CoW memory dedup ratios or per-host density when cloning many VMs from one snapshot (e.g., KSM / shared page-cache) for any agent vendor.
- How E2B, Morph and Freestyle implement fork of a running VM (userfaultfd lazy memory, CoW disk layers, network identity re-assignment) was not documented in the sources found.
- No primary source covered how browser-sandbox vendors snapshot browser state (cookies/profile persistence vs full VM snapshot).

---

## Q4. Numbers: cold start, density, max concurrency, pricing

### Takeaway
- **Headline cold starts:**
  - Tens of ms for isolates and snapshot-resume (Blaxel ~25 ms [VC], Freestyle ~65 ms [3P], Daytona <90 ms [VC]).
  - ~150–250 ms for Firecracker-class microVMs (E2B ~150 ms, Morph <250 ms [VC]).
  - Sub-second to ~1 s for container platforms under burst (Cloudflare median 648 ms at 100 concurrent; Vercel restore p50 250 ms).
  - ~1–2 s for persistent VMs (Fly Sprites).
- **Concurrency claims reach 10^5–10^6** (Cloudflare 100k containers in 5.4 s; Modal 1M concurrent / >10k creations per second [VC]).
- **Pricing has converged around $0.04–0.14 per vCPU-hour plus ~$0.01–0.025 per GB-hour.** Most vendors now bill only *active* CPU (Cloudflare, Vercel) or max(requested, used) (Modal).

### Cited Findings
**Cold start / restore latency**

| Provider / tech | Number | Source / label |
|---|---|---|
| Firecracker spec | ≤125 ms to guest init; VMM ≤8 CPU-ms | [Spec](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md) [OLD spec] |
| Firecracker snapshot restore | ~4 ms (~10 ms full Linux) | [Brooker 2022](https://brooker.co.za/blog/2022/11/29/snapstart/) [OLD] |
| Cloudflare Containers (ComputeSDK Burst TTI, 100 concurrent, client-side) | Median 4.049 s → 648 ms; p95 5.839 s → 910 ms; p99 6.717 s → 1,129 ms | [Cloudflare 2026-09-30](https://blog.cloudflare.com/faster-agent-sandboxes/) [VC] |
| Cloudflare Sandbox (Upstash) | 1–3 s | [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026) [3P] |
| Cloudflare Dynamic Workers | "a few milliseconds" | [InfoQ](https://infoq.com/news/2026/04/cloudflare-dynamic-workers-beta) [VC] |
| Vercel snapshot restore | p50 500 → 250 ms; creation median 4.4 → <0.4 s | [Vercel changelog](https://vercel.com/changelog/vercel-sandbox-snapshot-creation-is-now-up-to-10x-faster) [VC] |
| Vercel snapshot restore (earlier fix) | p75 >40 s → sub-second; p95 50 s → ~5 s | [Vercel blog](https://vercel.com/blog/optimizing-vercel-sandbox-snapshots) [VC] |
| E2B | ~150 ms | [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026) [3P citing case study] |
| Daytona | <90 ms | [Daytona arch docs](https://www.mintlify.com/daytonaio/daytona/concepts/architecture) [VC] |
| Morph Infinibranch | <250 ms snapshot/branch/restore; 176 ms median resume (n=38, independent) | [Morph](https://cloud.morph.so/docs/developers) [VC]; [Agent37](https://www.agent37.com/compare/morph) |
| Blaxel | ~25 ms resume from standby | [Blaxel](https://blaxel.ai/products/sandboxes) [VC] |
| Freestyle | ~65 ms provision | [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026) [3P] |
| Fly Sprites | create 1–2 s; checkpoint restore ~1 s; warm wake 100–500 ms | [Fly blog](https://fly.io/blog/code-and-let-live/); [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026) |
| Modal | "sub-second" | [Modal](https://modal.com/resources/best-sandboxes-parallel-rl-rollouts) [VC] |
| Beam / Namespace / Koyeb | ~0.5 s / 0.8 s to agent connected / <250 ms | [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026) [3P] |
| Upstash Box (self-measured) | ~2.5 s create, ~0.4 s resume | [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026) |
| GKE warm pool | 300 alloc/s/cluster; 90% within 200 ms | [InfoQ](https://infoq.com/news/2026/09/gke-pod-snapshots-benchmarks) [VC] |
| Azure dynamic sessions | "subsecond allocation" | [Azure](https://learn.microsoft.com/azure/container-apps/session-pool) |

- Third-party roundups disagree widely. For example, Daytona is cited as "median warm 91 ms, p95 cold 1.9 s" in one and "27 ms optimized" in another, and Modal as "~400 ms warm / ~3 s cold" vs "sub-second". These numbers depend heavily on whether a warm pool or snapshot is used [3P] — [Spheron comparison](https://www.spheron.network/blog/ai-agent-code-execution-sandbox-e2b-daytona-firecracker/); [agentmarketcap 2026-04](https://agentmarketcap.ai/blog/2026/04/10/sandboxed-code-execution-ai-agents-e2b-modal-daytona)

**Density / per-host**
- Firecracker: ≤5 MiB VMM overhead per 1 vCPU / 128 MiB VM; up to 150 microVMs per second per host (upstream figure) — [Spec](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md); [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product)
- V8 isolates use "a few megabytes" each [VC] — [InfoQ](https://infoq.com/news/2026/04/cloudflare-dynamic-workers-beta)
- AWS Fargate moved from one EC2 VM per task to Firecracker microVMs on bare metal for density (historical context) [OLD] — [AWS Open Source blog](https://aws.amazon.com/blogs/opensource/firecracker-open-source-secure-fast-microvm-serverless)

**Max concurrency / scale claims**
- Cloudflare: "a single account started 100,000 Containers in 5.387 seconds across six locations", and "hundreds of thousands of containers in seconds" in a preliminary burst test [VC] — [Cloudflare](https://blog.cloudflare.com/faster-agent-sandboxes/)
- Cloudflare Sandbox standard-plan concurrency: 15,000 `lite`, 6,000 `basic`, >1,000 larger instances; higher on request — [Cloudflare Sandbox GA](https://blog.cloudflare.com/sandbox-ga)
- Modal: "up to 1M concurrent sandboxes"; demonstrated 1M+ created in under a minute at >10,000 creations per second on its "V2 Sandbox architecture"; 3B sandboxes run as of October 2026; >10,000 teams [VC] — [Modal](https://modal.com/resources/best-sandboxes-parallel-rl-rollouts)
- E2B: >1B starts by June 2026 and >2B by October 2026 [VC] — [E2B customers](https://e2b.dev/customers)
  - Concurrency tiers per a competitor: Hobby 20, Pro 100, with 600 / 1,100 available as add-ons (+$500 / +$1,000 per month); Enterprise "tens of thousands" [3P] — [Beam: E2B vs Beam](https://www.beam.cloud/blog/e2b-vs-beam-rl-environments)
- Abundant on Modal: >2M sandboxes per month; >75,000 rollouts — [Modal blog](https://modal.com/blog/abundant-efficient-rollout-architecture-with-modal-sandboxes)
- Azure dynamic sessions: max 600 concurrently allocated sessions per pool — [Azure](https://learn.microsoft.com/azure/container-apps/session-pool)

**Session-length limits**
- AgentCore microVM: 8 h. AgentCore Instances: 14 days. Lambda MicroVMs: 8 h. E2B: 1 h (Hobby) / 24 h (Pro). Vercel: 45 min (Hobby) / 24 h (Pro). Modal: 24 h. Cloudflare: until idle (max timeout 6 h) [3P for the last four] — [AgentCore Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html); [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product); [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)

**Pricing (per Upstash, checked Nov 2026 [3P]; units differ)** — [Upstash](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)
- E2B and Daytona: $0.0504/vCPU-h + $0.0162/GiB-h
- Vercel: $0.128/*active* vCPU-h + $0.0212/GB-h
- Modal: ~$0.142 per physical core-h (= 2 vCPU) + ~$0.024/GiB-h
- Cloudflare: $0.072/vCPU-h + $0.009/GiB-h
- Fly Sprites: $0.0385/CPU-h + $0.021875/GB-h
- Northflank: $0.01667/vCPU-h + $0.00833/GB-h
- Freestyle: $0.04032/vCPU-h + $0.0129/GiB-h
- Blaxel: $0.0414/GB-h (no vCPU line item)
- Tensorlake Pro: $0.042/core-h
- Beam: $0.05 Performance / $0.011 Shared / $0.0063 Spot
- Runloop: $0.108/CPU-h + $0.0252/GB-h

**Billing-model notes**
- Cloudflare Sandbox charges "only… for actively used CPU cycles", so idle time waiting on the LLM is not billed (changelog 2025-11-21) — [Cloudflare Sandbox GA](https://blog.cloudflare.com/sandbox-ga)
- Modal bills per second on max(requested, actual) with bursting — [Modal](https://modal.com/resources/best-sandboxes-parallel-rl-rollouts)
- AgentCore microVM is consumption-based. AgentCore Instances run on EC2 billed to the customer account (Savings Plans and ODCRs apply) — [AgentCore Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)
- Lambda MicroVMs: baseline compute while running, plus active duration above baseline; no dollar figures in the source — [AWS Builder Center](https://builder.aws.com/content/32UgWHH0glOmtSkkAFjjoLu9Jfj/aws-lambda-microvms-aws-turned-its-best-kept-infrastructure-secret-into-a-product)
- GKE Agent Sandbox has no extra charge — [GKE docs](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/machine-learning/agent-sandbox)
- Idle Fly Sprites "stop metering automatically" — [Fly blog](https://fly.io/blog/code-and-let-live/)
- RL cost anecdote: AE Studio's theorem-proving RL run cost about $122 on Modal vs an estimated $180–480 elsewhere (AE Studio's own estimate) [VC] — [Modal](https://modal.com/resources/best-sandboxes-parallel-rl-rollouts)

### Inferences
- **Active-CPU billing plus suspend-on-idle is the economic answer to agent workloads that mostly wait on LLM inference.** The competitive axis has shifted from boot latency, already sub-second everywhere, to idle cost and state retention.
- **Headline concurrency numbers are burst-creation benchmarks run by the vendors.** They say little about steady-state per-host density or tail latency under realistic images, so treat them as upper bounds.

### Gaps
- No vendor published sandboxes-per-host density for production agent fleets.
- No public number was found for frontier labs' concurrent RL sandboxes (e.g., OpenAI, Anthropic, Google internal). The AWS "Scaling RL rollouts with Firecracker on EC2 metal" post likely has per-host numbers, but its body could not be fetched.
- AgentCore and Code Interpreter per-vCPU-second prices and Anthropic or OpenAI container-hour prices were not retrieved in this pass.

---

## Q5. Security: prompt-injection → escape / exfiltration threat models, and how harnesses combine OS sandboxing with network policy

### Takeaway
The consensus threat model (NVIDIA, Anthropic, OpenAI) is **indirect prompt injection**: malicious instructions in repos, PRs, git history, config files or MCP responses steer an agent that runs with the user's privileges.

Mitigations need both:
- **(1) Filesystem confinement:** no writes outside the workspace and no writes to agent config, hooks or MCP config.
- **(2) Network egress control:** proxy-enforced allowlist, DNS restriction, credentials injected outside the sandbox.

Anthropic states explicitly that each half covers the other's failure mode.

2026 incident research showed the weak point is files the agent may legally write that a trusted host tool later executes (hooks, `.vscode` tasks, git fsmonitor, virtualenv interpreters, the Docker socket), plus allowlists that match command names rather than arguments.

### Cited Findings
**Threat model and controls**
- "The primary threat to these tools is that of indirect prompt injection." Vectors include repos, PRs, git histories, agent config files and MCP responses — [NVIDIA AI Red Team guidance](https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk)
- NVIDIA *mandatory* controls:
  - (a) Network egress control, which prevents exfiltration and remote shells.
  - (b) No writes outside the workspace.
  - (c) No writes to agent config files (hooks, skills, local MCP config, CLAUDE.md, .cursorrules).
- NVIDIA *recommended* controls:
  - Read restrictions.
  - Sandbox *everything*, including hooks and MCP startup, which "often run outside of a sandbox".
  - Virtualization over shared-kernel sandboxes.
  - Per-action approval ("Allow-once / run-many is not an adequate control").
  - Short-lived, task-scoped secrets via a broker.
  - Restrict DNS to trusted resolvers.
  - Ephemeral sandboxes or periodic rebuilds.
  - Source — [NVIDIA](https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk)
- Anthropic: "Without network isolation, a compromised agent could exfiltrate sensitive files like SSH keys". Without filesystem isolation, it could escape the sandbox and reach the network. Sandboxing cut permission prompts by 84% internally — [Anthropic: Claude Code sandboxing, 2025-10-20](https://www.anthropic.com/engineering/claude-code-sandboxing)
- Anthropic Managed Agents: in the old single-container design, "a prompt injection only had to persuade Claude to read its own environment" to get tokens. The redesign makes tokens "never reachable" from the sandbox — [Anthropic Engineering](https://anthropic.com/engineering/managed-agents)
- OpenAI Codex threat notes:
  - Disabled network blocks direct uploads.
  - Readable files outside the repo (e.g., config with API keys) remain exposed.
  - Persistence risk: an agent can modify `node_modules/prettier`, and the editor later runs it *outside* the sandbox on save.
  - DNS and wildcard rules can still allow exfiltration.
  - Source — [OpenAI: Inside the Codex sandbox](https://openai.com/index/inside-the-codex-sandbox/)

**How harnesses combine OS sandbox + network policy**
- Claude Code / srt:
  - Seatbelt or bubblewrap for the filesystem.
  - Network via an out-of-sandbox proxy (HTTP + SOCKS5; socat relay on Linux) with domain allow and deny lists.
  - Default: deny network and confine writes.
  - It applies to tools, hooks and MCP servers when Claude Code runs under srt.
  - Caveat: if the sandbox cannot start, Claude Code runs commands *unsandboxed* by default unless `sandbox.failIfUnavailable=true`. Native Windows is unsandboxed (use WSL2).
  - Source — [Claude Code sandboxing docs](https://code.claude.com/docs/en/sandboxing); [sandbox-runtime](https://github.com/anthropic-experimental/sandbox-runtime); [Claude Code sandbox environments](https://code.claude.com/docs/en/sandbox-environments)
- Codex:
  - One API, `spawn_command_under_sandbox(command, permission_profile, optional network proxy)`. Child processes inherit constraints.
  - Default `:workspace` profile: workspace writable except `.git` and `.codex`; network off.
  - Model-requested escalation (`require_escalated` with a justification) goes to the user or to auto-review.
  - Enterprise `requirements.toml` sets `allowed_permission_profiles`; cloud policy overrides it.
  - Source — [OpenAI: Inside the Codex sandbox, 2026-11-18](https://openai.com/index/inside-the-codex-sandbox/)
- Hosted variants:
  - OpenAI's sidecar egress proxy + org allowlist + per-request narrowing + `domain_secrets` — [OpenAI](https://openai.com/index/equip-responses-api-computer-environment); [shell docs](https://developers.openai.com/api/docs/guides/tools-shell)
  - Anthropic's git proxy + MCP vault proxy — [Anthropic](https://anthropic.com/engineering/managed-agents)
  - Cloudflare and Vercel egress-layer credential injection — [Cloudflare](https://blog.cloudflare.com/sandbox-ga); [Claude MA updates](https://claude.com/resources/articles/claude-managed-agents-updates)

**2026 escape research**
- Pillar Security's "Week of Sandbox Escapes" (BleepingComputer, 2026-07-20) reported 7 findings across Cursor, Codex CLI, Gemini CLI and Google Antigravity. Root cause: "A file the agent is allowed to write can turn into a command the host later runs." Four failure modes:
  - denylist sandboxes
  - workspace config acting as code
  - command allowlists that check names, not arguments
  - privileged local daemons
- Examples:
  - Cursor: `.claude` hook config → unsandboxed execution (CVE-2026-48124, fixed in 3.0.0); a virtualenv interpreter run by the Python extension; git fsmonitor via metadata outside `.git`.
  - Codex CLI: the allowlist trusted `git show` by name, but the invocation was not read-only (fixed in v0.95.0).
  - Docker socket exposure (Codex, Cursor, Gemini CLI).
  - Antigravity: a Seatbelt denylist bypass and a `.vscode` task-config bypass. Google downgraded both.
  - Source — [BleepingComputer](https://www.bleepingcomputer.com/news/security/cursor-codex-gemini-cli-antigravity-hit-by-sandbox-escapes/)
- Cymulate (April 2026) documented a similar "Configuration-Based Sandbox Escape" across Claude Code, Gemini CLI and Codex CLI — [BleepingComputer](https://www.bleepingcomputer.com/news/security/cursor-codex-gemini-cli-antigravity-hit-by-sandbox-escapes/)
- CVE-2026-22708 (Cursor): shell built-ins ran without appearing in the allowlist. The attack still worked with an empty allowlist via `PAGER` abuse. Cursor now calls its allowlist "best-effort" — [Docker: Coding agent horror stories](https://www.docker.com/blog/coding-agent-horror-stories-the-command-you-already-approved/)
- arXiv 2603.10387 found sandbox escape the most critical vulnerability, with an average defense rate of only 17% across configurations. A human-in-the-loop layer raised this to 91.5% (early-stage research) — [arXiv 2603.10387](https://arxiv.org/pdf/2603.10387)
- Azure warns that enabled egress lets untrusted session code be used for attacks such as DoS — [Azure dynamic sessions](https://learn.microsoft.com/azure/container-apps/sessions)
- Anthropic's self-hosted sandbox docs: egress is the customer's VPC and firewall responsibility. Without restrictions, a compromised tool can reach arbitrary hosts. Cleanup and isolation between sessions sharing a filesystem are also the customer's job — [Claude Platform docs](https://platform.claude.com/docs/en/managed-agents/self-hosted-sandboxes-security)

### Inferences
- **The sandbox boundary is now well understood; the "time-of-write vs time-of-execute" boundary is not.** Any file the agent can write that a host process (IDE, git, editor-on-save, extension discovery, hooks) later executes defeats OS-level confinement. That is why NVIDIA and Codex both protect `.git`, `.codex` and agent config, and why remote microVM sandboxes that are destroyed after use have a structural advantage over local shared-kernel sandboxes.
- **Egress allowlists stop arbitrary exfiltration but not exfiltration through allowed channels.** Examples: `git push` to an attacker-controlled branch or fork, PR comments, DNS. Hence proxies that inspect request semantics (Anthropic's git proxy checking the push branch) and DNS-after-allow (Codex).
- **Remote sandboxes have adopted a layered model:**
  1. microVM boundary
  2. default-deny egress via sidecar or egress proxy
  3. credentials injected at the proxy as placeholders
  4. harness and session log outside the sandbox
  5. ephemeral or "cattle" sandboxes

### Gaps
- No public incident was found of a real-world escape from a *hosted* microVM agent sandbox (E2B, Modal, Vercel, AgentCore) in 2025–26. Published escapes target local harness sandboxes.
- No primary-source details were found on how hosted vendors handle DNS exfiltration (e.g., whether OpenAI's or Cloudflare's egress proxies restrict DNS resolvers).
- Anthropic's own primary write-up of the Cymulate findings and CVE status for Claude Code was not retrieved.
