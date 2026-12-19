# Prior work and research decisions

A prior-art review for the long-context and AI microscope experiments, written to check what was already known before running more of them.

Update, 2026-12-18: a later check of the TurboQuant fork changes some of the KV notes below. The fork publishes a Windows CUDA build and its tagged source has a direct Turbo3 CUDA attention path. Its raw block layout is 3.125 bits/value. This is a concrete reuse candidate, and its quality, capacity, and p95 on the laptop are still unverified.

## Follow-up on the proposed NF4 diagnostic

**Decision: skip the 200-prompt layer sweep as proposed.** A full-text check of Chang et al. §6.2 confirms that they cache higher-precision activations and patch them into low-bit models. Their reported patching comparison uses attention and MLP components across upper layers and evaluates perplexity. They also measure factual accuracy separately on PopQA in §7.2. A prompt-level answer-regression report on local Llama 3.2 3B could be a useful application, but the intervention itself already has direct prior art. [Chang et al., §6.2 and §7.2](https://arxiv.org/html/2506.12044v2#S6.SS2)

If we pursue the application, first screen about 48 short prompts with known answers, comparing 8-bit and NF4 from the same checkpoint on identical tokens. Load one model at a time and keep reference logits or selected activations on CPU. Score verified answer regressions separately from harmless wording changes and cases where 8-bit is wrong. Only patch if the screen exposes a failure that would affect a model or quantization decision. Exclude final-block overwrites from localization evidence and compare an actionable component intervention with a simple output-margin baseline. A residual swap shows a recovery point and may carry corrections for earlier blocks.

Started 2026-12-18. The first pass was a deliberately light pass: 5 web searches plus known references. It did not chain citations through Scholar or Semantic Scholar. Items marked *(abstract only)* were seen only in search snippets.

## Verdict

- **Microscope: the capital-city swap result is already published.** The early subject-token effect and late final-token effect appear in ROME and Geva et al. A 2026 preprint reports the same entity-early and final-late switch on Llama-3-8B, at layers 20–22. Don't expand the capital sweep.
- **Context faithfulness: drop it, existing work covers it.** Patching studies already locate where models choose context over prior knowledge (2411.07404, AACL 2026 evidence routing).
- **Quantization regression: a narrow gap might exist.** The closest predecessor (arXiv 2506.12044) patches full-precision activations into a quantized model to localize quantization error. We found no tool that answers *"which block makes NF4 give a different answer than the higher-precision model, on this prompt?"* as a per-prompt diagnostic for small local models. Absence from a 5-search pass is weak evidence of novelty, so first read 2506.12044 to check it doesn't already do this per answer flip.
- **KV: stays paused.** TurboQuant has CUDA support only in forks (with community Windows builds). Upstream llama.cpp merged Hadamard KV rotation but not the 3-bit codec. In theory, 3-bit KV versus `q4_0` (~3.5 vs 4.5 bits per value) frees about 28% more KV room, which is near the 25% bar. However, we found no paired quality comparison against `q4_0` on a 6 GB GPU, and one user reported ~15% lower tok/s on the fork. That isn't a credible path yet. The cheapest reopening test is a single fork-binary capacity plus 12-question run, and it is optional.

## Recommended next experiment (microscope)

- **User problem:** someone running a 4-bit model locally sees it answer differently from the better model and wants to know where and why.
- **Hypothesis:** for prompts where NF4 and 8-bit Llama 3.2 3B disagree, patching the 8-bit final-token block output into NF4 restores the 8-bit answer in a narrow band of blocks (≤3), not just at the last block.
- **Closest baseline:** cross-model activation patching from arXiv 2506.12044. Use plain logit-lens / per-layer KL between the two precisions as the trivial alternative.
- **Smallest comparison:** 8-bit (bitsandbytes, ~3.5 GB, fits in VRAM) versus NF4 on the same tokens. Run about 200 short factual prompts (capitals plus the 48 retrieval questions at short context) and keep those where the top-1 answers differ. For each, swap one block output at the final token, 8-bit → NF4, and record the first block that flips NF4 to the 8-bit answer, plus the logit margin. Reuse the existing swap script. bf16 (6.4 GB) does not fit on the GPU, so 8-bit stands in as the reference.
- **Runtime:** loading both models takes a few minutes, and the forward passes take minutes. Load the models one at a time and cache the 8-bit activations to disk.
- **Continue if** there are ≥10 disagreements and ≥70% of them localize to ≤3 blocks that beat the logit-lens KL peak. **Stop if** there are <10 disagreements (NF4 is good enough, so there's nothing to diagnose), or if restoration is spread out or only appears at the last block. In the stop case, look next at sparse-feature (SAE/transcoder) comparisons across precisions.

## Our evidence

| Direction | What we measured | Decision |
|---|---|---|
| Long-context inference | RTX 4050 Laptop, 6 GB, Windows. Llama 3.2 3B with llama.cpp `q4_0` passed a 90,112-token capacity probe. At 32K it scored 38/48 contains and 35/48 exact. | Treat memory fit and answer quality as separate measurements. The target is at least 112,640 usable tokens or 15% lower p95 inter-token latency at comparable quality, then validation on a second model and GPU. |
| KV compression | On the same 12 prompts at 32K, packed 2-bit scored 4/12 contains, 3-bit with 32-entry groups scored 10/12, and `q4_0` scored 9/12. The 64-entry 3-bit version retained 6/6 selected baseline hits. It failed prefill at the capacity target, and the synthetic full-cache test failed on its first decode step. | The KV tensor size improved. The current runtime still exhausts device memory. The synthetic test measured fit and performed no retrieval evaluation. |
| AI microscope | Llama 3.2 3B NF4, four directed capital pairs, two prompt templates. One residual-stream activation was swapped at a time. The country token first flipped the top prediction at block 1 in all eight pair-template combinations. Final-token flips first occurred at blocks 16–18. | The result is specific to these inputs and interventions. A block-output swap establishes that an activation can change the output here. It leaves the roles of individual heads, MLPs and weights unresolved. |

Sources: [decode-fit result](https://github.com/Gokul0912/long-context/blob/main/results/lowbit-3bit-g64-decode-fit-20261218-010511/capacity.json), [original prompt results](https://github.com/Gokul0912/ai-microscope/blob/main/results/capital-patch-more-20261218-010917/patch.csv), [alternate prompt results](https://github.com/Gokul0912/ai-microscope/blob/main/results/capital-patch-reworded-20261218-011143/patch.csv).

## Verified starting references

| Work | What it covers | Why it matters here |
|---|---|---|
| [Meng et al., Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) | Uses causal tracing to find activations that influence factual predictions and introduces the ROME weight-editing method. | Direct prior art for our factual activation intervention. Our script uses a different subject as the donor and swaps entire block outputs. |
| [Geva et al., Dissecting Recall of Factual Associations](https://aclanthology.org/2023.emnlp-main.751/) | Studies factual information flow with attention-edge interventions and describes early enrichment at subject positions and later extraction. | Closest predecessor for interpreting our early-versus-late result. Read the methods before equating the mechanisms. |
| [Zhang and Nanda, Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) | Shows that patching results depend on the intervention and metric. | Check token alignment, donor choice and the logit-margin metric before interpreting differences between block numbers. |
| [Ghandeharioun et al., Patchscopes](https://arxiv.org/abs/2401.06102) | Uses source and target prompts to inspect hidden representations by patching. | Compare a proposed inspection tool against an existing framework. |
| [TransformerLens tutorials](https://transformerlensorg.github.io/TransformerLens/content/tutorials.html) | Includes working examples of activation patching and Patchscopes. | Reuse or benchmark against existing tooling before building general-purpose tracing. |
| [KIVI](https://arxiv.org/abs/2402.02750) and [KVQuant](https://arxiv.org/abs/2401.18079) | Study asymmetric 2-bit KV and low-bit KV for long contexts, respectively. | Direct precedents for the compressed cache. Compare actual kernels, temporary allocations, hardware and baselines before transferring a result to our laptop. |
| [TurboQuant](https://arxiv.org/abs/2504.19874) and [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/20969) | A low-bit vector quantization method and a public thread tracking implementations and benchmarks. | Check upstream merge status, CUDA support and released builds separately from claims made about forks. |
| [SnapKV](https://arxiv.org/abs/2404.14469), [NVIDIA kvpress](https://github.com/NVIDIA/kvpress) and [SARATHI](https://arxiv.org/abs/2308.16369) | Cover token selection, a library of KV compression methods, and chunked prefill for inference scheduling. | Reuse existing implementations and check whether their measurement answers our single-GPU decode question. |

## Review questions

1. Which tools already run reproducible causal traces on small quantized models locally, and what would we gain by building another?
2. Which published tasks use causal interventions to diagnose a concrete model error? Which diagnostics support a useful decision such as finding a prompt, model, or quantization regression?
3. Which reported findings survive changes to prompt family, donor direction, model and weight quantization? What checkpoints and evaluation harnesses can we reuse?
4. What is the strongest released low-bit KV implementation on a 6–8 GB consumer GPU? Is its comparison with `q4_0` paired, and does it report end-to-end latency or VRAM rather than cache bytes alone?


## External evidence: AI microscope

| Work | Year | Setup / method | Code | Match to us | Class |
|---|---|---|---|---|---|
| [ROME, Meng et al.](https://arxiv.org/abs/2202.05262) | 2022 | GPT-2 XL / GPT-J, causal tracing with noised subject, hidden-state restore | yes | Same question; we use donor swap, not noise | already done |
| [Geva et al.](https://aclanthology.org/2023.emnlp-main.751/) | 2023 | GPT-2/GPT-J, attention-edge knockout; subject enrichment early, extraction late | yes | Edge knockout vs our whole-state swap; same qualitative pattern | already done |
| [Zhang & Nanda](https://arxiv.org/abs/2309.16042) | 2023 | Noise vs symmetric-token corruption; metrics (logit diff vs prob) | — | Our donor swap = symmetric token replacement, the recommended form | reuse as method guide |
| [Heimersheim & Nanda, How to use activation patching](https://arxiv.org/abs/2404.15255) | 2024 | Practical guide, denoising vs noising | — | Method check | reuse |
| [Patchscopes](https://arxiv.org/abs/2401.06102) | 2024 | Patch hidden state into inspection prompt | yes | Inspection, not causality | reuse if needed |
| [Relation Before Entity](https://arxiv.org/pdf/2609.17537) *(abstract only)* | 2026 | Llama-3-8B; entity-token patch works early, final-token late, switch ~L20–22 | ? | Nearly identical to our result on a sibling model | already done |
| [Minimal recall paths](https://aclanthology.org/2026.acl-long.2168.pdf) *(abstract only)* | 2026 | Iterative patching, Llama 3.1 8B / Qwen3 8B; non-contiguous paths | ? | Finer-grained version of our sweep | already done |
| [Multilingual fact recall](https://arxiv.org/abs/2410.14387) *(abstract only)* | 2024 | Patching across languages | ? | Wording robustness | already done |
| [Controllable Context Sensitivity](https://arxiv.org/abs/2411.07404) *(abstract only)* | 2024 | Patching finds layers + 1-D subspace choosing context vs prior | yes? | Context-faithfulness lead | already done |
| [Evidence routing, AACL 2026](https://aclanthology.org/2026.aacl-long.100.pdf) *(abstract only)* | 2026 | Margin-gated intervention + matched patching on ignored evidence | ? | Context-faithfulness lead | already done |
| [Intra-memory conflict, CMAP](https://arxiv.org/abs/2601.09445) *(abstract only)* | 2026 | Cross-model activation patching | ? | Method for cross-precision swap | reuse |
| [Cross-model patching for quantization error](https://arxiv.org/abs/2506.12044) *(abstract only)* | 2025 | Restore FP activations into quantized model to locate error; error tied to FP activation magnitude | ? | **Closest predecessor to our gap** | read first |
| [Two failure modes of quantization](https://arxiv.org/abs/2604.19884) *(abstract only)* | 2026 | Signal degradation vs computation collapse | ? | Frames what a flip diagnostic might show | reuse framing |
| [PAHQ](https://arxiv.org/abs/2510.23264) *(abstract only)* | 2025 | Low precision breaks patching-based circuit discovery | ? | Warning: NF4 patching effects may be noisier | caveat |
| [TransformerLens](https://transformerlensorg.github.io/TransformerLens/content/tutorials.html), [NNsight](https://arxiv.org/abs/2407.14561) | — | General patching tools | yes | NF4 bitsandbytes support unverified | reuse |

## External evidence: KV cache

| Work | Hardware / engine | vs `q4_0`? | Windows/CUDA usable? | Class |
|---|---|---|---|---|
| [KIVI](https://arxiv.org/abs/2402.02750), [KVQuant](https://arxiv.org/abs/2401.18079) | Datacenter GPUs, PyTorch/CUDA kernels | No | Research code, Linux | already done |
| [TurboQuant](https://arxiv.org/abs/2504.19874) | Paper | No | — | already done |
| [llama.cpp discussion 20969](https://github.com/ggml-org/llama.cpp/discussions/20969) | Community benchmarks; one report of ~15% tok/s drop on fork | Some, unpaired | Upstream: Hadamard rotation only (per [turboquant_plus](https://github.com/TheTom/turboquant_plus) README, PR numbers unverified) | reuse only if answers local question |
| [turboquant_plus](https://github.com/TheTom/turboquant_plus), [community Windows binaries](https://huggingface.co/atomicmilkshake/llama-cpp-turboquant-binaries/blob/main/README.md) | Fork: turbo2/3/4 cache types, CUDA/Metal/HIP | Self-reported table only | Fork-only; community build, untrusted | candidate reopening test |
| [KV benchmark across quality + system perf](https://www.alphaxiv.org/abs/2607.05399) *(abstract only)* | Serving stacks | No | No | already done |
| [SnapKV](https://arxiv.org/abs/2404.14469), [kvpress](https://github.com/NVIDIA/kvpress), [SARATHI](https://arxiv.org/abs/2308.16369) | Datacenter, transformers / serving | No | kvpress runs locally (we used it) | already done |

No source found measured low-bit KV on a 6–8 GB consumer GPU with p95 inter-token latency against `q4_0`.

## Search log

- **2026-12-18 seed:** general web search across arXiv, ACL Anthology, project pages and repos (factual recall, causal tracing, patching methods, Patchscopes, low-bit KV, eviction, chunked prefill).
- **2026-12-18 first pass:** 5 general web searches. These covered quantization × activation patching, context faithfulness / knowledge conflict patching, llama.cpp TurboQuant status, Llama 3 factual-recall patching replications, and consumer-GPU KV benchmarks.
- **Gaps:** Scholar, Semantic Scholar and OpenAlex weren't used, and no forward/backward citation chaining was done. 2026 papers were read from abstracts only. llama.cpp PR merge status wasn't checked on GitHub, and TransformerLens/NNsight NF4 support wasn't checked. **Next chain to check:** papers citing arXiv 2506.12044.
