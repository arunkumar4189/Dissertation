# Mid-Semester Progress Report

**Title:** Hallucination-Aware Verification of LLM Root-Cause Analysis Agents Using Layer-Wise Transformer Internal States

**Domain:** Artificial Intelligence

| | |
| --- | --- |
| Student | _[name, ID]_ |
| Supervisor | _[name, organisation]_ |
| Additional examiner | _[name]_ |
| Review date | _[date]_ |

> **Note to self before submitting.** Items in _[brackets]_ are placeholders. Section 5 lists only work recorded in this repository (abstract and high-level design). Anything done outside the repository (environment set-up, trajectories collected, early probe runs) must be added to Section 5 by hand, with honest status. Do not report numbers that have not been measured.

---

## 1. Problem statement

LLM agents are being used for root-cause analysis (RCA) of production incidents: they read logs, metrics, traces and tickets and name a cause. A wrong cause is expensive. It sends responders to the wrong service, hides the real fault, or justifies an unsafe fix.

RCA hallucination differs from hallucination in short-answer QA. An agent can quote a real log line and name a real service, and still assert a causal link the evidence does not support. It can also swap an identifier (a span or host id), or state one cause with more certainty than the evidence allows. Checks on the finished text (lexical overlap, citation matching, self-consistency) miss this, because the words match the evidence while the cause does not follow.

**Research question.** Do the internal states of the model generating the diagnosis carry separable, usable signals for these failures? If so, at which depths? And does acting on those signals reduce unsupported diagnoses without suppressing correct ones?

## 2. Objectives

1. **O1. Taxonomy.** Define four RCA failure modes that can be checked separately: evidence grounding (G), causal entailment (E), entity fidelity (F) and calibration (C).
2. **O2. Verifier design.** Design a white-box verifier that taps every transformer layer during conditioning and generation, and scores each mode per layer.
3. **O3. Dataset.** Build a labelled set of claim-level RCA trajectories from controlled fault injection, where labels come from the injected fault and from the evidence the agent actually saw.
4. **O4. Layer analysis.** Find which layers carry usable signal for each mode, and test whether it transfers across model families and incident domains.
5. **O5. Comparison.** Compare against token-level uncertainty, semantic entropy, retrieval and citation consistency, and a black-box LLM judge.
6. **O6. Intervention.** Measure whether the verifier's actions (accept, request evidence, rank alternatives, abstain) reduce unsupported single-cause diagnoses while keeping supported ones.

## 3. Scope

**In scope:** open-weight models whose hidden states can be read; claim-level verification; controlled microservice and distributed-system fault benchmarks.

**Out of scope:** training or fine-tuning the RCA model; tool-calling policy; closed API models (no hidden states). A black-box judge is a baseline only.

## 4. Literature review (summary)

The full review goes in the final report. The threads below position the project.

**4.1 Hallucination and its detection.** Surveys (Ji et al., 2023; Huang et al., 2023) separate intrinsic from extrinsic hallucination. Black-box detectors include sampling consistency (SelfCheckGPT; Manakul et al., 2023) and semantic entropy (Kuhn et al., 2023; Farquhar et al., 2024). Claim decomposition for factuality scoring comes from FActScore (Min et al., 2023), which motivates the atomic-claim unit used here.

**4.2 Internal states know more than the output.** Linear probes on hidden activations predict truthfulness (Azaria & Mitchell, 2023), unsupervised directions recover latent knowledge (Burns et al., 2023), and truth appears linearly represented in middle layers (Marks & Tegmark, 2023). Inference-Time Intervention (Li et al., 2023) finds truth-related heads. INSIDE (Chen et al., 2024) uses internal embeddings for hallucination detection. Semantic entropy probes (Kossen et al., 2024) predict semantic entropy from a single pass. Orgad et al. (2024) show truthfulness signal concentrates on specific answer tokens and generalises poorly across tasks. That last point is a direct risk to O4 and is why transfer is tested, not assumed.

**4.3 Reading intermediate layers.** Linear probes (Alain & Bengio, 2016) need controls so a probe does not just memorise (Hewitt & Liang, 2019). The logit lens (nostalgebraist, 2020) and tuned lens (Belrose et al., 2023) decode intermediate residuals. The residual-stream view (Elhage et al., 2021) is the basis for the per-block tap in the design.

**4.4 LLMs for RCA.** LLMs have been applied to cloud incident RCA (Ahmed et al., 2023; Chen et al., 2024, RCACopilot) and as tool-using RCA agents (Roy et al., 2024; Wang et al., 2024, RCAgent). Benchmarks with ground-truth faults include OpenRCA (Xu et al., 2025), AIOpsLab (Chen et al., 2025), RCAEval (Pham et al., 2025), and microservice testbeds such as Train-Ticket (Zhou et al., 2018) and DeathStarBench (Gan et al., 2019).

**Gap.** Work on RCA agents evaluates diagnosis accuracy from the output. Work on internal-state hallucination detection is mostly on short-form QA with a single "hallucinated" label. No work found so far reads layer-wise internal states to verify multi-step causal diagnoses, with failure modes kept separate.

## 5. Work completed to date

| Item | Status | Evidence |
| --- | --- | --- |
| Problem definition and abstract | Done | `ABSTRACT.md` |
| Failure-mode taxonomy (G, E, F, C) | Done | `HLD.md` §2, §5 L4 |
| High-level design of the verifier, layers L0–L7 | Done | `HLD.md` §3–§8 |
| Architecture diagram | Done | `diagrams/verifier-architecture.svg` |
| Per-block tap definition (`h_l`, `A_l`, `m_l`, `q_l`) and depth bands B0–B4 | Done | `HLD.md` §5 L2, §6 |
| Decision policy and inter-layer contracts | Done | `HLD.md` §5 L6, §8 |
| Evaluation alignment and stated limits | Done | `HLD.md` §9–§10 |
| Literature survey | In progress | Section 4 of this report |
| _[Environment / model selection]_ | _[status]_ | _[ ]_ |
| _[Benchmark set-up and trajectory collection]_ | _[status]_ | _[ ]_ |
| _[Claim segmenter prototype]_ | _[status]_ | _[ ]_ |

### 5.1 Key design decisions (from the HLD)

1. The unit of verification is an atomic claim, not the whole diagnosis.
2. Every layer is tapped. Early / middle / late bands are a starting cut, not a finding.
3. Hallucination is four scores, not one label.
4. A confident late layer does not override a risky middle layer. This is the "fluent unsupported cause" the project targets.
5. The verifier returns only four actions: accept, abstain, request evidence, rank alternative causes. It never rewrites the diagnosis.

### 5.2 Verifier pipeline

```
L0 intake -> L1 claim segmenter -> L2 activation tap -> L3 depth features z_l
          -> L4 probes G/E/F/C per layer -> L5 depth aggregator -> L6 decision policy -> L7 back to agent
```

Aggregation per mode `m`: `s_m = sigmoid( sum_l w(l,m) * r(l,m) + b_m )`, with the top contributing layers reported alongside the score.

## 6. Planned methodology for the remaining semester

**6.1 Models.** Two or more open-weight instruction-tuned model families of similar size, so transfer across families can be measured. _[Fill in chosen models and the reason: licence, GPU memory, tool-use quality.]_ Hidden states read with a hook library such as TransformerLens or nnsight, or with Hugging Face `output_hidden_states`.

**6.2 Data.** Run an RCA agent on fault-injected incidents (candidate sources: OpenRCA, AIOpsLab, RCAEval, or a local Train-Ticket / DeathStarBench deployment). Segment each diagnosis into claims. Label per mode:

- **G:** does the claim state a fact not present in any tool observation in context?
- **E:** given the grounded facts, does the stated cause match the injected fault?
- **F:** do every service, host, span and error id appear in the observations?
- **C:** is the certainty wording stronger than the evidence warrants (weaker label; see limits).

Labels are taken from the injected fault and the observed context, not from how fluent the write-up is. A sample is double-labelled to report agreement.

**6.3 Probes.** One logistic-regression probe per layer per mode, on the features `z_l`. Control tasks and a random-label baseline check that the probe is not memorising. Splits are by incident, never by claim, so claims from one incident never appear in both train and test.

**6.4 Metrics.** AUROC and AUPRC per mode per layer (layer-wise curves). Expected calibration error for C. For the policy: rate of unsupported single-cause diagnoses accepted, and rate of correct diagnoses wrongly withheld.

**6.5 Baselines.** Token-level uncertainty (mean / min log-probability, entropy), semantic entropy, retrieval and citation consistency, black-box LLM judge.

**6.6 Transfer.** Train on one model family or incident domain, test on the other.

## 7. Timeline for the remaining work

_[Adjust week numbers to the actual semester calendar.]_

| Weeks | Task | Output |
| --- | --- | --- |
| 1–2 | Fix models, benchmark and agent harness; confirm GPU budget | Running agent with activation caching |
| 3–4 | Collect trajectories; build claim segmenter | Raw trajectory set; segmented claims |
| 5–6 | Labelling for G, E, F, C; agreement check | Labelled claim dataset |
| 7–8 | Feature extraction (`z_l`) and per-layer probes | Layer-wise AUROC curves per mode |
| 9 | Baselines | Comparison table |
| 10 | Aggregator, decision policy, transfer experiments | Policy results; transfer matrix |
| 11–12 | Ablations, writing, final report and viva | Final dissertation |

## 8. Risks and mitigations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Too few hallucinated claims in collected trajectories | Class imbalance, unstable probes | More incidents; harder faults; report AUPRC; consider controlled evidence removal to induce failures |
| Labelling cost and subjectivity (esp. E and C) | Noisy labels | Written labelling rubric; double-labelled subset; C reported as a weaker label |
| Probes fit dataset artefacts, not hallucination | Inflated results | Control tasks; incident-level splits; cross-domain tests |
| Poor transfer across models (as reported by Orgad et al., 2024) | Weak O4 result | Report it as a finding; it is a stated research question, not an assumption |
| GPU memory for caching all layers on long contexts | Cannot run at scale | Store pooled features per claim, not full tensors; smaller models; layer subsampling only for exploration |
| Benchmark availability or set-up time | Delay | Prefer a benchmark with released trajectories or telemetry first; local testbed second |

## 9. Expected contributions

1. A claim-level, four-mode definition of hallucination for RCA agents.
2. A layer-resolved account of where unsupported causal commitments become detectable.
3. A probe-based verifier that runs on cached activations alongside generation.
4. An evaluation protocol for hallucination in multi-step diagnosis rather than isolated factual answers.

## References

_Check every entry against the published version before submission._

- Ahmed, T. et al. (2023). Recommending Root-Cause and Mitigation Steps for Cloud Incidents using Large Language Models. *ICSE 2023*.
- Alain, G. & Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. *arXiv:1610.01644*.
- Azaria, A. & Mitchell, T. (2023). The Internal State of an LLM Knows When It's Lying. *Findings of EMNLP 2023*.
- Belrose, N. et al. (2023). Eliciting Latent Predictions from Transformers with the Tuned Lens. *arXiv:2303.08112*.
- Burns, C. et al. (2023). Discovering Latent Knowledge in Language Models Without Supervision. *ICLR 2023*.
- Chen, C. et al. (2024). INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection. *ICLR 2024*.
- Chen, Y. et al. (2024). Automatic Root Cause Analysis via Large Language Models for Cloud Incidents (RCACopilot). *EuroSys 2024*.
- Chen, Y. et al. (2025). AIOpsLab: A Holistic Framework to Evaluate AI Agents for Enabling Autonomous Clouds. *arXiv:2501.06706*.
- Elhage, N. et al. (2021). A Mathematical Framework for Transformer Circuits. *Transformer Circuits Thread*.
- Farquhar, S. et al. (2024). Detecting hallucinations in large language models using semantic entropy. *Nature 630*.
- Gan, Y. et al. (2019). An Open-Source Benchmark Suite for Microservices and Their Hardware-Software Implications (DeathStarBench). *ASPLOS 2019*.
- Hewitt, J. & Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. *EMNLP 2019*.
- Huang, L. et al. (2023). A Survey on Hallucination in Large Language Models. *arXiv:2311.05232*.
- Ji, Z. et al. (2023). Survey of Hallucination in Natural Language Generation. *ACM Computing Surveys 55(12)*.
- Kossen, J. et al. (2024). Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs. *arXiv:2406.15927*.
- Kuhn, L., Gal, Y. & Farquhar, S. (2023). Semantic Uncertainty. *ICLR 2023*.
- Li, K. et al. (2023). Inference-Time Intervention: Eliciting Truthful Answers from a Language Model. *NeurIPS 2023*.
- Manakul, P., Liusie, A. & Gales, M. (2023). SelfCheckGPT. *EMNLP 2023*.
- Marks, S. & Tegmark, M. (2023). The Geometry of Truth. *arXiv:2310.06824*.
- Min, S. et al. (2023). FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. *EMNLP 2023*.
- nostalgebraist (2020). interpreting GPT: the logit lens. *LessWrong*.
- Orgad, H. et al. (2024). LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations. *arXiv:2410.02707*.
- Pham, L. et al. (2025). RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems. *arXiv:2412.17015*.
- Roy, D. et al. (2024). Exploring LLM-based Agents for Root Cause Analysis. *FSE 2024 Companion*.
- Wang, Z. et al. (2024). RCAgent: Cloud Root Cause Analysis by Autonomous Agents with Tool-Augmented Large Language Models. *CIKM 2024*.
- Xu, J. et al. (2025). OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures? *ICLR 2025*.
- Zhou, X. et al. (2018). Fault Analysis and Debugging of Microservice Systems: Industrial Survey, Benchmark System, and Empirical Study. *IEEE TSE*.
