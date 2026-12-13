# Dissertation Outline (as submitted)

**Title:** Hallucination-Aware Verification of LLM Root-Cause Analysis Agents Using Layer-Wise Transformer Internal States

| | |
| --- | --- |
| Course | AIMLCZG628T: Dissertation |
| Programme | M.Tech. Artificial Intelligence and Machine Learning, BITS Pilani WILP |
| Student | Arunkumar K A (2024AC05045) |
| Research area | Artificial Intelligence |
| Carried out at | Verizon, Chennai |
| Semester | First Semester 2026-27 (BITS S1-26) |
| Submitted | November 2026 |

This is the text of the outline that was submitted and approved in November 2026, and presented at the abstract viva. It is the reference for every other document in this repository. Contact details of the supervisor and examiner are left out of this public copy.

---

## 1. Broad Area of Work

This dissertation sits within Artificial Intelligence and Natural Language Processing. Its subject is the trustworthy verification of large language model (LLM) deep agents that diagnose software defects and operational incidents. The work draws on five connected areas:

- **AIOps and root-cause analysis (RCA):** diagnosing software defects and operational incidents in cloud-native, microservice-based platforms from logs, metrics, traces, and change records.
- **Skill- and sub-agent-driven LLM deep agents:** multi-step agents built with LangGraph and deepagents on large hosted models such as Claude Opus and Claude Sonnet that load procedural troubleshooting skills (SKILL.md playbooks), delegate tasks to specialized sub-agents, and maintain working notes.
- **Hallucination and instruction-compliance verification:** detecting when an agent or sub-agent forces a root-cause conclusion from unclear or irrelevant evidence, fabricates telemetry details, or skips mandatory checks and constraints defined in the active skill.
- **Transformer internal-state probing:** reading the layer-wise hidden representations and attention lookback patterns of a separate open-weight verifier model in a single forward pass to score the claims of the hosted agent for evidence grounding, defect relevance, and skill adherence.
- **Experimental methodology:** controlled layer-by-layer evaluation across failure modes, probability calibration, and cascade latency/cost benchmarking.

## 2. Background

### Relevance to Verizon's operations

Verizon operates large-scale telecommunications and cloud-native service platforms built from hundreds of interacting microservices. When a software defect or service incident occurs, engineers must inspect high-volume logs, metrics, traces, and deployment records while following domain-specific troubleshooting playbooks. To accelerate this process, engineering teams increasingly build LLM deep agents that load structured troubleshooting skills, delegate focused checks to specialized sub-agents, and synthesize a root-cause report. These agents typically run on large hosted models such as Claude Opus and Claude Sonnet.

Deploying such agents in operations raises a critical reliability question: **How do we stop an RCA deep agent from forcing a hallucinated root cause when the retrieved evidence is unclear or irrelevant, or when a sub-agent fails to follow the instructions in its skill?** Because later steps in a deep agent read earlier working notes and sub-agent summaries rather than the raw telemetry, one forced or non-compliant claim early in the run can steer the entire diagnosis toward a wrong root cause and an unsafe remediation.

This project addresses that challenge directly and delivers four practical outcomes, all aimed at improving the accuracy of the root cause the agent reports:

- **Fewer wrong root causes reach the report:** every root-cause claim from the agent or a sub-agent is checked against the reported defect and the evidence it cites, and unsupported claims are blocked, so the final report names a root cause only when the evidence supports it. This lowers the false-diagnosis rate.
- **Hallucinated root causes are caught even when they sound right:** a wrong root cause reads as fluently and confidently as a correct one, so output confidence and self-review [6] cannot separate them. Middle-layer hidden states of the verifier encode whether a claim is supported by its evidence [1], [2], so probing them catches wrong diagnoses that output-based checks pass.
- **Unclear evidence leads to re-investigation, not a guess:** when the logs or metrics are unrelated to the defect or too thin to explain it, the verifier detects the information deficiency [3] and the agent collects more evidence or abstains with `INSUFFICIENT_EVIDENCE`. A forced wrong root cause becomes either a correct one after further checks or an honest abstention.
- **Early errors do not compound into a wrong final diagnosis:** claims are verified at every sub-agent return and note write, and skipped skill steps are caught by a deterministic check on the ledger, so one early unsupported or non-compliant finding cannot steer the final root cause. RCA accuracy and false-diagnosis rate are measured against final-only verification on RCAEval [7] and AIOps2025 [8].

All experiments in this dissertation use public microservice failure benchmarks (RCAEval, AIOps2025, and RCA100) augmented with structured troubleshooting skills and controlled distractor evidence; no confidential company data is used.

### Technical background

Existing defences against agent hallucination, such as lowering the sampling temperature, asking the agent to self-verify, or applying simple keyword rules, do not solve these failures, and LLMs do not reliably correct their own reasoning without external feedback [6]. At temperature 0, when tool outputs are ambiguous or come from an unrelated service, greedy decoding still picks the model's most plausible-sounding guess and still drifts from complex skill constraints. Meanwhile, naive lexical checks pass whenever a sub-agent cites real warning logs that happen to be causally irrelevant to the defect. Prior internal-state studies show that the hidden states of middle transformer layers separate true from false or ungrounded statements [1], [2], that changes in information across layers reveal ambiguous or unanswerable inputs [3], that the share of attention placed on the given context reveals contextual hallucination [4], and that a separate proxy model can score another model's output in one forward pass [5]. However, these detectors have been evaluated only on single-turn prose tasks rather than multi-step agents operating over telemetry and procedural skills, and RCA benchmarks [7], [8] grade diagnoses and reasoning traces but do not stop an agent from hallucinating while it runs.

To close this gap, this project records the reported defect description (D0), active skill rules (S1, S2, ...), and raw tool outputs (E1, E2, ...) in an **Evidence and Skill Ledger**. The RCA agent and its sub-agents run on large hosted models such as Claude Opus and Claude Sonnet, whose internal states are not accessible. Verification is therefore done by a separate model that reads each claim as a proxy [5]: at each verification boundary, an open-weight verifier model (**Qwen2.5-7B-Instruct** in BF16, 28 layers) processes `[Defect + Skill Rules + Cited Evidence + Claim]` in a single forward pass with `output_hidden_states=True`, without generating text. Lightweight regularized logistic regression probes trained on each layer's claim representations [1], [2], together with layer-to-layer residual updates [3] and attention lookback ratios to evidence tokens and skill-rule tokens adapted from [4], estimate calibrated probabilities that a claim is ungrounded, forced from irrelevant or insufficient evidence, or in conflict with an active skill rule. Skipped skill steps are caught by a deterministic check on the ledger rather than by the probes. A **three-stage cascade** (deterministic check, internal-state probe, selective LLM judge) accepts grounded claims, makes the agent abstain or re-investigate on forced or non-compliant claims, and sends only borderline cases to the judge.

### Work completed so far (at outline submission)

I have built the RCA deep agent in LangGraph and deepagents. It runs on Claude Opus and Claude Sonnet, loads troubleshooting skills (SKILL.md playbooks), delegates analysis to log, metrics, and change sub-agents, and writes working notes and a final root-cause report. The agent currently runs without any verification, and this is where the hallucinated root causes and skipped skill steps described above were observed. I have also completed the literature review and designed the verification approach: the Evidence and Skill Ledger and the three-stage cascade (deterministic skill and citation checks, layer-wise internal-state probes on Qwen2.5-7B, and a selective LLM judge for borderline cases, with starting thresholds of 0.3 and 0.7 to be tuned on a validation split).

The verifier has not been built yet. The next step is a pilot on about 100 RCAEval failure cases: add the ledger to the existing agent, collect its root-cause claims, extract layer-wise hidden states from Qwen2.5-7B on `[Defect + Skill + Evidence + Claim]`, and check whether middle-layer probes separate supported root causes from forced or non-compliant ones. The remaining phases follow the BITS S1-26 schedule through dataset construction, probe training, verifier integration, evaluation, and the final viva.

## 3. Objectives

1. Extend the existing skill- and sub-agent-driven RCA deep agent (LangGraph and deepagents, running on Claude Opus and Claude Sonnet) with an **Evidence and Skill Ledger** that logs the defect context, active skill constraints (S1, S2, ...), and raw telemetry tool outputs (E1, E2, ...).
2. **Extract layer-wise hidden states and dual attention lookback ratios** (to evidence tokens and to skill-instruction tokens) from the open-weight verifier, Qwen2.5-7B-Instruct, in a single non-generative forward pass over `[Defect + Skill Rules + Cited Evidence + Claim]`, where the claim is written by the Claude-based agent.
3. **Train and calibrate per-layer probing classifiers** to detect three failure modes: fabricated evidence, forced root-cause claims from unclear or irrelevant evidence, and claims that contradict active skill rules; skipped skill steps are detected separately by a deterministic check on the ledger.
4. **Integrate the three-stage verification cascade** into the deep agent at sub-agent boundaries, working-note writes, and the final RCA node, and evaluate detection AUROC, F1, calibration, false-diagnosis rate on unclear evidence, skill compliance, RCA accuracy, and latency against output-confidence, self-verification, grounding-checker (MiniCheck or AlignScore), and LLM-as-judge baselines, comparing verification of Claude-written claims with claims written by the 7B verifier itself, and using control probes and a hand-labelled set of natural agent failures to confirm the probes detect real failures rather than dataset artifacts.

### Research questions

- **RQ1.** Do layer-wise internal-state probes on a separate open-weight verifier accurately detect forced root-cause claims made by a hosted agent model when the collected telemetry is unclear or irrelevant to the reported defect?
- **RQ2.** Which transformer layers carry the strongest signal for (a) evidence grounding and defect relevance versus (b) adherence to active skill constraints?
- **RQ3.** Do attention lookback ratios to evidence tokens and skill-instruction tokens add detection performance beyond layer-wise hidden states?
- **RQ4.** Does step-wise verification at sub-agent and working-note boundaries prevent irrelevant evidence and skill violations from compounding into a wrong final RCA?

## 4. Scope of Work

I will carry out this work independently. It covers designing, building, and evaluating a layer-wise internal-state verifier for an RCA deep agent that uses skills and sub-agents. The agent and sub-agents run on large hosted models (Claude Opus and Claude Sonnet); only the verifier uses an open-weight model, Qwen2.5-7B-Instruct (28 layers, BF16), because reading internal states requires access to the model's weights. Every experiment runs on public microservice failure benchmarks (RCAEval [7], AIOps2025 and RCA100 [8]), extended with troubleshooting skills and controlled irrelevant-evidence distractors.

**In scope:**

- Extending the existing LangGraph and deepagents RCA agent (Claude Opus and Claude Sonnet, SKILL.md playbooks, sub-agents) with an Evidence and Skill Ledger
- Controlled dataset construction covering grounded claims, unclear/irrelevant-evidence distractor claims, and skill-instruction violations
- Layer-wise hidden-state extraction and regularized logistic regression probes across all 28 layers of Qwen2.5-7B-Instruct [1], [2], plus layer-to-layer residual updates [3]
- Dual attention lookback ratios over evidence spans and skill-rule spans, adapted from Lookback Lens [4]
- Three-stage verification cascade (deterministic skill precondition check, internal-state probe, selective LLM judge) integrated via agent middleware, with thresholds tuned on a validation split
- Step-wise (sub-agent + notes + final) versus final-only verification and temperature sensitivity study (T = 0, 0.3, 0.7, 1.0)
- Validity controls: control probes (random-weights model, shuffled labels, bag-of-words features), a held-out failure type, about 200 hand-labelled natural agent failures, grounding-checker baselines (MiniCheck or AlignScore), and train/test splits by microservice system and fault family
- Cross-model comparison: verifying claims written by the Claude-based agent against claims written by the 7B verifier itself
- Live demonstration interface showing the defect, skill checklist, layer-wise risk scores, and blocked hallucinations

**Out of scope:**

- Pre-training or fine-tuning any LLM: the Claude models are used as they are, and the verifier stays frozen (only lightweight probes on its internal states are trained)
- Modifying the underlying transformer architecture
- Reading the internal states of the Claude models themselves, which are not accessible
- Using confidential or proprietary Verizon telemetry or incident tickets
- Executing automated remediation commands on live production systems (fixes are restricted to dry runs behind a human approval gate)

## 5. Plan of Work

The project is scheduled across the BITS S1-26 dissertation calendar (24 Oct 2026 to 5 Mar 2027), progressing from the initial pilot and outline submission through dataset and probe development for the mid-semester report, followed by full deep-agent middleware integration, evaluation, and the final viva.

| Phase | Dates | Work to be done |
| --- | --- | --- |
| Dissertation Outline | 24 Oct 2026 – 7 Nov 2026 | Literature review, verification design, confirm datasets; submit this outline (31 Oct – 7 Nov) |
| Abstract Viva & Pilot | 8 Nov 2026 – 4 Dec 2026 | Add the ledger to the existing agent; pilot on ~100 RCAEval cases; build the labelled dataset; abstract viva (20 Nov – 4 Dec) |
| Internal-State Probe Study | 5 Dec 2026 – 17 Dec 2026 | Layer-wise probes, control probes and baselines; plagiarism check (from 13 Dec) |
| Mid-Semester Report | 18 Dec 2026 – 25 Dec 2026 | Submit mid-semester report with layer-wise AUROC and calibration results |
| Integration & Extensions | 26 Dec 2026 – 14 Jan 2027 | Verifier middleware at sub-agents, notes and final RCA node; cascade and attention lookback |
| Mid-Semester Viva & Evaluation | 15 Jan 2027 – 25 Jan 2027 | Mid-semester viva (7 – 21 Jan); step-wise vs final-only, held-out and natural-failure tests, demo UI |
| Final Report | 26 Jan 2027 – 7 Feb 2027 | Draft reviewed by supervisor and examiner; plagiarism check opens 26 Jan; report due 31 Jan – 7 Feb |
| Final Viva | 8 Feb 2027 – 5 Mar 2027 | Presentation and live demo; final viva (20 Feb – 5 Mar) |

## 6. Literature References

The literature reviewed covers hallucination detection from transformer hidden states, layer-wise information deficiency on ambiguous or unanswerable inputs, attention lookback and proxy-model verification, the limits of LLM self-correction, and microservice root-cause analysis benchmarks.

1. Azaria, A., & Mitchell, T. (2023). The internal state of an LLM knows when it's lying. In *Findings of the Association for Computational Linguistics: EMNLP 2023* (pp. 967–976). https://doi.org/10.18653/v1/2023.findings-emnlp.68
2. CH-Wang, S., Van Durme, B., Eisner, J., & Kedzie, C. (2024). Do androids know they're only dreaming of electric sheep? In *Findings of the Association for Computational Linguistics: ACL 2024* (pp. 4401–4420). https://doi.org/10.18653/v1/2024.findings-acl.260
3. Kim, H., Lamb, T. A., Bibi, A., Torr, P., & Gal, Y. (2025). Detecting LLM hallucination through layer-wise information deficiency: Analysis of ambiguous prompts and unanswerable questions. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing* (pp. 32298–32310). https://doi.org/10.18653/v1/2025.emnlp-main.1644
4. Chuang, Y.-S., Qiu, L., Hsieh, C.-Y., Krishna, R., Kim, Y., & Glass, J. (2024). Lookback Lens: Detecting and mitigating contextual hallucinations in large language models using only attention maps. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing* (pp. 1419–1436). https://doi.org/10.18653/v1/2024.emnlp-main.84
5. Sriramanan, G., Bharti, S., Sadasivan, V. S., Saha, S., Kattakinda, P., & Feizi, S. (2024). LLM-Check: Investigating detection of hallucinations in large language models. *Advances in Neural Information Processing Systems, 37*, 34188–34216. https://doi.org/10.52202/079017-1077
6. Huang, J., Chen, X., Mishra, S., Zheng, H. S., Yu, A. W., Song, X., & Zhou, D. (2024). Large language models cannot self-correct reasoning yet. In *International Conference on Learning Representations* (Vol. 2024, pp. 32808–32824).
7. Pham, L., Zhang, H., Ha, H., Salim, F., & Zhang, X. (2025). RCAEval: A benchmark for root cause analysis of microservice systems with telemetry data. In *Companion Proceedings of the ACM on Web Conference 2025* (pp. 777–780). https://doi.org/10.1145/3701716.3715290
8. Cai, Y., Nie, X., Yin, K., Pei, C., Sun, Y., Zhang, S., Liu, H., Liu, G., Wen, X., Situ, F., & Pei, D. (2026). A multi-dataset benchmark for evaluating LLM agents in microservice failure diagnosis. *arXiv preprint* arXiv:2606.29193.

## 7. Supervisor and Additional Examiner

| | Supervisor | Additional Examiner |
| --- | --- | --- |
| Name | Victor Rajasekaran | Suresh Chandrasekaran |
| Designation | Assoc Dir – Software Development | Principal Engineer – Software Development |
| Organization | Verizon, Chennai | Verizon, Chennai |

Phone numbers and email addresses are in the submitted form only.

## 8. Remarks of the Supervisor

> This dissertation addresses a real problem in our operations: LLM root-cause analysis agents can report a wrong root cause when the evidence is unclear or unrelated to the defect, or when a sub-agent does not follow its skill instructions. Improving the accuracy and auditability of these diagnoses is directly relevant to Verizon.
>
> The study is well scoped. The agent runs on Claude Opus and Claude Sonnet, and a separate open-weight model (Qwen2.5-7B) verifies each claim by probing its own layer-wise internal states in a single forward pass, while an Evidence and Skill Ledger tracks the cited evidence and required skill steps.
>
> The evaluation plan, with its baselines and validity controls, is appropriate for an M.Tech dissertation. I approve of the outline.
