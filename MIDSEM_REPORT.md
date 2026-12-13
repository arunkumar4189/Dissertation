# Mid-Semester Progress Report

**Title:** Hallucination-Aware Verification of LLM Root-Cause Analysis Agents Using Layer-Wise Transformer Internal States

| | |
| --- | --- |
| Course | AIMLCZG628T: Dissertation |
| Programme | M.Tech. Artificial Intelligence and Machine Learning, BITS Pilani WILP |
| Student | Arunkumar K A (2024AC05045) |
| Carried out at | Verizon, Chennai |
| Supervisor | Victor Rajasekaran, Assoc Dir – Software Development, Verizon, Chennai |
| Additional examiner | Suresh Chandrasekaran, Principal Engineer – Software Development, Verizon, Chennai |
| Report period | 24 Oct 2026 – _[submission date, planned 18 – 25 Dec 2026]_ |

> **Before submitting, fill in or remove everything in _[brackets]_.** This draft follows the approved outline ([OUTLINE.md](OUTLINE.md)). Sections 6 and 7 contain only what the outline recorded as done by November 2026. The pilot, the probe study, and their numbers must be filled in from the actual runs. Do not report a result that was not measured. If a planned step slipped, say so and give the revised date.

---

## Abstract

LLM deep agents that diagnose software defects can force a hallucinated root cause when the evidence is unclear or irrelevant, fabricate telemetry details, or skip steps required by their troubleshooting skill. Because later steps read earlier notes rather than raw telemetry, one bad early claim can steer the whole diagnosis. This dissertation adds an Evidence and Skill Ledger to an existing RCA deep agent running on Claude Opus and Sonnet, and verifies each claim during the run with a separate frozen open-weight model, Qwen2.5-7B-Instruct. Layer-wise hidden states, layer-to-layer residual updates, and attention lookback ratios to evidence and skill-rule tokens feed per-layer probes for three failure modes. A three-stage cascade (deterministic ledger check, internal-state probe, selective LLM judge) accepts grounded claims and makes the agent re-investigate or abstain on the rest. This report covers the work up to the mid-semester point: _[the ledger, the RCAEval pilot, the labelled dataset, and the first layer-wise probe results — edit to match what was actually completed]_.

## 1. Problem statement

Verizon runs telecom and cloud-native platforms built from hundreds of microservices. Engineering teams are building LLM deep agents that follow troubleshooting playbooks (SKILL.md), delegate checks to log, metrics, and change sub-agents, keep working notes, and write a root-cause report. These agents run on hosted models such as Claude Opus and Claude Sonnet.

**Research problem.** How do we stop an RCA deep agent from forcing a hallucinated root cause when the evidence is unclear or irrelevant, or when a sub-agent does not follow its skill instructions?

An early error compounds:

1. A sub-agent forces a claim from irrelevant logs.
2. The claim is written into working notes.
3. Later steps read the notes, not the raw telemetry.
4. The final report names the wrong root cause.
5. An unsafe remediation is proposed.

Common defences do not stop this. At temperature 0 the model still picks its most plausible guess when tool outputs are ambiguous. LLMs do not reliably correct their own reasoning without external feedback [6]. Keyword checks pass when a sub-agent cites real warning logs that are causally irrelevant to the defect.

## 2. Objectives and research questions

**Objectives** (from the approved outline):

1. **Evidence and Skill Ledger.** Extend the existing LangGraph + deepagents RCA agent (Claude Opus / Sonnet) with a ledger of the defect context D0, active skill rules S1, S2, ..., and raw tool outputs E1, E2, ....
2. **Internal-state extraction.** Extract layer-wise hidden states, residual updates, and dual attention lookback ratios from Qwen2.5-7B-Instruct in one non-generative pass over `[Defect + Skill Rules + Cited Evidence + Claim]`.
3. **Per-layer probes.** Train and calibrate probes for fabricated evidence, forced root causes from unclear or irrelevant evidence, and skill-rule conflicts. Skipped steps are found by a deterministic ledger check.
4. **Cascade integration and evaluation.** Integrate the three-stage cascade at sub-agent, working-note, and final RCA boundaries, and compare against output confidence, self-verification, MiniCheck / AlignScore, and an LLM judge.

**Research questions:**

- **RQ1.** Do layer-wise internal-state probes on a separate open-weight verifier accurately detect forced root-cause claims made by a hosted agent when telemetry is unclear or irrelevant?
- **RQ2.** Which transformer layers carry the strongest signal for (a) evidence grounding and defect relevance versus (b) adherence to active skill constraints?
- **RQ3.** Do attention lookback ratios to evidence tokens and skill-instruction tokens add detection performance beyond layer-wise hidden states?
- **RQ4.** Does step-wise verification at sub-agent and working-note boundaries prevent irrelevant evidence and skill violations from compounding into a wrong final RCA?

## 3. Scope

**In scope:** the ledger; a controlled dataset of grounded, distractor, and skill-violation claims; probes on all 28 layers plus residual updates and dual lookback ratios; the three-stage cascade as agent middleware; step-wise vs. final-only and temperature studies; validity controls; a live demo UI.

**Out of scope:** pre-training or fine-tuning any LLM (the verifier stays frozen); changing the transformer architecture; reading Claude's own internal states; confidential Verizon telemetry; automated remediation on live systems (dry runs behind human approval only).

All experiments use public benchmarks: RCAEval [7], AIOps2025 and RCA100 [8].

## 4. Literature review (summary)

| Work | Key finding | Use in this dissertation |
| --- | --- | --- |
| [1] Azaria & Mitchell, Findings of EMNLP 2023 | A classifier on hidden states separates true from false statements | Per-layer probes on claim representations |
| [2] CH-Wang et al., Findings of ACL 2024 | Probes detect ungrounded content in grounded generation | Evidence-grounding probe |
| [3] Kim et al., EMNLP 2025 | Layer-to-layer information change flags ambiguous or unanswerable inputs | Residual updates to detect insufficient evidence |
| [4] Chuang et al., EMNLP 2024 (Lookback Lens) | Share of attention on the context reveals contextual hallucination | Dual lookback ratios: to evidence and to skill-rule tokens |
| [5] Sriramanan et al., NeurIPS 2024 (LLM-Check) | A proxy model can score another model's output in one forward pass | Qwen2.5-7B verifies Claude-written claims |
| [6] Huang et al., ICLR 2024 | LLMs cannot self-correct reasoning without external feedback | Justifies an external verifier; self-verification is a baseline |
| [7] Pham et al., WWW 2025 Companion (RCAEval) | Microservice RCA benchmark with telemetry | Pilot and main dataset |
| [8] Cai et al., 2026 (AIOps2025 / RCA100) | Multi-dataset benchmark for LLM agents in failure diagnosis | Second dataset; held-out evaluation |

**Research gap.** Internal-state detectors [1]–[5] have been tested on single-turn prose, not on multi-step agents working over telemetry and procedural skills. RCA benchmarks [7], [8] grade the diagnosis after the run but do not stop an agent from hallucinating while it runs. Skill-instruction adherence has not been scored from internal states. Hosted agent models expose no internals, so a proxy verifier is required.

_[Optional: add any papers read since the outline. Keep the numbering of [1]–[8] unchanged so it matches the outline and the viva deck.]_

## 5. Methodology

### 5.1 System architecture

```
 Defect report D0
        |
        v
 RCA deep agent (LangGraph + deepagents, Claude Opus / Sonnet, SKILL.md)
   |-- log sub-agent   |-- metrics sub-agent   |-- change sub-agent
        |
        v
 Evidence & Skill Ledger:  D0 | S1, S2 ... | E1, E2 ... | claims + cited evidence IDs
        |
        |  at every sub-agent return, working-note write, and the final RCA node
        v
 Verification cascade --> accept | re-investigate (back to agent) | abstain: INSUFFICIENT_EVIDENCE
```

### 5.2 Layer-wise internal-state verifier

- **Input:** `[Defect D0 + Skill rules S + Cited evidence E + Claim]`, where the claim is written by Claude.
- **Model:** Qwen2.5-7B-Instruct, frozen, BF16, 28 layers. One forward pass with `output_hidden_states=True`, no text generation.
- **Features per layer, on the claim tokens:** hidden state [1], [2]; residual update Δh between layers [3]; lookback ratio to evidence spans and lookback ratio to skill-rule spans [4].
- **Probes:** regularized logistic regression, calibrated, giving P(fabricated evidence), P(forced root cause), P(skill-rule conflict).

### 5.3 Three-stage cascade

| Stage | Check | Outcome |
| --- | --- | --- |
| 1. Deterministic | Mandatory skill steps done; cited evidence IDs exist in the ledger | Fail → re-investigate |
| 2. Internal-state probe | Calibrated risk | < 0.3 accept; > 0.7 re-investigate or abstain; 0.3 – 0.7 → Stage 3 |
| 3. Selective LLM judge | Borderline claims only | Accept or block |

Thresholds 0.3 / 0.7 are starting values, to be tuned on a validation split.

### 5.4 Data and labels

Public benchmarks (RCAEval, AIOps2025, RCA100) with SKILL.md troubleshooting skills and controlled irrelevant-evidence distractors. Four claim classes: **grounded**, **forced** (from unclear or irrelevant evidence), **fabricated**, **skill violation**. Train/test splits are by microservice system and fault family, so no system or fault family appears on both sides.

_[Describe exactly how labels were assigned in the pilot: from the benchmark's ground-truth root cause, from the injected distractors, and from the ledger's skill rules. State who labelled and whether a subset was checked twice.]_

### 5.5 Evaluation plan

- **Metrics:** AUROC, F1, calibration; false-diagnosis rate on unclear evidence; skill compliance; RCA accuracy; latency and cost.
- **Baselines:** output confidence, self-verification, MiniCheck or AlignScore, LLM-as-judge.
- **Validity controls:** control probes (random-weights model, shuffled labels, bag-of-words features), a held-out failure type, about 200 hand-labelled natural agent failures.
- **Further experiments:** step-wise vs. final-only verification (RQ4); temperature T = 0, 0.3, 0.7, 1.0; Claude-written vs. 7B-written claims.

## 6. Work completed

| Item | Status | Notes |
| --- | --- | --- |
| RCA deep agent (LangGraph + deepagents, Claude Opus / Sonnet, skills, log / metrics / change sub-agents, notes, final report) | Done (before outline) | Runs without verification; hallucinated root causes and skipped skill steps observed here |
| Literature review and verification design (ledger + cascade) | Done | [OUTLINE.md](OUTLINE.md), [HLD.md](HLD.md) |
| Outline submitted and approved | Done, Nov 2026 | [docs/abstract-submission/](docs/abstract-submission/) |
| Abstract viva | _[Done on date / status]_ | Deck and talk track in [docs/abstract-submission/](docs/abstract-submission/) |
| Evidence and Skill Ledger added to the agent | _[status]_ | _[what is logged, format, where in the agent graph]_ |
| Pilot on ~100 RCAEval failure cases | _[status]_ | _[cases run, claims collected]_ |
| Qwen2.5-7B feature extraction on `[D + S + E + Claim]` | _[status]_ | _[hardware, time per claim, storage per claim]_ |
| Labelled dataset (grounded / forced / fabricated / skill violation) | _[status]_ | _[counts per class]_ |
| Layer-wise probes, control probes, baselines | _[status]_ | _[which done]_ |
| Plagiarism check (from 13 Dec) | _[status]_ | _[similarity %]_ |

## 7. Results to date

> Fill this section only with measured numbers. If the probe study is not finished, report the pilot only and say what is pending.

### 7.1 Pilot

| | Value |
| --- | --- |
| RCAEval cases run | _[ ]_ |
| Claims collected | _[ ]_ |
| Grounded / forced / fabricated / skill violation | _[ ] / [ ] / [ ] / [ ]_ |
| Feature extraction time per claim | _[ ]_ |

### 7.2 Layer-wise probe results (RQ1, RQ2)

_[Plot: AUROC per layer (1–28) for each of the three probes, with the control-probe curves on the same axes.]_

| Probe | Best layer | AUROC | F1 | Calibration (ECE) | Control probe AUROC |
| --- | --- | --- | --- | --- | --- |
| Fabricated evidence | _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ |
| Forced root cause | _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ |
| Skill-rule conflict | _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ |

### 7.3 Baselines (so far)

| Method | AUROC (forced root cause) |
| --- | --- |
| Output confidence | _[ ]_ |
| Self-verification | _[ ]_ |
| MiniCheck or AlignScore | _[ ]_ |
| LLM-as-judge | _[ ]_ |
| Internal-state probe (best layer) | _[ ]_ |

### 7.4 Observations

_[What the pilot showed: whether middle-layer probes separate supported from forced claims (the go/no-go signal from the outline), any surprises, and any change to the plan that follows from it.]_

## 8. Plan for the remaining work

| Phase | Dates | Work |
| --- | --- | --- |
| Integration & Extensions | 26 Dec 2026 – 14 Jan 2027 | Verifier middleware at sub-agents, notes and final RCA node; cascade; attention lookback ratios (RQ3) |
| Mid-Semester Viva & Evaluation | 15 Jan – 25 Jan 2027 | Mid-semester viva (7 – 21 Jan); step-wise vs. final-only (RQ4); held-out failure type; ~200 natural failures; demo UI |
| Final Report | 26 Jan – 7 Feb 2027 | Supervisor and examiner review; plagiarism check opens 26 Jan; report due 31 Jan – 7 Feb |
| Final Viva | 8 Feb – 5 Mar 2027 | Presentation and live demo; final viva 20 Feb – 5 Mar |

_[If the probe study or pilot slipped past 17 Dec, move the remaining part into the Integration phase here and say so.]_

## 9. Risks and mitigations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Too few forced or fabricated claims arise naturally | Class imbalance, unstable probes | Controlled irrelevant-evidence distractors; report F1 and AUROC per class |
| Probes learn dataset artefacts rather than failures | Inflated results | Control probes (random weights, shuffled labels, bag-of-words); splits by system and fault family; held-out failure type; hand-labelled natural failures |
| The proxy verifier reads Claude-written text differently from its own | Weaker signal on the real agent | Claude-written vs. 7B-written comparison is a planned experiment; report both |
| GPU memory and time for 28-layer extraction | Slower experiments | Store pooled claim-token features per layer, not full tensors; one forward pass per claim |
| LLM-judge cost in Stage 3 | Latency and cost | Judge only the 0.3 – 0.7 band; tune thresholds on validation; report latency and cost |
| Benchmark setup takes longer than planned | Schedule slip | Start with RCAEval (pilot), add AIOps2025 / RCA100 after |

## 10. Expected outcomes

1. **Fewer wrong root causes:** unsupported claims are blocked, lowering the false-diagnosis rate.
2. **Fluent hallucinations caught:** middle-layer probes flag wrong diagnoses that pass output-confidence and self-review.
3. **Re-investigation, not guessing:** thin or unrelated evidence leads to more evidence collection or an honest `INSUFFICIENT_EVIDENCE`.
4. **No compounding errors:** step-wise checks stop one early bad finding from steering the final RCA, measured against final-only verification.

## References

1. Azaria, A., & Mitchell, T. (2023). The internal state of an LLM knows when it's lying. *Findings of EMNLP 2023*, 967–976. https://doi.org/10.18653/v1/2023.findings-emnlp.68
2. CH-Wang, S., Van Durme, B., Eisner, J., & Kedzie, C. (2024). Do androids know they're only dreaming of electric sheep? *Findings of ACL 2024*, 4401–4420. https://doi.org/10.18653/v1/2024.findings-acl.260
3. Kim, H., Lamb, T. A., Bibi, A., Torr, P., & Gal, Y. (2025). Detecting LLM hallucination through layer-wise information deficiency: Analysis of ambiguous prompts and unanswerable questions. *EMNLP 2025*, 32298–32310. https://doi.org/10.18653/v1/2025.emnlp-main.1644
4. Chuang, Y.-S., Qiu, L., Hsieh, C.-Y., Krishna, R., Kim, Y., & Glass, J. (2024). Lookback Lens: Detecting and mitigating contextual hallucinations in large language models using only attention maps. *EMNLP 2024*, 1419–1436. https://doi.org/10.18653/v1/2024.emnlp-main.84
5. Sriramanan, G., Bharti, S., Sadasivan, V. S., Saha, S., Kattakinda, P., & Feizi, S. (2024). LLM-Check: Investigating detection of hallucinations in large language models. *NeurIPS 37*, 34188–34216. https://doi.org/10.52202/079017-1077
6. Huang, J., Chen, X., Mishra, S., Zheng, H. S., Yu, A. W., Song, X., & Zhou, D. (2024). Large language models cannot self-correct reasoning yet. *ICLR 2024*, 32808–32824.
7. Pham, L., Zhang, H., Ha, H., Salim, F., & Zhang, X. (2025). RCAEval: A benchmark for root cause analysis of microservice systems with telemetry data. *WWW 2025 Companion*, 777–780. https://doi.org/10.1145/3701716.3715290
8. Cai, Y., Nie, X., Yin, K., Pei, C., Sun, Y., Zhang, S., Liu, H., Liu, G., Wen, X., Situ, F., & Pei, D. (2026). A multi-dataset benchmark for evaluating LLM agents in microservice failure diagnosis. *arXiv:2606.29193*.
