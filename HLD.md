# High-Level Design

**Project:** Hallucination-Aware Verification of LLM Root-Cause Analysis Agents Using Layer-Wise Transformer Internal States

This design follows the submitted outline ([OUTLINE.md](OUTLINE.md)) and the abstract-viva deck. It sets out the components, the data passed between them, and the decisions fixed so far. Probe weights, final thresholds, and measured accuracy are left to the experiments.

## 1. Purpose

An RCA deep agent running on Claude Opus or Claude Sonnet loads a troubleshooting skill (SKILL.md), sends checks to log, metrics, and change sub-agents, writes working notes, and produces a root-cause report. The design targets three failures:

- the agent or a sub-agent **forces a root cause** from evidence that is unclear, too thin, or irrelevant to the defect;
- a claim **cites or describes telemetry that is not there** (fabricated evidence);
- a sub-agent **does not follow its skill**, either by contradicting an active rule or by skipping a mandatory step.

Later steps read the notes, not the raw telemetry. So the verifier checks claims **during the run**, at each boundary where a claim can spread, not only at the end.

## 2. Fixed design decisions

1. **The agent model is not changed.** Claude Opus and Sonnet are used as they are. Their internal states are not accessible.
2. **Proxy verifier.** A separate open-weight model, Qwen2.5-7B-Instruct (frozen, BF16, 28 layers), reads each claim [5]. Only lightweight probes are trained. No LLM is fine-tuned.
3. **One forward pass, no generation.** The verifier runs on `[Defect + Skill Rules + Cited Evidence + Claim]` with `output_hidden_states=True`.
4. **Three probed failure modes**, scored separately: fabricated evidence, forced root cause (unclear or irrelevant evidence), and skill-rule conflict. Skipped skill steps are a deterministic ledger check, not a probe.
5. **Step-wise verification** at every sub-agent return, every working-note write, and the final RCA node.
6. **Three outcomes for a claim:** accept, re-investigate, or abstain with `INSUFFICIENT_EVIDENCE`.

## 3. System architecture

```
 Defect report D0
        |
        v
 RCA deep agent (LangGraph + deepagents, Claude Opus / Sonnet, SKILL.md)
   |-- log sub-agent
   |-- metrics sub-agent
   |-- change sub-agent
        |
        |  every tool output, skill rule and claim is logged
        v
 Evidence & Skill Ledger
   D0 defect | S1, S2 ... skill rules | E1, E2 ... tool outputs | claims + citations
        |
        |  at each boundary: sub-agent return, note write, final RCA node
        v
 Verification cascade (Stage 1 -> Stage 2 -> Stage 3)
        |
        +--> accept the grounded claim
        +--> re-investigate (fed back to the agent to collect more evidence)
        +--> abstain: INSUFFICIENT_EVIDENCE
```

The cascade is added to the agent as middleware. Re-investigation returns to the agent so that it gathers more evidence before it reports a root cause.

## 4. Components

### 4.1 RCA deep agent (existing)

Built before this dissertation in LangGraph and deepagents on Claude Opus and Sonnet. It loads skills, delegates to sub-agents, writes notes and a final report. It currently runs **without verification**. The hallucinated root causes and skipped skill steps that motivate this work were observed in it.

### 4.2 Evidence and Skill Ledger (Objective 1)

The ledger records everything the verifier needs:

| Entry | Contents |
| --- | --- |
| D0 | The reported defect or incident description |
| S1, S2, ... | Rules of the active skill, including mandatory steps |
| E1, E2, ... | Raw tool outputs (logs, metrics, traces, change records), each with an ID |
| Claims | Each claim from the agent or a sub-agent, with the evidence IDs it cites |

It is the source for the Stage 1 check and for building the verifier input.

### 4.3 Layer-wise internal-state verifier (Objective 2)

**Input:** the defect D0, the active skill rules S, the evidence E cited by the claim, and the claim written by Claude.

**Model:** Qwen2.5-7B-Instruct, frozen, BF16, 28 layers. One forward pass, no text generation.

**Features read at every layer** for the claim tokens:

| Feature | What it is | Basis |
| --- | --- | --- |
| Layer-wise hidden states | Claim representation at each of the 28 layers | [1], [2] |
| Residual updates Δh | Change from one layer to the next; signals information deficiency on unclear or unanswerable input | [3] |
| Dual lookback ratios | Share of the claim's attention on evidence spans, and on skill-rule spans | adapted from [4] |

The proxy model is needed because Claude's internal states are not accessible [5]. One experiment compares verification of Claude-written claims with claims written by the 7B model itself.

### 4.4 Per-layer probes (Objective 3)

Regularized logistic regression probes on the features above, calibrated to give three probabilities per claim:

- P(fabricated evidence)
- P(forced root cause: unclear or irrelevant evidence)
- P(skill-rule conflict)

The hypothesis, to be tested in RQ2, is that middle layers carry the strongest grounding signal. Which layers are used is decided by the layer-by-layer study, not assumed.

### 4.5 Three-stage cascade (Objective 4)

| Stage | Check | Outcome |
| --- | --- | --- |
| 1. Deterministic | Mandatory skill steps done (from the ledger); cited evidence IDs exist in the ledger | Fail → re-investigate |
| 2. Internal-state probe | Calibrated risk from 4.4 | Risk < 0.3 → accept; risk > 0.7 → re-investigate or abstain; 0.3 – 0.7 → Stage 3 |
| 3. Selective LLM judge | Borderline claims only | Verdict → accept or block |

Thresholds 0.3 and 0.7 are starting values, to be tuned on a validation split. Sending only the borderline band to the judge keeps cost and latency low.

## 5. Data and evaluation

**Data:** public microservice failure benchmarks only (RCAEval [7], AIOps2025 and RCA100 [8]), with SKILL.md troubleshooting skills and controlled irrelevant-evidence distractors added. No Verizon data. Claim classes: grounded, forced, fabricated, skill violation. Train/test splits by microservice system and fault family.

**Experiments:**

| Experiment | Answers |
| --- | --- |
| Layer-by-layer probe study, all 28 layers | RQ1, RQ2 |
| Hidden states alone vs. with lookback ratios | RQ3 |
| Step-wise vs. final-only verification | RQ4 |
| Temperature sensitivity, T = 0, 0.3, 0.7, 1.0 | Robustness |
| Claude-written vs. 7B-written claims | Proxy validity |

**Metrics:** AUROC, F1, calibration, false-diagnosis rate on unclear evidence, skill compliance, RCA accuracy, latency and cost.

**Baselines:** output confidence, self-verification, MiniCheck or AlignScore, LLM-as-judge.

**Validity controls:** control probes (random-weights model, shuffled labels, bag-of-words features), a held-out failure type, about 200 hand-labelled natural agent failures.

## 6. Scope limits

Out of scope: fine-tuning or pre-training any LLM, changing the transformer architecture, reading Claude's own internal states, confidential Verizon telemetry, and automated remediation on live systems (fixes are dry runs behind human approval only).

## 7. Status

| Item | Status |
| --- | --- |
| RCA deep agent (Claude, skills, sub-agents, notes, report) | Built, running without verification |
| Literature review and verification design | Done |
| Ledger, verifier, probes, cascade | Not built yet |
| Next | Pilot on ~100 RCAEval cases: add ledger, collect claims, extract Qwen2.5-7B states on `[D + S + E + Claim]`, check whether middle-layer probes separate supported from forced claims |

References [1]–[8] are listed in [OUTLINE.md](OUTLINE.md#6-literature-references).
