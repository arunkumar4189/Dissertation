# Mid-Semester Viva: Likely Questions

Short answers to rehearse. Each points to where the full answer lives.

## Motivation

**Q. Why is RCA hallucination different from ordinary hallucination?**
The agent can quote a real log line and name a real service and still assert a cause the evidence does not support. Text-overlap checks pass it. The error is causal, not lexical. (`ABSTRACT.md`, `HLD.md` §1)

**Q. Why not just use an LLM judge or citation checking?**
Both read only the finished text, so they miss a cause that is worded like the evidence but does not follow from it. They are kept as baselines so the white-box verifier has to beat them. (`HLD.md` §2, §9)

**Q. Why four failure modes instead of one "hallucinated" label?**
A claim can be grounded and still fail entailment, or have the right cause with a swapped span id. One label hides which signal was informative and at which depth, and it would give the policy no basis for choosing between "request evidence" and "rank alternatives". (`HLD.md` §5 L4)

## Design

**Q. Why the claim and not the whole diagnosis?**
A diagnosis mixes correct and incorrect statements. Scoring the whole would blur them. Claim decomposition follows FActScore. (`HLD.md` §2, §5 L1)

**Q. Why tap every layer if you already expect the middle band to matter?**
The bands are a hypothesis. Tapping every layer is what lets evaluation show that a mode is readable elsewhere. Per-layer weights in the aggregator can move the effective band edges. (`HLD.md` §5 L3, §10)

**Q. What is the logit lens and why use it?**
Apply the model's final norm and unembedding to an intermediate residual, `softmax(W_U · Norm(h_l))`. It shows what that depth would predict. It is used as a feature (entropy, margin of the emitted token), never as the diagnosis. A tuned lens can replace it later without changing other layers. (`HLD.md` §5 L2, §6)

**Q. Why should a confident late layer not override the middle layer?**
High late-layer confidence with high middle-layer entailment risk is exactly the fluent unsupported cause the project targets. Accepting on final-token probability would reward it. The policy abstains in that case. (`HLD.md` §5 L5–L6, §6 Bands)

**Q. Does the verifier rewrite the diagnosis?**
No. It returns accept, request evidence, rank alternatives, or abstain. Rewriting would let the agent replace one unsupported story with another. (`HLD.md` §5 L6–L7)

**Q. What does it cost at inference time?**
No second forward pass if the generation cache is kept. Probes are linear. The main cost is storing per-layer features per claim; the design stores pooled features and attention summaries, not full tensors. (`HLD.md` §5 L2)

## Evaluation

**Q. Where do labels come from?**
The injected fault and the tool observations that actually entered the agent's context. Not from how the write-up reads. A tool result not in context does not count as evidence. (`HLD.md` §5 L0, §9)

**Q. How do you know a probe detects hallucination and not dataset artefacts?**
Control tasks and random-label baselines (Hewitt & Liang, 2019), splits by incident not by claim, and cross-domain / cross-model tests. (`MIDSEM_REPORT.md` §6.3)

**Q. What if the signal does not transfer across models?**
That is a finding, and Orgad et al. (2024) give reason to expect partial transfer at best. Transfer is a research question in the abstract, not an assumption. (`MIDSEM_REPORT.md` §8)

**Q. How do you measure success for the policy?**
Fewer unsupported single-cause diagnoses accepted, without a large rise in correct diagnoses wrongly withheld. Both rates are reported. (`MIDSEM_REPORT.md` §6.4)

## Limits (say these before you are asked)

- Needs hidden states: closed APIs cannot be verified this way.
- Band edges are a hypothesis, not a result.
- Attention is summarised, so rare cross-token patterns can be lost.
- Calibration labels are weaker than grounding and entailment labels.
- The verifier can withhold a cause; it cannot find one the agent never gathered evidence for.

(`HLD.md` §10)

## Questions to be ready for, with answers still to fill

- Which models exactly, and why? _[ ]_
- Which benchmark first, and is it running? _[ ]_
- How many trajectories / claims do you expect, and how many hallucinated? _[ ]_
- What GPU resources do you have? _[ ]_
