# Mid-Semester Viva: Likely Questions

Short answers to rehearse, consistent with the approved outline ([OUTLINE.md](OUTLINE.md)). Each points to where the full answer is.

## Motivation

**Q. What exactly goes wrong in your RCA agent today?**
A sub-agent forces a root cause from logs that are real but irrelevant, or skips a step its skill requires. The claim goes into the working notes, later steps read the notes instead of raw telemetry, and the final report names the wrong cause. I observed this in the agent I built, which runs without verification. (`MIDSEM_REPORT.md` §1)

**Q. Why not lower the temperature, or ask the agent to check itself?**
At T = 0 greedy decoding still picks the most plausible guess when evidence is ambiguous. LLMs do not reliably self-correct reasoning without external feedback [6]. A wrong root cause reads as fluently as a right one. Both are kept as baselines. (`OUTLINE.md` §2)

**Q. Why not keyword or citation checks?**
They pass whenever a sub-agent cites real warning logs that are causally irrelevant to the defect. Citation existence is still checked, but deterministically in Stage 1. It does not replace the probes. (`HLD.md` §4.5)

## Design

**Q. Why a separate Qwen model instead of reading Claude?**
Claude's internal states are not accessible. LLM-Check [5] shows a proxy model can score another model's output in one forward pass. To test whether this works, I compare Claude-written claims with claims written by the 7B model itself. (`HLD.md` §4.3)

**Q. Why Qwen2.5-7B-Instruct?**
Open weights, so hidden states and attention can be read; 28 layers, small enough to run frozen in BF16 for one forward pass per claim. _[Add your hardware and per-claim time from the pilot.]_

**Q. What goes into the verifier, and does it generate text?**
`[Defect + Skill Rules + Cited Evidence + Claim]`, one pass with `output_hidden_states=True`, no generation. Nothing is fine-tuned; only the probes are trained. (`HLD.md` §2)

**Q. What features do you read?**
At each of the 28 layers, on the claim tokens: the hidden state [1], [2]; the residual update between layers, for information deficiency [3]; and two lookback ratios, attention to evidence spans and to skill-rule spans, adapted from Lookback Lens [4]. (`HLD.md` §4.3)

**Q. Which failure modes, and why is skipping a step not a probe?**
Three probes: fabricated evidence, forced root cause from unclear or irrelevant evidence, and conflict with an active skill rule. Whether a mandatory step was done is a fact in the ledger, so it is checked deterministically; a probe would only add error. (`HLD.md` §4.4–4.5)

**Q. Why expect middle layers to matter?**
Prior work finds middle-layer states separate true from false or ungrounded statements [1], [2]. It is a hypothesis; RQ2 tests it across all 28 layers. _[Add what the pilot showed.]_

**Q. How does the cascade decide?**
Stage 1 deterministic ledger check. Stage 2 probe: below 0.3 accept, above 0.7 re-investigate or abstain, between goes to Stage 3. Stage 3 LLM judge for borderline claims only, to keep cost and latency low. Thresholds are tuned on a validation split. (`HLD.md` §4.5)

**Q. Why check at every sub-agent return and note write, not just the final answer?**
Because errors compound through the notes. RQ4 compares step-wise with final-only verification on RCA accuracy and false-diagnosis rate. (`OUTLINE.md` §3)

**Q. What happens to a blocked claim?**
The agent re-investigates (collects more evidence) or abstains with `INSUFFICIENT_EVIDENCE`. The verifier does not write a replacement root cause.

## Evaluation

**Q. Where do labels come from?**
Public benchmarks with known root causes (RCAEval, AIOps2025, RCA100), plus controlled irrelevant-evidence distractors and SKILL.md rules I add. Classes: grounded, forced, fabricated, skill violation. No Verizon data. (`MIDSEM_REPORT.md` §5.4)

**Q. How do you know the probe detects real failures, not artefacts?**
Control probes (random-weights model, shuffled labels, bag-of-words), splits by system and fault family, a held-out failure type, and about 200 hand-labelled natural agent failures. (`MIDSEM_REPORT.md` §5.5)

**Q. What are the baselines?**
Output confidence, self-verification, MiniCheck or AlignScore, and an LLM judge.

**Q. What does success look like?**
Probes beat the baselines on AUROC / F1 with good calibration, and in the agent the cascade lowers the false-diagnosis rate on unclear evidence and raises skill compliance without hurting RCA accuracy, at acceptable latency and cost.

## Limits (say these before you are asked)

- The verifier reads a proxy model, not Claude; how well it transfers is measured, not assumed.
- Probe quality depends on labelled data built partly from controlled distractors; natural failures are the check.
- The LLM judge in Stage 3 adds cost for borderline claims.
- The verifier can block or send back a claim; it cannot find a root cause the agent never collected evidence for.
- Remediation stays a dry run behind human approval.

## Status questions to fill before the viva

- Is the ledger in the agent, and what does it log? _[ ]_
- How many RCAEval cases in the pilot, how many claims per class? _[ ]_
- Did middle-layer probes separate supported from forced claims (the go/no-go signal)? _[ ]_
- Which baselines are run so far? _[ ]_
- What slipped from the plan, and the revised dates? _[ ]_
