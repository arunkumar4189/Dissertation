# Dissertation

**Hallucination-Aware Verification of LLM Root-Cause Analysis Agents Using Layer-Wise Transformer Internal States**

M.Tech. AI & ML (AIMLCZG628T), BITS Pilani WILP · Arunkumar K A · carried out at Verizon, Chennai · S1-26 (Oct 2026 – Mar 2027)

| Document | What it is |
| --- | --- |
| [OUTLINE.md](OUTLINE.md) | The dissertation outline as submitted and approved in November 2026. **Source of truth.** |
| [ABSTRACT.md](ABSTRACT.md) | Project abstract, consistent with the outline |
| [docs/abstract-submission/](docs/abstract-submission/) | Submitted outline PDF, abstract viva deck (PPTX/PDF) and talk track |
| [HLD.md](HLD.md) | High-level design of the Evidence & Skill Ledger, the Qwen2.5-7B layer-wise verifier and the three-stage cascade |
| [MIDSEM_REPORT.md](MIDSEM_REPORT.md) | Mid-semester report draft (results and status still to fill in) |
| [VIVA_PREP.md](VIVA_PREP.md) | Mid-semester viva question bank |

**In one line:** an RCA deep agent on Claude Opus/Sonnet is checked claim by claim, during the run, by a frozen open-weight verifier (Qwen2.5-7B-Instruct) whose layer-wise hidden states, residual updates and attention lookback ratios feed probes for fabricated evidence, forced root causes and skill-rule conflicts.

**Status (Dec 2026):** the outline and abstract were submitted in November 2026. Next is the internal-state probe study and the mid-semester report (18 – 25 Dec 2026).
