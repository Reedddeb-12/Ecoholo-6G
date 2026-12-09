# EcoHolo-6G — Week 1 Summary (Phase 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 1 of Phase 1 (Weeks 1–3) — literature review and research gap identification
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, Insight Centre for Data Analytics, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` (21 sections) — its problem statement (6 requirements), 3 motivations, 9 objectives, 6 modules, 4-layer architecture, mathematical formulation, 10-stage methodology, technology stack, experimental setup, 7 baselines, evaluation metrics, 10 ablations, 4 contributions (with the novelty-validation caveat), 16-week timeline, limitations and future scope were followed exactly and not re-invented.

## Completed tasks

1. **Literature search and verification (28 papers).** Searched IEEE Xplore, ScienceDirect, Springer, ACM Digital Library, MDPI and arXiv across the five domains. Every paper's bibliographic details were verified against the Crossref API or the arXiv API before inclusion; abstracts/findings were taken from the paper's abstract and, where openly accessible, the full text. Details not available in accessible text are marked "not reported in accessible text" rather than guessed.
2. **Literature review written** (`literature_review.md`) — per-domain sections with all 28 papers, a synthesis paragraph per domain, and a cross-domain synthesis.
3. **Comparison table built** (`literature_comparison.csv`) — one row per paper, all 12 fields (title, authors, year, venue, DOI/URL, objective, methodology, dataset, metrics, findings, limitations, relevance).
4. **Research gaps identified** (`research_gap.md`) — 5 gaps, each naming the specific papers that leave it open and stating what would count as evidence the gap is real.
5. **Research problem and objectives written** (`research_problem.md`, `research_objectives.md`) — exact formulations from the project report (Section 3 problem statement with its 6 requirements; Section 4 motivations; Section 5 primary objective + 9 specific objectives), each objective tied to gap(s) and problem requirement(s), with an objective–gap traceability table.
6. **Preliminary methodology written** (`preliminary_research_methodology.md`, identical copy `methodology.md`) — 10-stage methodology with Stages 1–3 as Phase 1 and Stages 4–10 marked as future work; mathematical formulation (objective J, constraints, E_total, L_total, reward R_t, Lagrangian MAPPO); technology stack; experimental setup (1 gNB, 3 devices); 7 baselines; evaluation metrics; 10 ablations; limitations; 16-week timeline. Reproducibility seed 42 recorded.
7. **References compiled** (`references.bib`) — valid BibTeX for all 28 papers (brace balance checked, 28 unique keys, every entry has author/title/year).
8. **System architecture diagram drawn** (`ecoholo_architecture.png`, matplotlib only, 200 dpi, 2808×1734 px) — four layers, six modules in sequence, three-agent CTDE/MAPPO controller interacting with the semantic encoder and the gNB resource allocator, UAV-based (including tethered-UAV) LiDAR sensing layer, DeepJSCC encoder/decoder, 6G channel (AWGN + Rayleigh), environmental digital twin + importance map, energy accounting strip (E_total, L_total, R_t, constraints), feedback loop. Copied identically to `experiments/figures/ecoholo_architecture.png`.

## Actual outputs

- **Paper count per domain:** A. Semantic communication: 6; B. Holographic-type communication / 3D point-cloud communication: 6; C. Green 6G: 5; D. Multi-agent reinforcement learning: 4; E. Environmental AI: 7. **Total: 28 papers** (requirement: at least 20). Years 2017–2026; 24 of 28 from 2019–2026; 4 foundational papers from 2017–2019.
- **Gaps:** 5 (requirement: at least 3) — see `research_gap.md`.
- **Files created:** 10 files (9 under `research/`, 1 copy under `experiments/figures/`). No other project folder was touched; no Mumbai air-quality data, results or files were used in EcoHolo-6G.

## Tests run

- **BibTeX validation (scripted):** brace balance 0, 28 entries, 28 unique keys, every entry has author/title/year — passed.
- **CSV validation (scripted):** 29 rows including header, 14 columns on every row — passed.
- **Methodology copy check:** `cmp preliminary_research_methodology.md methodology.md` — identical — passed.
- **Diagram copy check:** `cmp` of the two PNG copies — identical — passed.
- **Diagram visual check:** rendered PNG inspected; label/arrow overlaps found in v1 were fixed (layer labels, control-arrow lanes, feedback route, bottom-strip overflow) and the final version re-inspected.
- **No other tests applicable.** No code was built or executed beyond the deliverable-generation scripts (CSV/BibTeX generation, diagram rendering); no experiments, no model training, no dataset downloads in Week 1. Stated honestly per the brief: no other tests were applicable.

## Unresolved problems

1. **8iVFB dataset paper unverifiable — excluded from the review.** The project report lists 8iVFB as a candidate dataset, but no peer-reviewed paper record for it could be located (Crossref title searches returned unrelated papers; a guessed ACM DOI resolved to a different paper). It is not counted among the 28 papers. If 8iVFB is used in Stage 2, it should be cited from its project page, not from a paper.
2. **No temporally paired 3D environmental dataset exists in the reviewed literature.** DALES and SensatUrban are single-period; SemanticKITTI is temporal but urban/driving. Stage 2 must resolve this (synthetic change generation, sequence pairing, or Sentinel-based temporal source) — see `preliminary_research_methodology.md`, Stage 2, and research gap (d).
3. **Limited accessible text for two papers.** Cui et al. 2023 (C5): only the title, authors, venue and the opening of the abstract were accessible; quantitative results, dataset and algorithm details are marked "not reported in accessible text". Wang et al. 2026 (B6) and several IEEE papers: findings are from the abstract/accessible summary only (full texts paywalled). The review says so explicitly where it applies.
4. **API rate limits encountered.** Semantic Scholar and OpenAlex APIs returned HTTP 429 (shared-IP budget exhausted) during verification; neither was used further. All verifications were completed through Crossref, arXiv and publisher/open-access pages.
5. **Candidate DOIs corrected during verification** (wrong DOIs found and fixed, not included): Gündüz et al. JSAC tutorial; Bourtsoulatze et al. venue (IEEE TCCN, not TCOM); Clemm et al. HTC DOI; Alsamhi smart-dust survey DOI (does not exist in Crossref — paper not included); DALES and SemanticKITTI DOIs first guessed resolved to different papers and were corrected. A low-quality 2026 journal result for a MARL-energy title search was rejected on venue quality grounds.
6. **No meeting with Dr. Alsamhi is confirmed.** Nothing has been sent to him; all Week 1 material is draft-only pending the user's approval.

## Next week's plan (Week 2)

1. **Dataset selection (Stage 2):** evaluate DALES, SensatUrban, TreeSatAI, SemanticKITTI (and the 8iVFB project page) against the report's criteria — environmental relevance, data format, annotation availability, temporal coverage, suitability — and record the selection decision with reasons.
2. **Resolve the temporal-pairing problem (gap (d)):** decide the change-detection data strategy (synthetic change, sequence pairing, or Sentinel-based temporal source) before Stage 3 modelling begins.
3. **Begin dataset preprocessing (Stage 2/3):** download the selected dataset(s), run noise removal / voxel downsampling / normalisation with seed 42, and document the preprocessing configuration.
4. **User decisions needed:** (a) confirm the Week 1 deliverables are suitable to present to Dr. Alsamhi; (b) confirm the dataset shortlist direction (aerial LiDAR-first via DALES, or multi-sensor via TreeSatAI/Sentinel) before downloads begin.
