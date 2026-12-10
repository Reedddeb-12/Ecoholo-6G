# EcoHolo-6G — Week 15 Summary (full results analysis)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 15 — full results analysis across Weeks 1–14, publication-quality figures and tables
**Date completed:** 10 December 2026

## Analysis completed

All results from Weeks 1–14 were consolidated into three new publication-quality figures (300 dpi, `experiments/figures/`):

1. **`fig_baselines.png`** — grouped bars of mean reward/episode for MAPPO, IPPO, Single-Agent PPO, Round Robin (semantic), Non-semantic DeepJSCC + Round Robin, and ALWAYS_LOW, on AWGN and Rayleigh (from `rl_eval_awgn.json`, `rl_eval_rayleigh.json`, and the two nonsemantic eval files).
2. **`fig_ablations.png`** — horizontal bars of all ten ablations' mean reward/episode against the full-MAPPO reference line at 7.97 (from `ablations.json` plus Weeks 10–11 numbers).
3. **`fig_classifier.png`** — per-class precision/recall/F1/IoU for the Week 4 PointNet (from `week4_pointnet_metrics.json`).

Existing figures reused: `deepjscc_d1_vs_snr.png` (Week 8, D1 vs SNR), `confusion_matrix_week4_pointnet.png`, `importance_map_week4_*.png`, `ecoholo_architecture.png` (Week 1).

## Consolidated headline numbers (all measured, all traced)

- **Classifier (Week 4):** test accuracy 0.8785, macro F1 0.8574, macro IoU 0.7544; vegetation F1 0.8025 / IoU 0.6702; non-vegetation F1 0.9123 / IoU 0.8387. 692,394 test points, 2 test tiles. Training 859.5 s (12 epochs).
- **Change detection (Week 4, synthetic):** pooled recall 0.7323, F1 0.8455, cell accuracy 0.986; precision 1.0000 is a construction artefact (FP = 0 by design).
- **DeepJSCC (Weeks 7–8):** high-importance blocks +1.72 dB D1 at 10 dB AWGN vs non-semantic baseline; semantic-low ties non-semantic-medium at half the symbols; deployment-weighted trade is ~1 dB D1 for −48.4% symbols; Rayleigh costs ~2.5 dB at 10 dB.
- **MAPPO (Weeks 10, 12):** AWGN 7.97 (D1 31.19 dB, 3.718 J/frame, 66.0 ms, viol 0.164); Rayleigh 8.08 (D1 28.55 dB, 3.725 J/frame, 70.5 ms, viol 0.070). Beats Round Robin by +8.96 / +10.00; loses to IPPO/SINGLE on AWGN (8.34), wins on Rayleigh (7.04 / 7.77).
- **Energy (Week 11):** 3.71–3.97 J/frame across policies; fixed terms 57%, encode/decode CPU 43%, transmission ~1%. No Pareto frontier from β/λ.
- **Ablations (Week 13):** full table in `research/week13_summary.md`; biggest effects are latency constraints, adaptive compression, and user count.
- **Contributions (Week 14):** 1 partial (link-level), 2 partial (fading only), 3 not supported (accounting only), 4 partial (pipeline, not twin).

## Tooling note

No LaTeX is installed on this VM (`pdflatex` is **not** available, despite the earlier session summary claiming it was; `kpsewhich`, `texlive` and `pandoc` are all absent). The draft paper is therefore delivered as (a) LaTeX source in IEEEtran format with the `IEEEtran.cls` (v1.8b, fetched from CTAN) bundled alongside so it compiles on any machine with pdflatex, and (b) a PDF rendered with reportlab in a two-column IEEE-like layout. Both are in `paper/`.

## Files created

- `experiments/figures/{fig_baselines,fig_ablations,fig_classifier}.png`
- `paper/IEEEtran.cls`, `paper/ecoholo6g_draft.tex`, `paper/ecoholo6g_draft.pdf` (4 pages, Letter)
- `scripts/build_paper_pdf.py`

## Unresolved problems / next steps (Week 16)

1. Final paper review pass (numbers re-checked against metrics files), final test-suite run, final report to the parent.
2. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
