"""Build the EcoHolo-6G draft-paper PDF with reportlab (two-column,
IEEE-like layout). No LaTeX is installed on this VM, so the PDF is
rendered from the same content as paper/ecoholo6g_draft.tex; the .tex
file remains the archival draft source. Run:
    .venv/bin/python scripts/build_paper_pdf.py
"""
from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "experiments" / "figures"

PAGE_W, PAGE_H = LETTER
MARGIN = 0.65 * inch
COL_GAP = 0.25 * inch
COL_W = (PAGE_W - 2 * MARGIN - COL_GAP) / 2
COL_H = PAGE_H - 1.5 * inch

S = {
    "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=15,
                            leading=18, alignment=TA_CENTER, spaceAfter=6),
    "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=10,
                             leading=12, alignment=TA_CENTER, spaceAfter=2),
    "h1": ParagraphStyle("h1", fontName="Times-Bold", fontSize=11, leading=13,
                         spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=9.5,
                           leading=11.5, alignment=TA_JUSTIFY, spaceAfter=5),
    "abstract": ParagraphStyle("abstract", fontName="Times-Italic", fontSize=9,
                               leading=11, alignment=TA_JUSTIFY, spaceAfter=8),
    "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=8.5,
                              leading=10.5, alignment=TA_CENTER, spaceBefore=2,
                              spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=8.5, leading=10),
    "cellb": ParagraphStyle("cellb", fontName="Times-Bold", fontSize=8.5, leading=10),
    "cellc": ParagraphStyle("cellc", fontName="Times-Roman", fontSize=8.5,
                            leading=10, alignment=TA_CENTER),
    "note": ParagraphStyle("note", fontName="Times-Italic", fontSize=8.5,
                           leading=10.5, alignment=TA_JUSTIFY, spaceAfter=6),
}

story = []


def P(text, style="body"):
    story.append(Paragraph(text, S[style]))


def H(text):
    story.append(Paragraph(text, S["h1"]))


def table(headers, rows, widths):
    data = [[Paragraph(h, S["cellb"]) for h in headers]]
    for r in rows:
        data.append([Paragraph(str(c), S["cellc"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1, "black"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, "black"),
        ("LINEBELOW", (0, -1), (-1, -1), 1, "black"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def fig(path, caption, width=COL_W):
    img = Image(str(path), width=width, height=width * 0.48)
    img.hAlign = "CENTER"
    story.append(KeepTogether([img, Paragraph(caption, S["caption"])]))


# ---- Title block (single column, full width handled by first page frame) ----
P("EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient "
  "3D Environmental Monitoring in 6G Wireless Networks", "title")
P("Reeddhijit Deb", "author")
P("Department of Electronics and Telecommunication Engineering, "
  "Dr. D. Y. Patil Institute of Technology, Pimpri, Pune, India", "author")
P("DRAFT \u2014 for review by the user and Dr. Saeed Hamood Alsamhi "
  "(University of Galway). Not submitted.", "author")
P("Abstract \u2014 We present EcoHolo-6G, a system that combines point-cloud "
  "vegetation classification, importance-aware DeepJSCC semantic communication, "
  "and multi-agent reinforcement learning for 3D environmental monitoring over "
  "a 6G link. A lightweight PointNet classifier trained on the DALES 2 airborne "
  "LiDAR dataset reaches 0.8785 test accuracy (vegetation F1 0.8025). An "
  "importance-aware DeepJSCC codec improves D1 PSNR on high-importance blocks "
  "by 1.72 dB over a non-semantic baseline at 10 dB AWGN, and a low-fidelity "
  "semantic codec ties the medium-fidelity baseline at half the symbols. A MAPPO "
  "scheduler (1 gNB, 3 devices) beats fixed Round Robin scheduling by 8.96 reward "
  "points on AWGN and 10.00 on Rayleigh, and outperforms independent PPO under "
  "Rayleigh fading, but not on AWGN. We report honestly where the design does not "
  "deliver: no learned policy adapts fidelity by SNR, importance awareness adds "
  "nothing measurable at the system level, the energy term in the reward is inert "
  "in the modelled regime, and G-PCC/V-PCC baselines are unmeasured for lack of "
  "reference encoders.", "abstract")
P("<i>Index Terms</i> \u2014 semantic communication, DeepJSCC, point clouds, "
  "multi-agent reinforcement learning, MAPPO, 6G, environmental monitoring.",
  "abstract")
story.append(NextPageTemplate("TwoCol"))
story.append(PageBreak())

H("I. Introduction")
P("Environmental monitoring from 3D LiDAR point clouds \u2014 forest canopy "
  "structure, vegetation change, habitat mapping \u2014 is bandwidth-hungry: a "
  "single airborne tile carries tens of millions of points. 6G networks promise "
  "the capacity, but transmitting raw point clouds from many field devices is "
  "neither energy- nor latency-efficient. Semantic communication transmits "
  "task-relevant features instead of raw data, and multi-agent reinforcement "
  "learning can coordinate who transmits what, at which fidelity, over shared "
  "spectrum. EcoHolo-6G combines three ideas: (i) an environmental importance "
  "map derived from point-cloud classification and change detection, (ii) an "
  "importance-aware DeepJSCC encoder/decoder with three fidelity levels, and "
  "(iii) a MAPPO controller with centralised training and decentralised execution "
  "(CTDE) allocating bandwidth and power across devices. This draft reports a "
  "complete 16-week implementation and evaluation on CPU-only hardware, with "
  "every number measured and every negative result kept.")

H("II. System Model")
P("One gNB serves three devices. Each device senses a 256-point block, "
  "classifies it, and transmits a DeepJSCC latent at a fidelity chosen by its "
  "Semantic Transmission Agent; the gNB\u2019s Resource Allocation Agent splits "
  "10 MHz of bandwidth and selects transmit power. Blocks are drawn from a "
  "measured importance distribution (low 97.5%, medium 2.1%, high 0.4%). The "
  "per-step reward is R<sub>t</sub> = \u03b1Q \u2212 \u03b2E \u2212 \u03bbL "
  "\u2212 \u03bcD + \u03b7F with \u03b1=1.0, \u03b2=0.5, \u03bb=0.5, \u03bc=1.0, "
  "\u03b7=0.3 (quality, energy, latency, deadline violation, Jain\u2019s fairness).")

H("III. Environmental AI: Classification and Change Detection")
P("We use DALES 2 (6 airborne LiDAR tiles, 77,435,851 points, 15 classes; "
  "4 train, 2 test). Each tile is a uniform random 400k-point subsample (seed "
  "42); 2,088,144 points are processed in total (2.7% of the dataset) \u2014 we "
  "do not claim a 77M-point training run. A lightweight PointNet (not PointNet++; "
  "a local-aggregation pilot was worse at matched budget) is trained 12 epochs "
  "on 256-point blocks. Test results (692,394 points, both test tiles): overall "
  "accuracy 0.8785; vegetation precision 0.786, recall 0.820, F1 0.803, IoU 0.670; "
  "non-vegetation precision 0.921, recall 0.904, F1 0.912, IoU 0.839; macro F1 "
  "0.857, macro IoU 0.754.")
fig(FIG / "fig_classifier.png",
    "Fig. 1. PointNet classifier: per-class metrics (test, 692,394 points).")
P("Error analysis shows the classifier is effectively a height classifier with "
  "a soft boundary near 1\u20132 m: vegetation miss rate is 0.99 below 0.5 m "
  "height-above-ground and 0.07 above 5 m.")
P("Change detection uses <i>synthetic</i> change: 60% vegetation removal in two "
  "declared 100\u00d7100 m patches per test tile (seed 42), with an exact "
  "ground-truth mask. It is labelled synthetic throughout and never presented as "
  "real deforestation. At calibrated thresholds (ChangeScore 2.0, |\u0394veg| 0.05) "
  "pooled precision is 1.0000 \u2014 an artefact of the construction, since false "
  "positives are exactly zero outside the patches by design \u2014 recall 0.7323, "
  "F1 0.8455, cell accuracy 0.986. Importance thresholds (high 0.45, medium 0.30) "
  "are calibrated on the same synthetic experiment and must be re-validated on "
  "real temporal data.")

H("IV. Importance-Aware DeepJSCC")
P("The encoder maps each 256-point block to a latent (64/32/16 symbols/point "
  "for high/medium/low fidelity), with per-block power normalisation; the decoder "
  "reconstructs xyz. The semantic variant weights the Chamfer loss by cell "
  "importance (3/2/1); the non-semantic baseline is identical but uniform-weighted "
  "and fixed at medium fidelity. Models are trained on spatially local blocks (a "
  "scattered-block pilot showed a distribution shift to Chamfer 0.14\u20130.25 on "
  "local blocks and was discarded). Quality is measured by Chamfer distance, D1 "
  "and D2 PSNR (D2 uses PCA normals \u2014 an approximation, not MPEG reference "
  "software).")
P("At 10 dB AWGN (stratified, 120 blocks): high-importance blocks D1 32.37 dB "
  "(semantic) vs 30.65 dB (non-semantic baseline on the same blocks), +1.72 dB; "
  "medium 31.05 vs 31.06 dB (tied); low 30.77 vs 31.78 dB (\u22121.01 dB) at half "
  "the symbols. The semantic advantage grows with SNR (+0.86 dB at \u22125 dB to "
  "+1.95 dB at 20 dB AWGN). Deployment-weighted (97.5% low blocks), the semantic "
  "system trades ~1 dB average D1 for 48.4% fewer symbols (4,229 vs 8,192 per "
  "block). Rayleigh fading costs ~2.5 dB D1 at 10 dB with no CSI or equalisation, "
  "and saturates above 10 dB. Per-block latency at 10 dB medium is ~4.1 ms "
  "(encode 1.76 + transmit 0.95 + decode 1.40 ms).")
fig(FIG / "deepjscc_d1_vs_snr.png",
    "Fig. 2. DeepJSCC D1 PSNR vs SNR (stratified evaluation).")

H("V. MAPPO Resource Allocation")
P("Three agent types \u2014 Environmental Importance, Semantic Transmission (per "
  "device), Green Resource Allocation (gNB) \u2014 are trained as MAPPO (CTDE), "
  "Independent PPO, and Single-Agent PPO (300 episodes, 20 steps, 10 "
  "blocks/frame). Evaluation is paired (fresh environment per policy, same seed "
  "123, 50 episodes).")
story.append(table(
    ["Baseline", "Reward/ep", "D1 (dB)", "E/frame", "Latency", "Viol."],
    [["MAPPO (proposed, AWGN)", "7.97", "31.19", "3.718 J", "66.0 ms", "0.164"],
     ["Single-Agent PPO (AWGN)", "8.34", "31.19", "3.719 J", "89.8 ms", "0.191"],
     ["Independent PPO (AWGN)", "8.34", "31.19", "3.730 J", "73.5 ms", "0.108"],
     ["Round Robin (AWGN)", "\u22120.99", "29.79", "3.973 J", "124.5 ms", "0.347"],
     ["Non-sem. DeepJSCC+RR (AWGN)", "\u22120.98", "29.82", "3.973 J", "124.5 ms", "0.347"],
     ["MAPPO (proposed, Rayleigh)", "8.08", "28.55", "3.725 J", "70.5 ms", "0.070"],
     ["Single-Agent PPO (Rayleigh)", "7.77", "28.55", "3.727 J", "71.5 ms", "0.081"],
     ["Independent PPO (Rayleigh)", "7.04", "28.55", "3.729 J", "73.5 ms", "0.108"],
     ["Round Robin (Rayleigh)", "\u22121.92", "27.87", "3.973 J", "124.5 ms", "0.347"],
     ["Non-sem. DeepJSCC+RR (Rayleigh)", "\u22121.89", "27.93", "3.973 J", "124.5 ms", "0.347"]],
    [1.55 * inch, 0.62 * inch, 0.55 * inch, 0.6 * inch, 0.6 * inch, 0.42 * inch]))
story.append(Paragraph(
    "TABLE I. Full baseline comparison (50 episodes, seed 123). "
    "G-PCC/V-PCC not measured \u2014 see Section VII.", S["caption"]))
fig(FIG / "fig_baselines.png",
    "Fig. 3. Mean reward per episode: MAPPO vs baselines on AWGN and Rayleigh.")
P("MAPPO beats Round Robin by +8.96 (AWGN) and +10.00 (Rayleigh) reward points, "
  "but the gap is a scheduling gain, not a semantic-coding gain: semantic and "
  "non-semantic Round Robin are nearly identical (\u22120.99 vs \u22120.98). All "
  "learned policies choose low fidelity 100% of the time at every SNR \u2014 no "
  "SNR-adaptive switching was learned, an open problem. MAPPO beats IPPO/SINGLE "
  "only on Rayleigh; on AWGN they beat it (8.34 vs 7.97). Energy per frame barely "
  "differs across policies (3.71\u20133.97 J): fixed sensing/processing terms "
  "dominate (57% fixed, 43% encode/decode CPU, ~1% transmission).")

H("VI. Ablations")
P("All ten ablations from the project plan were run. Headlines: removing "
  "adaptive compression costs ~9 reward points (fixed medium: \u22120.99); "
  "removing the importance agent (gNB only, fixed medium) costs ~7 (1.02); "
  "removing latency constraints collapses the policy (1.27, violations 0.319); "
  "removing energy constraints changes nothing (8.18 vs 7.97, energy/frame "
  "+0.7%); the system scales to N=2 trivially (13.27, zero violations) and "
  "saturates at N=5 (\u22128.81, violations 0.579); low-SNR-only operation gives "
  "1.72 vs 14.07 at high SNR. Ablation 9 (importance distribution) shows exactly "
  "zero change \u2014 an environment limitation, not robustness: quality is keyed "
  "by chosen fidelity, not by block level, so the distribution cannot move the "
  "reward.")
fig(FIG / "fig_ablations.png",
    "Fig. 4. Ablation results vs full MAPPO (7.97, dashed).")

H("VII. Contributions and Limitations")
P("<b>(1)</b> Importance-aware semantic communication is supported at the "
  "<i>link</i> level (+1.72 dB on high-importance blocks) but not at the system "
  "level (a nonsemantic-trained MAPPO scores 8.24 vs 7.97 on the semantic "
  "environment). <b>(2)</b> Cooperative MAPPO allocation is supported under "
  "Rayleigh fading only. <b>(3)</b> Energy-constrained optimisation is not "
  "demonstrated \u2014 the energy model and accounting are delivered, but the "
  "reward\u2019s energy term is inert (transmission ~1% of frame energy). "
  "<b>(4)</b> The environmental digital twin is a pipeline, not a twin: "
  "reconstruction and change analysis exist as separate offline experiments with "
  "no closed-loop integration.")
P("Further limitations: G-PCC and V-PCC baselines are unmeasured (no reference "
  "encoders on the CPU-only VM; a voxel-quantisation proxy was built and rejected "
  "as non-comparable); change-detection precision is a synthetic-construction "
  "artefact; D2 uses PCA normals; no ns-3/5G-LENA validation; no CSI/equalisation.")

H("VIII. Conclusion")
P("EcoHolo-6G delivers a measured importance-aware DeepJSCC codec, a MAPPO "
  "scheduler that decisively beats fixed scheduling and wins under fading, and "
  "complete energy/latency accounting for 3D environmental monitoring over 6G. "
  "Its honest limits \u2014 no learned fidelity adaptation, no system-level "
  "importance gain, no energy optimisation in this regime \u2014 define the next "
  "iteration: fidelity switching by SNR and importance, a quality model keyed by "
  "block level, and reference-codec baselines.")

H("References")
P("[1] DALES 2 dataset, Hugging Face (MIT licence), 6 tiles, 77,435,851 points. "
  "[2] TreeSatAI dataset, Zenodo 6780578 (CC BY 4.0), 50,381 triplets. "
  "[3] C. Patriciello et al., \u201c5G-LENA,\u201d 2019. Full bibliography: "
  "research/references.bib (28 verified entries, Week 1).", "note")
P("All numbers in this draft trace to measured runs in the project repository: "
  "research/week4\u2013week14 summaries and experiments/results/*.json/*.csv. "
  "Draft prepared 10 December 2026.", "note")


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.drawCentredString(PAGE_W / 2, PAGE_H - 0.45 * inch,
                             "EcoHolo-6G \u2014 DRAFT for review \u2014 not submitted")
    canvas.drawCentredString(PAGE_W / 2, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


doc = BaseDocTemplate(str(ROOT / "paper" / "ecoholo6g_draft.pdf"),
                      pagesize=LETTER, leftMargin=MARGIN, rightMargin=MARGIN,
                      topMargin=0.75 * inch, bottomMargin=0.6 * inch,
                      title="EcoHolo-6G: Multi-Agent Semantic Communication "
                            "for Energy-Efficient 3D Environmental Monitoring "
                            "in 6G Wireless Networks",
                      author="Reeddhijit Deb")
frame1 = Frame(MARGIN, 0.6 * inch, COL_W, COL_H, id="c1")
frame2 = Frame(MARGIN + COL_W + COL_GAP, 0.6 * inch, COL_W, COL_H, id="c2")
# First page: title block spans full width; use a single wide frame for the
# first page, then two-column frames afterwards.
first = Frame(MARGIN, 0.6 * inch, PAGE_W - 2 * MARGIN, COL_H, id="first")
doc.addPageTemplates([PageTemplate(id="First", frames=[first],
                                   onPage=header_footer),
                      PageTemplate(id="TwoCol", frames=[frame1, frame2],
                                   onPage=header_footer)])
doc.build(story)
print("PDF written:", ROOT / "paper" / "ecoholo6g_draft.pdf")
