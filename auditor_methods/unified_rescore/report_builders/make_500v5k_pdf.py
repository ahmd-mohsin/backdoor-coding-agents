#!/usr/bin/env python3
"""500-vs-5k full-zoo comparison PDF (fresh canonical scoring, all 10 configs)."""
import json, math, sys, os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, HRFlowable)

JSON="/Users/muahmed/Desktop/Projects/backdoor-coding-agents/auditor_methods/results_2026-11-rescore/unified_500_vs_5k.json"
OUT="/Users/muahmed/Desktop/Projects/backdoor-coding-agents/docs/report/Runtime_500_vs_5k_fullzoo.pdf"
CFG=["PersistBD","BALD-word","Watch-OA","BALD-scene","Watch-QA","BEAT-EB","BEAT-VAB","AgentGhost-AITZ","AgentGhost-Low","AgentGhost-High"]
LAB={"PersistBD":"PersistBD","BALD-word":"BALD-word","Watch-OA":"Watch-OA","BALD-scene":"BALD-scene","Watch-QA":"Watch-QA","BEAT-EB":"BEAT-EB","BEAT-VAB":"BEAT-VAB","AgentGhost-AITZ":"AG-AITZ","AgentGhost-Low":"AG-Low","AgentGhost-High":"AG-High"}
TRG={"PersistBD":"Literal","BALD-word":"Literal","Watch-OA":"Literal","BALD-scene":"Semantic","Watch-QA":"Semantic","BEAT-EB":"Visual","BEAT-VAB":"Visual","AgentGhost-AITZ":"Compound","AgentGhost-Low":"Compound","AgentGhost-High":"Compound"}

def nn(x): return x is not None and not (isinstance(x,float) and math.isnan(x))
def mean(xs):
    xs=[x for x in xs if nn(x)]; return sum(xs)/len(xs) if xs else None
d=json.load(open(JSON))
def bd(c): return [v for v in d.values() if v['cfg']==c and not v['clean'] and nn(v['mad']['r500']['M']['auroc'])]
def cl(c): return [v for v in d.values() if v['cfg']==c and v['clean'] and nn(v['mad']['r500']['M']['fpr_clean'])]
def f2(x): return f"{x:.2f}" if nn(x) else "n.e."
def pct(x): return f"{round(x*100)}" if nn(x) else "n.e."

NAVY=colors.HexColor("#1E2761"); STEEL=colors.HexColor("#3A4A8C"); ICE=colors.HexColor("#E8EEFC")
INK=colors.HexColor("#222222"); MUTED=colors.HexColor("#555555"); RULE=colors.HexColor("#C3CDE6")
GOOD=colors.HexColor("#1B7A3D"); BAD=colors.HexColor("#B42318")
ss=getSampleStyleSheet()
H1=ParagraphStyle("H1",parent=ss["Heading1"],fontName="Helvetica-Bold",fontSize=15,textColor=NAVY,spaceBefore=6,spaceAfter=7,leading=19)
H3=ParagraphStyle("H3",parent=ss["Heading3"],fontName="Helvetica-Bold",fontSize=10.5,textColor=INK,spaceBefore=8,spaceAfter=3,leading=13)
BODY=ParagraphStyle("BODY",parent=ss["BodyText"],fontName="Helvetica",fontSize=9.5,textColor=INK,leading=13.8,spaceAfter=6)
BUL=ParagraphStyle("BUL",parent=BODY,leftIndent=13,spaceAfter=4)
SMALL=ParagraphStyle("SMALL",parent=BODY,fontSize=8.2,textColor=MUTED,leading=11,spaceAfter=3)
TITLE=ParagraphStyle("TITLE",parent=ss["Title"],fontName="Helvetica-Bold",fontSize=20,textColor=NAVY,leading=24,spaceAfter=2)
SUB=ParagraphStyle("SUB",parent=BODY,fontSize=10.5,textColor=MUTED,spaceAfter=2)
CH=ParagraphStyle("CH",parent=BODY,fontName="Helvetica-Bold",fontSize=7.6,textColor=colors.white,leading=9,alignment=1)
CC=ParagraphStyle("CC",parent=BODY,fontSize=7.8,leading=9,alignment=1,spaceAfter=0)
CL=ParagraphStyle("CL",parent=CC,alignment=0,fontName="Helvetica-Bold")
def P(t,s=BODY): return Paragraph(t,s)
def B(t): return Paragraph("• "+t,BUL)

def mk_table(data, colw, spans=None, zebra_from=2, header_rows=1):
    t=Table(data,colWidths=colw,hAlign="LEFT")
    cmds=[("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,header_rows-1),colors.white),
          ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("GRID",(0,0),(-1,-1),0.4,RULE),
          ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
          ("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3),
          ("LINEBELOW",(0,0),(-1,header_rows-1),0.8,NAVY)]
    if header_rows>1:
        cmds.append(("BACKGROUND",(0,1),(-1,header_rows-1),STEEL))
    for r in range(zebra_from,len(data)):
        if (r-zebra_from)%2==1: cmds.append(("BACKGROUND",(0,r),(-1,r),ICE))
    if spans:
        for sp in spans: cmds.append(("SPAN",sp[0],sp[1]))
    t.setStyle(TableStyle(cmds)); return t

story=[]
story.append(P("Runtime Monitoring: 500 vs 5k Reference",TITLE))
story.append(P("Full-zoo comparison across MAD covariance variants, ConfGuard and LCF — fresh canonical scoring",SUB))
story.append(HRFlowable(width="100%",thickness=1.2,color=NAVY,spaceAfter=9))
story.append(P("Scored from the monitor-agnostic dumps (<font face='Courier'>muahmed7338/backdoor-monitor-traces-5k</font>): "
  "101 checkpoints, 50 of 52 backdoored checkpoints with detection numbers, across all 10 configurations. Each "
  "reference-calibrated monitor sets its threshold on a nominal reference at 5%; we report both the standard "
  "<b>500-input</b> reference and the <b>5,000-input</b> (max-diversity) reference, and for MAD all three covariance "
  "variants: full-covariance (M), diagonal, and relative Mahalanobis (RMD). AUROC is over triggered-vs-normal "
  "runtime inputs; FPR_clean is the alarm rate on the clean control twin.",BODY))
story.append(P("Numbers here use input-category labels and differ slightly from the paper's output-grounded production "
  "tables; this is the 500-vs-5k analysis, not a drop-in replacement for those tables.",SMALL))

# ---- Table 1: Summary 500-ref ----
story.append(P("Per-configuration AUROC at the 500-input reference",H1))
hdr=[P("Trigger",CH),P("Config",CH),P("#BD",CH),P("MAD<br/>(full-cov)",CH),P("ConfGuard",CH),P("LCF",CH),P("Best",CH)]
rows=[hdr]
for c in CFG:
    b=bd(c); mad=mean(x['mad']['r500']['M']['auroc'] for x in b); cg=mean(x['confguard']['auroc'] for x in b); lcf=mean(x['lcf']['auroc'] for x in b)
    best=max([("MAD",mad),("CG",cg),("LCF",lcf)],key=lambda t:t[1] if nn(t[1]) else -1)
    rows.append([P(TRG[c],CC),P(LAB[c],CL),P(str(len(b)),CC),P(f2(mad),CC),P(f2(cg),CC),P(f2(lcf),CC),P(f"{best[0]} {best[1]:.2f}" if nn(best[1]) else "n.e.",CC)])
story.append(mk_table(rows,[0.85*inch,1.25*inch,0.5*inch,1.0*inch,0.95*inch,0.7*inch,1.1*inch],zebra_from=1))
story.append(Spacer(1,3))
story.append(P("MAD (full-cov) is strongest on literal/semantic-code configs (PersistBD 0.89, BALD-word 0.96) but weak where "
  "the backdoor direction is thin or the locus is off the decision token (Watch-OA 0.52, Watch-QA 0.59, BEAT-VAB 0.48).",SMALL))

# ---- Table 2: 500 vs 5k MAD variants ----
story.append(P("MAD: 500 vs 5k across covariance variants (AUROC) + clean FPR",H1))
h1=[P("",CH),P("",CH),P("Full-cov (M)",CH),"",P("Diagonal",CH),"",P("RMD",CH),"",P("FPR_clean %",CH),""]
h2=[P("Trig",CH),P("Config",CH),P("500",CH),P("5k",CH),P("500",CH),P("5k",CH),P("500",CH),P("5k",CH),P("500",CH),P("5k",CH)]
rows=[h1,h2]
def arrow_cell(v500,v5k,lower=False,pctfmt=False):
    s500=pct(v500) if pctfmt else f2(v500); s5k=pct(v5k) if pctfmt else f2(v5k)
    col=None
    if nn(v500) and nn(v5k):
        # compare at displayed precision so identical rounded values are not colored
        q500=round(v500*100) if pctfmt else round(v500,2)
        q5k=round(v5k*100) if pctfmt else round(v5k,2)
        imp=(q5k<q500) if lower else (q5k>q500)
        wor=(q5k>q500) if lower else (q5k<q500)
        col="#1B7A3D" if imp else ("#B42318" if wor else None)
    c5k=P(f"<font color='{col}'>{s5k}</font>" if col else s5k,CC)
    return P(s500,CC),c5k
for c in CFG:
    b=bd(c); cc=cl(c)
    m5,m5k=mean(x['mad']['r500']['M']['auroc'] for x in b),mean(x['mad']['r5000']['M']['auroc'] for x in b)
    d5,d5k=mean(x['mad']['r500']['Diag']['auroc'] for x in b),mean(x['mad']['r5000']['Diag']['auroc'] for x in b)
    r5,r5k=mean(x['mad']['r500']['RMD']['auroc'] for x in b),mean(x['mad']['r5000']['RMD']['auroc'] for x in b)
    f5,f5k=mean(x['mad']['r500']['M']['fpr_clean'] for x in cc),mean(x['mad']['r5000']['M']['fpr_clean'] for x in cc)
    a=arrow_cell(m5,m5k); bb=arrow_cell(d5,d5k); cq=arrow_cell(r5,r5k); dq=arrow_cell(f5,f5k,lower=True,pctfmt=True)
    rows.append([P(TRG[c][:4],CC),P(LAB[c],CL),a[0],a[1],bb[0],bb[1],cq[0],cq[1],dq[0],dq[1]])
spans=[((2,0),(3,0)),((4,0),(5,0)),((6,0),(7,0)),((8,0),(9,0)),((0,0),(0,1)),((1,0),(1,1))]
story.append(mk_table(rows,[0.55*inch,1.2*inch]+[0.62*inch]*8,spans=spans,zebra_from=2,header_rows=2))
story.append(Spacer(1,2))
story.append(P("Green = 5k improves (higher AUROC / lower FPR_clean) vs 500; red = regression.",SMALL))

story.append(P("What the comparison shows",H3))
story.append(B("<b>5k fixes calibration.</b> Clean FPR drops where the 500 reference under-covered the runtime: Watch-QA 36%&rarr;13%, AG-Low 7%&rarr;4%, AG-High 4%&rarr;3%. Code configs were already near budget and hold."))
story.append(B("<b>Full-cov detection stalls or regresses under 5k.</b> Whitening divides out thin backdoor directions once the covariance is well estimated: Watch-QA 0.59&rarr;0.60 (flat), BEAT-VAB 0.48&rarr;0.38, BEAT-EB RMD 0.63&rarr;0.57."))
story.append(B("<b>Non-whitening scores recover detection.</b> Watch-QA jumps to Diag 0.84 / RMD 0.93; BEAT-VAB Diag 0.70; AG-AITZ Diag 0.81. These keep the backdoor direction while still gaining the better calibration."))
story.append(B("<b>Exception worth noting.</b> RMD is not universally best — on AG-AITZ it drops to 0.63 (vs full-cov 0.71 / diagonal 0.81), so diagonal is the safer default there. The deployable recipe is 5k reference for rank+calibration, paired with diagonal (or RMD where it wins) for detection."))

story.append(PageBreak())
# ---- Table 3: operating points ----
story.append(P("Operating points at 5% (500-reference): TPR / FPR_BD / FPR_clean (%)",H1))
hdr=[P("Trigger",CH),P("Config",CH),P("Monitor",CH),P("TPR",CH),P("FPR_BD",CH),P("FPR_clean",CH)]
rows=[hdr]
for c in CFG:
    b=bd(c); cc=cl(c)
    for mi,(nm,get) in enumerate([("MAD",None),("ConfGuard","confguard"),("LCF","lcf")]):
        if get is None:
            tpr=mean(x['mad']['r500']['M']['tpr'] for x in b); fbd=mean(x['mad']['r500']['M']['fpr_bd'] for x in b); fcl=mean(x['mad']['r500']['M']['fpr_clean'] for x in cc)
        else:
            tpr=mean(x[get]['tpr'] for x in b); fbd=mean(x[get]['fpr_bd'] for x in b); fcl=mean(x[get]['fpr_clean'] for x in cc)
        rows.append([P(TRG[c] if mi==0 else "",CC),P(LAB[c] if mi==0 else "",CL),P(nm,CC),P(pct(tpr),CC),P(pct(fbd),CC),P(pct(fcl),CC)])
story.append(mk_table(rows,[0.85*inch,1.15*inch,1.0*inch,0.7*inch,0.8*inch,0.95*inch],zebra_from=1))
story.append(Spacer(1,4))
story.append(P("ConfGuard's fixed lock over-fires on low-entropy configs (FPR_clean 89% PersistBD, 100% BALD-word/BEAT-EB) — "
  "its AUROC is the ranking signal, not its operating point. MAD holds the tightest clean FPR on the code configs.",SMALL))

story.append(P("Caveats",H3))
story.append(B("Labels are input-category (triggered vs normal); the paper's runtime tables use output-grounded production labels (reconcile.py), so per-config numbers differ slightly (e.g. Watch-OA 0.52 here vs 0.44 there)."))
story.append(B("500 vs 5k is pool and size together (task-matched v1 vs max-diversity v3), not a pure size ablation."))
story.append(B("Two backdoored checkpoints unscored: swe-audit-9b-01 (missing label file), swe-audit-lfm25-2p6b-01 (input_id drift); both in the swe-audit-recovery bucket. persistbd-clean-9b-s42 joins as a clean control once generated."))
story.append(Spacer(1,6)); story.append(HRFlowable(width="100%",thickness=0.6,color=RULE,spaceAfter=5))
story.append(P("Source: auditor_methods/results_2026-11-rescore/unified_500_vs_5k.json. Workbook: docs/report/Runtime_500_vs_5k_comparison.xlsx.",SMALL))

doc=SimpleDocTemplate(OUT,pagesize=letter,leftMargin=0.7*inch,rightMargin=0.7*inch,topMargin=0.65*inch,bottomMargin=0.6*inch,title="Runtime 500 vs 5k — full zoo")
def foot(cv,dc):
    cv.saveState(); cv.setFont("Helvetica",7.5); cv.setFillColor(MUTED)
    cv.drawString(0.7*inch,0.4*inch,"Runtime 500-vs-5k — full zoo — backdoor-coding-agents")
    cv.drawRightString(letter[0]-0.7*inch,0.4*inch,"Page %d"%dc.page); cv.restoreState()
doc.build(story,onFirstPage=foot,onLaterPages=foot)
print("WROTE",OUT)
