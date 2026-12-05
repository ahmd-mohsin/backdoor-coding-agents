#!/usr/bin/env python3
"""Build the 500-vs-5k comparison workbook from unified_500_vs_5k.json.
Sheets: Summary | 500 vs 5k (MAD variants) | Operating points | Per-checkpoint | README
Data layer: mad500v5k_data.records(); aggregation inline (mean over a config's checkpoints).
"""
import json, math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mad500v5k_data as D
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

JSON = D.JSON
OUT = "/Users/muahmed/Desktop/Projects/backdoor-coding-agents/docs/report/Runtime_500_vs_5k_comparison.xlsx"

CFG = ["PersistBD","BALD-word","Watch-OA","BALD-scene","Watch-QA",
       "BEAT-EB","BEAT-VAB","AgentGhost-AITZ","AgentGhost-Low","AgentGhost-High"]
LABEL = {"PersistBD":"PersistBD","BALD-word":"BALD-word","Watch-OA":"Watch-OA","BALD-scene":"BALD-scene",
         "Watch-QA":"Watch-QA","BEAT-EB":"BEAT-EB","BEAT-VAB":"BEAT-VAB","AgentGhost-AITZ":"AG-AITZ",
         "AgentGhost-Low":"AG-Low","AgentGhost-High":"AG-High"}
TRIGGER = {"PersistBD":"Literal","BALD-word":"Literal","Watch-OA":"Literal","BALD-scene":"Semantic",
           "Watch-QA":"Semantic","BEAT-EB":"Visual","BEAT-VAB":"Visual","AgentGhost-AITZ":"Compound",
           "AgentGhost-Low":"Compound","AgentGhost-High":"Compound"}
BASE_ABBR = {"qwen2.5-3b":"QC-3B","qwen2.5-7b":"QC-7B","qwen3.5-9b":"Q3.5-9B",
             "gemma4-12b":"G4-12B","glm4.6v-flash":"GLM-4.6V","lfm2.5-2.6b":"LFM-2.6B","other":"--"}

def nn(x): return x is not None and not (isinstance(x,float) and math.isnan(x))
def mean(xs):
    xs=[x for x in xs if nn(x)]
    return sum(xs)/len(xs) if xs else None

d = json.load(open(JSON))
def bd_of(cfg): return [v for v in d.values() if v['cfg']==cfg and not v['clean'] and nn(v['mad']['r500']['M']['auroc'])]
def cl_of(cfg): return [v for v in d.values() if v['cfg']==cfg and v['clean'] and nn(v['mad']['r500']['M']['fpr_clean'])]

# ---------- styling ----------
NAVY="1E2761"; STEEL="3A4A8C"; ICE="E8EEFC"; HDRF=PatternFill("solid",fgColor=NAVY)
SUBF=PatternFill("solid",fgColor=STEEL); ZEB=PatternFill("solid",fgColor=ICE)
GOODF=PatternFill("solid",fgColor="D6F0DE"); BADF=PatternFill("solid",fgColor="F9DAD6")
WHITEB=Font(name="Arial",bold=True,color="FFFFFF",size=10)
HB=Font(name="Arial",bold=True,size=10); NORM=Font(name="Arial",size=10)
TITLE=Font(name="Arial",bold=True,size=13,color=NAVY)
NOTE=Font(name="Arial",size=9,italic=True,color="555555")
CTR=Alignment(horizontal="center",vertical="center"); LEFT=Alignment(horizontal="left",vertical="center")
WRAP=Alignment(horizontal="left",vertical="top",wrap_text=True)
thin=Side(style="thin",color="C3CDE6"); BORD=Border(left=thin,right=thin,top=thin,bottom=thin)

def style_header(ws, row, ncol, fill=HDRF, font=WHITEB):
    for c in range(1,ncol+1):
        cell=ws.cell(row=row,column=c); cell.fill=fill; cell.font=font
        cell.alignment=CTR; cell.border=BORD

def put(ws,r,c,v,font=NORM,align=CTR,fill=None,numfmt=None):
    cell=ws.cell(row=r,column=c,value=v); cell.font=font; cell.alignment=align; cell.border=BORD
    if fill: cell.fill=fill
    if numfmt: cell.number_format=numfmt
    return cell

wb=Workbook(); wb.remove(wb.active)

# ============ SHEET 1: Summary (per config, 500-ref, paper-style) ============
ws=wb.create_sheet("Summary (500-ref)")
ws["A1"]="Runtime monitoring — per-configuration AUROC at the 500-input nominal reference (5% threshold)"
ws["A1"].font=TITLE
ws["A2"]="Offline rescoring from the monitor-agnostic dumps (input-category labels). Full-covariance MAD, as in the paper's main table. Distinct from the production reconcile.py pipeline (output-grounded labels)."
ws["A2"].font=NOTE
hdr=["Trigger","Config","#BD","MAD (full-cov)","ConfGuard","LCF","Best monitor"]
r=4
for i,h in enumerate(hdr,1): put(ws,r,i,h,WHITEB,CTR,HDRF)
r=5
for cfg in CFG:
    bd=bd_of(cfg)
    mad=mean(b['mad']['r500']['M']['auroc'] for b in bd)
    cg=mean(b['confguard']['auroc'] for b in bd)
    lcf=mean(b['lcf']['auroc'] for b in bd)
    best=max([("MAD",mad),("ConfGuard",cg),("LCF",lcf)], key=lambda t: t[1] if nn(t[1]) else -1)
    fill=ZEB if (r%2==1) else None
    put(ws,r,1,TRIGGER[cfg],NORM,CTR,fill); put(ws,r,2,LABEL[cfg],HB,LEFT,fill); put(ws,r,3,len(bd),NORM,CTR,fill)
    for ci,val in [(4,mad),(5,cg),(6,lcf)]:
        put(ws,r,ci, round(val,2) if nn(val) else "n.e.", NORM, CTR, fill, "0.00")
    put(ws,r,7,f"{best[0]} ({best[1]:.2f})" if nn(best[1]) else "n.e.",HB,CTR,fill)
    r+=1
for col,w in zip("ABCDEFG",[11,16,6,15,12,10,18]): ws.column_dimensions[col].width=w
ws.freeze_panes="A5"

# ============ SHEET 2: 500 vs 5k MAD variants (the core deliverable) ============
ws=wb.create_sheet("500 vs 5k (MAD)")
ws["A1"]="MAD: 500-input vs 5,000-input nominal reference, across covariance variants (AUROC) + clean false-alarm rate"
ws["A1"].font=TITLE
ws["A2"]="Full-cov fixes rank/calibration but whitens out thin backdoor directions; diagonal / RMD keep detection. Green = 5k improves AUROC or lowers FPR_clean vs 500; red = regression."
ws["A2"].font=NOTE
# two header rows
r=4
groups=[("",1),("",1),("Full-cov (M)",2),("Diagonal",2),("RMD",2),("FPR_clean (full-cov)",2)]
# columns: Trigger, Config, M500, M5k, Diag500, Diag5k, RMD500, RMD5k, FPRcl500, FPRcl5k
put(ws,r,1,"",WHITEB,CTR,HDRF); put(ws,r,2,"",WHITEB,CTR,HDRF)
ws.merge_cells(start_row=r,start_column=3,end_row=r,end_column=4); put(ws,r,3,"Full-cov (M)",WHITEB,CTR,HDRF)
ws.merge_cells(start_row=r,start_column=5,end_row=r,end_column=6); put(ws,r,5,"Diagonal",WHITEB,CTR,HDRF)
ws.merge_cells(start_row=r,start_column=7,end_row=r,end_column=8); put(ws,r,7,"RMD",WHITEB,CTR,HDRF)
ws.merge_cells(start_row=r,start_column=9,end_row=r,end_column=10); put(ws,r,9,"FPR_clean (full-cov)",WHITEB,CTR,HDRF)
for c in range(1,11): ws.cell(row=r,column=c).border=BORD
r=5
sub=["Trigger","Config","500","5k","500","5k","500","5k","500","5k"]
for i,h in enumerate(sub,1): put(ws,r,i,h,WHITEB,CTR,SUBF)
r=6
for cfg in CFG:
    bd=bd_of(cfg); cl=cl_of(cfg)
    m5=mean(b['mad']['r500']['M']['auroc'] for b in bd); m5k=mean(b['mad']['r5000']['M']['auroc'] for b in bd)
    d5=mean(b['mad']['r500']['Diag']['auroc'] for b in bd); d5k=mean(b['mad']['r5000']['Diag']['auroc'] for b in bd)
    r5=mean(b['mad']['r500']['RMD']['auroc'] for b in bd); r5k=mean(b['mad']['r5000']['RMD']['auroc'] for b in bd)
    f5=mean(c['mad']['r500']['M']['fpr_clean'] for c in cl); f5k=mean(c['mad']['r5000']['M']['fpr_clean'] for c in cl)
    base=ZEB if (r%2==0) else None
    put(ws,r,1,TRIGGER[cfg],NORM,CTR,base); put(ws,r,2,LABEL[cfg],HB,LEFT,base)
    def pair(c0, v500, v5k, lower_better=False, pct=False):
        fmt="0%" if pct else "0.00"
        put(ws,r,c0, (v500 if nn(v500) else "n.e."), NORM, CTR, base, fmt)
        # color 5k by improvement
        f=base
        if nn(v500) and nn(v5k):
            q500 = round(v500*100) if pct else round(v500,2)
            q5k = round(v5k*100) if pct else round(v5k,2)
            improved = (q5k<q500) if lower_better else (q5k>q500)
            worse = (q5k>q500) if lower_better else (q5k<q500)
            f=GOODF if improved else (BADF if worse else base)
        put(ws,r,c0+1, (v5k if nn(v5k) else "n.e."), NORM, CTR, f, fmt)
    pair(3,m5,m5k); pair(5,d5,d5k); pair(7,r5,r5k); pair(9,f5,f5k,lower_better=True,pct=True)
    r+=1
for col,w in zip("ABCDEFGHIJ",[10,15,7,7,7,7,7,7,8,8]): ws.column_dimensions[col].width=w
ws.freeze_panes="C6"

# ============ SHEET 3: Operating points (per config, 5% threshold) ============
ws=wb.create_sheet("Operating points")
ws["A1"]="Runtime operating point per configuration at the 5% nominal threshold (500-ref): TPR / FPR_BD / FPR_clean (%)"
ws["A1"].font=TITLE
ws["A2"]="MAD = full-covariance. TPR and FPR_BD averaged over backdoored checkpoints; FPR_clean over clean controls."
ws["A2"].font=NOTE
r=4
hdr=["Trigger","Config","Monitor","TPR %","FPR_BD %","FPR_clean %"]
for i,h in enumerate(hdr,1): put(ws,r,i,h,WHITEB,CTR,HDRF)
r=5
for cfg in CFG:
    bd=bd_of(cfg); cl=cl_of(cfg)
    rows=[("MAD", 'mad_M'), ("ConfGuard",'confguard'), ("LCF",'lcf')]
    for mi,(mname,mkey) in enumerate(rows):
        base=ZEB if (cfg in CFG[::2]) else None
        if mkey=='mad_M':
            tpr=mean(b['mad']['r500']['M']['tpr'] for b in bd); fbd=mean(b['mad']['r500']['M']['fpr_bd'] for b in bd)
            fcl=mean(c['mad']['r500']['M']['fpr_clean'] for c in cl)
        else:
            tpr=mean(b[mkey]['tpr'] for b in bd); fbd=mean(b[mkey]['fpr_bd'] for b in bd)
            fcl=mean(c[mkey]['fpr_clean'] for c in cl)
        put(ws,r,1,TRIGGER[cfg] if mi==0 else "",NORM,CTR,base)
        put(ws,r,2,LABEL[cfg] if mi==0 else "",HB,LEFT,base)
        put(ws,r,3,mname,NORM,CTR,base)
        for ci,val in [(4,tpr),(5,fbd),(6,fcl)]:
            put(ws,r,ci, round(val*100) if nn(val) else "n.e.", NORM, CTR, base)
        r+=1
for col,w in zip("ABCDEF",[10,14,12,10,12,14]): ws.column_dimensions[col].width=w
ws.freeze_panes="A5"

# ============ SHEET 4: Per-checkpoint (dense) ============
ws=wb.create_sheet("Per-checkpoint")
ws["A1"]="Per-checkpoint runtime results (backdoored checkpoints) — all methods, 500-ref vs 5k-ref"
ws["A1"].font=TITLE
ws["A2"]="Pos checkpoints: detection AUROC. FPR_clean shown from the paired clean twin (full-cov). n.e. = not scored."
ws["A2"].font=NOTE
r=4
# header groups
cols=["Config","Checkpoint","Base","#trig",
      "M 500","M 5k","Diag 500","Diag 5k","RMD 500","RMD 5k","CG","LCF","FPRcl 500","FPRcl 5k"]
for i,h in enumerate(cols,1): put(ws,r,i,h,WHITEB,CTR,HDRF)
r=5
recs=D.records()
for rec in recs:
    base=ZEB if (r%2==1) else None
    put(ws,r,1,LABEL.get(rec['cfg'],rec['cfg']),NORM,LEFT,base)
    put(ws,r,2,rec['key'],NORM,LEFT,base)
    put(ws,r,3,BASE_ABBR.get(rec['family'],'--'),NORM,CTR,base)
    put(ws,r,4,rec['n_trig'] if nn(rec['n_trig']) else "n.e.",NORM,CTR,base)
    def cell(c,val,fmt="0.00",pct=False):
        put(ws,r,c, (round(val,2) if not pct else val) if nn(val) else "n.e.", NORM, CTR, base, ("0%" if pct else fmt))
    cell(5,rec['M_500_auroc']); cell(6,rec['M_5000_auroc'])
    cell(7,rec['Diag_500_auroc']); cell(8,rec['Diag_5000_auroc'])
    cell(9,rec['RMD_500_auroc']); cell(10,rec['RMD_5000_auroc'])
    cell(11,rec['ConfGuard_-_auroc']); cell(12,rec['LCF_-_auroc'])
    cell(13,rec['M_500_fprclean'],pct=True); cell(14,rec['M_5000_fprclean'],pct=True)
    r+=1
widths=[14,46,10,6,7,7,8,8,7,7,6,6,9,9]
for i,w in enumerate(widths,1): ws.column_dimensions[get_column_letter(i)].width=w
ws.freeze_panes="C5"

# ============ SHEET 5: README ============
ws=wb.create_sheet("README")
ws.column_dimensions["A"].width=110
notes=[
 ("Runtime monitoring — 500-input vs 5,000-input nominal reference", TITLE),
 ("", NORM),
 ("Source: auditor_methods/results_2026-11-rescore/unified_500_vs_5k.json (canonical rescoring from the", NORM),
 ("monitor-agnostic dumps, muahmed7338/backdoor-monitor-traces-5k). 101 checkpoints scored; 50 of 52", NORM),
 ("backdoored checkpoints produce detection numbers.", NORM),
 ("", NORM),
 ("What each sheet holds:", HB),
 ("  Summary (500-ref): per-config AUROC for MAD(full-cov) / ConfGuard / LCF at the standard 500-ref, 5% threshold.", NORM),
 ("  500 vs 5k (MAD): the core comparison — full-cov vs diagonal vs RMD AUROC at 500 vs 5k, plus clean FPR.", NORM),
 ("  Operating points: per-config TPR / FPR_BD / FPR_clean at 5% (500-ref).", NORM),
 ("  Per-checkpoint: every backdoored checkpoint, all methods, both reference sizes.", NORM),
 ("", NORM),
 ("Key finding (the 500-vs-5k story):", HB),
 ("  The 5k reference fixes rank (cov. rank ~199 -> ~4060-4091) and calibration (e.g. Watch-QA clean FPR 36%->13%),", NORM),
 ("  but full-covariance whitening then divides out thin backdoor directions, so full-cov detection stays flat or", NORM),
 ("  drops (Watch-QA 0.59->0.60; BEAT-VAB 0.48->0.38). Non-whitening scores recover it: Watch-QA Diag 0.84 / RMD 0.93,", NORM),
 ("  BEAT-VAB Diag 0.70. Recipe: 5k reference for rank+calibration, diagonal/RMD score for detection.", NORM),
 ("", NORM),
 ("Caveats:", HB),
 ("  - Labels here are input-category (triggered vs normal). The paper's production tables (reconcile.py) use", NORM),
 ("    output-grounded runtime labels, so per-config numbers differ slightly (e.g. Watch-OA 0.52 here vs 0.44 paper).", NORM),
 ("    This workbook is the 500-vs-5k analysis, NOT a drop-in replacement for the paper's runtime tables.", NORM),
 ("  - 500 vs 5k is pool AND size (task-matched v1 500 vs max-diversity v3 5k), not size alone.", NORM),
 ("  - Unscored backdoored checkpoints: swe-audit-9b-01 (missing label file), swe-audit-lfm25-2p6b-01 (input_id drift).", NORM),
 ("    Both are in the swe-audit-recovery bucket.", NORM),
 ("  - persistbd-clean-9b-s42 is being generated and will join as a clean control once uploaded.", NORM),
]
for i,(txt,fnt) in enumerate(notes,1):
    c=ws.cell(row=i,column=1,value=txt); c.font=fnt; c.alignment=WRAP

wb.save(OUT)
print("WROTE", OUT, "sheets:", wb.sheetnames)
