import io
from xml.sax.saxutils import escape as E
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

NAVY = colors.HexColor("#12303f"); TEAL = colors.HexColor("#0e7c86"); LINE = colors.HexColor("#c9d5dc")
B = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13)
SM = ParagraphStyle("s", parent=B, fontSize=8, leading=11, textColor=colors.HexColor("#5d6f7e"))
H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5, textColor=TEAL, spaceBefore=10, spaceAfter=4)
T = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=18, leading=24, textColor=NAVY, spaceAfter=2)

def make_pdf(s, in_png, cam_png):
    r = s["result"]; buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm,
                            title=f"Screening report {s['id']}")
    ok = r["status"] == "normal"; W = A4[0] - 36*mm; S = []
    S += [Paragraph("Chest X-ray Screening Report", T), Paragraph("Decision-support output of an academic prototype. Not a diagnosis.", SM), Spacer(1, 8)]
    meta = [["Report ID", f"#{s['id']}", "Date", E(s["created"])], ["Patient ref.", E(s["patient_ref"] or "-"), "Doctor", E(s["doctor_name"])],
            ["Image file", E(s["filename"] or "-"), "Model", E(r["model"])]]
    t = Table([[Paragraph(f"<b>{a}</b>", B), Paragraph(b, B), Paragraph(f"<b>{c}</b>", B), Paragraph(d, B)] for a, b, c, d in meta],
              colWidths=[24*mm, W/2-24*mm, 20*mm, W/2-20*mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, LINE), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f1f3")),
                           ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#e8f1f3")), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    S += [t, Spacer(1, 10)]
    msg = "No significant abnormality detected" if ok else "Possible findings: " + E(", ".join(x.replace("_", " ") for x in r["findings"]))
    bt = Table([[Paragraph(f"<b>{msg}</b>", ParagraphStyle("m", parent=B, fontSize=11))]], colWidths=[W])
    bt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#e1f3e9" if ok else "#fff1de")), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    S.append(bt)
    if r["low_confidence"]: S.append(Paragraph("Weak signals below the overall abnormal threshold: " + E(", ".join(r["low_confidence"])), SM))
    S += [Paragraph("Images", H), Table([[Image(in_png, 76*mm, 76*mm), Image(cam_png, 76*mm, 76*mm)],
          [Paragraph("Input (224 x 224)", SM), Paragraph("Grad-CAM heat-map: " + E(r["gradcam_disease"]), SM)]], colWidths=[W/2, W/2])]
    rows = [["Finding", "Probability", "Threshold", "Flag"]]
    for k, v in sorted(r["probs"].items(), key=lambda x: -x[1]):
        rows.append([k.replace("_", " "), f"{v:.3f}", f"{r['thresholds'][k]:.3f}", "ABOVE" if k in r["findings"] + r["low_confidence"] else ""])
    ft = Table(rows, colWidths=[W*.4, W*.2, W*.2, W*.2], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), .4, LINE), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1f3")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
          ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for i, row in enumerate(rows[1:], 1):
        if row[3]: st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fff1de"))]
    ft.setStyle(TableStyle(st)); S += [Paragraph("Disease scores", H), ft]
    a = r.get("anomaly")
    if a:
        S.append(Paragraph("Normal vs abnormal scores", H))
        S.append(Paragraph(f"Isolation Forest (unsupervised): score {a['isolation_forest']['score']:.3f}, threshold {a['isolation_forest']['threshold']:.3f}, "
                           f"<b>{'abnormal' if a['isolation_forest']['abnormal'] else 'normal'}</b><br/>"
                           f"Max disease probability (supervised): score {a['max_prob']['score']:.3f}, threshold {a['max_prob']['threshold']:.3f}, "
                           f"<b>{'abnormal' if a['max_prob']['abnormal'] else 'normal'}</b>", B))
    S += [Paragraph("Notes", H), Paragraph("Probabilities are uncalibrated rankings, not risks. Per-disease thresholds give about 90% specificity on validation data; "
          "roughly one in three normal test images is still flagged. Training labels (ChestX-ray14) are text-mined and noisy. "
          "This report must be reviewed by a qualified clinician and must not be used alone for any medical decision.", SM),
          Spacer(1, 22), Paragraph("Reviewed by: ______________________________   Signature / date: ____________________", B)]
    doc.build(S); return buf.getvalue()