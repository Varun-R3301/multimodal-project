import io, base64, datetime
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

def _img(uri, w): return Image(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])), width=w, height=w)

def build_report(d, a, doctor, pid, notes):
    st = getSampleStyleSheet(); buf = io.BytesIO()
    sm = ParagraphStyle("sm", parent=st["Normal"], fontSize=8, textColor=colors.grey)
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm, title="Screening report")
    S = [Paragraph("Respiratory Screening Report", st["Title"]),
         Paragraph(f"Doctor: {escape(doctor)} | Patient ID: {escape(pid or 'not entered')} | "
                   f"Date: {datetime.datetime.now():%d %b %Y %H:%M} | Model: {d['model']}", st["Normal"]), Spacer(1, 8)]
    S.append(Paragraph("<b>Result:</b> " + ("No significant abnormality detected" if d["status"] == "normal"
             else "Possible findings: " + ", ".join(d["findings"])), st["Heading3"]))
    if d["low_confidence"]: S.append(Paragraph("Weak signals: " + ", ".join(d["low_confidence"]), st["Normal"]))
    S += [Spacer(1, 6), Table([[_img(d["input"], 80*mm), _img(d["gradcam"], 80*mm)],
          [Paragraph("Input X-ray (224x224)", sm), Paragraph("Grad-CAM: " + d["gradcam_disease"], sm)]]), Spacer(1, 8)]
    rows = [["Finding", "Probability", "Threshold", "Flagged"]]
    for k, v in sorted(d["probs"].items(), key=lambda t: -t[1]):
        rows.append([k.replace("_", " "), f"{v:.3f}", f"{d['thresholds'][k]:.3f}", "YES" if k in d["findings"] else ""])
    t = Table(rows, repeatRows=1, colWidths=[60*mm, 30*mm, 30*mm, 25*mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1f3")), ("FONTSIZE", (0, 0), (-1, -1), 8.5)]))
    S += [t, Spacer(1, 8)]
    if d["anomaly"]:
        i, m = d["anomaly"]["isolation_forest"], d["anomaly"]["max_prob"]
        S.append(Paragraph(f"Isolation Forest anomaly score {i['score']:.3f} (threshold {i['threshold']:.3f}): {'abnormal' if i['abnormal'] else 'normal'}.<br/>"
                           f"Max disease probability {m['score']:.3f} (threshold {m['threshold']:.3f}): {'abnormal' if m['abnormal'] else 'normal'}.", st["Normal"]))
    if a:
        S += [Spacer(1, 8), Paragraph("Lung-sound analysis (independent module)", st["Heading3"]),
              Paragraph(f"Predicted class: {a['pred'].replace('_', ' ')} ({a['probs'][a['pred']]*100:.0f}%), averaged over {a['windows']} window(s). "
                        "This model's test macro-F1 is 0.56; Bronchiectasis and Other are unreliable.", st["Normal"])]
    if notes: S += [Spacer(1, 8), Paragraph("<b>Doctor's notes:</b> " + escape(notes), st["Normal"])]
    S += [Spacer(1, 14), Paragraph("Screening aid from an academic prototype. Not a diagnosis and not a medical device. "
          "Probabilities are uncalibrated rankings. X-ray and lung-sound results are independent and were not combined.", sm)]
    doc.build(S); return buf.getvalue()