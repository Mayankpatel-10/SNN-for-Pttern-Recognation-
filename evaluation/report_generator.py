"""Create a concise local PDF report from measured experiment results."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.platypus import Image as PDFImage
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from io import BytesIO

def generate_pdf_report(experiment, output_path=None):
    dest=Path(output_path or f"artifacts/reports/{experiment.get('id','experiment')}.pdf")
    dest.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(dest),pagesize=letter)
    styles=getSampleStyleSheet(); story=[Paragraph("Spiking Neural Network Experiment Report",styles["Title"]),Spacer(1,12)]
    story.append(Paragraph(f"Experiment ID: {experiment.get('id','n/a')}",styles["Normal"]))
    story.append(Paragraph(f"Created: {experiment.get('created_at','n/a')}",styles["Normal"]))
    story.append(Paragraph("Method: Nengo simulates the selected neuron population; the documented conventional decoder operates on measured spike-derived features.",styles["BodyText"]))
    rows=[["Metric","Measured result"]]
    for key in ("dataset","neuron","encoding","accuracy","precision","recall","f1","training_seconds","spike_count"):
        if key in experiment: rows.append([key.replace("_"," ").title(),str(experiment[key])])
    table=Table(rows,hAlign="LEFT"); table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#20304a")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("PADDING",(0,0),(-1,-1),7)])); story.extend([Spacer(1,12),table])
    if experiment.get("confusion_matrix"):
        fig=Figure(figsize=(5,4)); ax=fig.subplots(); matrix=experiment["confusion_matrix"]; ax.imshow(matrix,cmap="Blues"); ax.set_title("Measured confusion matrix"); ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); canvas=FigureCanvasAgg(fig); buffer=BytesIO(); canvas.print_png(buffer); buffer.seek(0); story.extend([Spacer(1,16),Paragraph("Confusion matrix",styles["Heading2"]),PDFImage(buffer,width=360,height=290)])
    if experiment.get("configuration"):
        story.extend([Spacer(1,12),Paragraph("SNN configuration",styles["Heading2"]),Paragraph(str(experiment["configuration"]),styles["BodyText"])])
    if experiment.get("observations"): story.extend([Spacer(1,12),Paragraph("Observations",styles["Heading2"]),Paragraph(str(experiment["observations"]),styles["BodyText"])])
    story.extend([Spacer(1,12),Paragraph("Limitations",styles["Heading2"]),Paragraph("Results depend on the dataset split, subset size, neuron configuration, encoding, and decoder. This report makes no hardware energy-efficiency claim.",styles["BodyText"])])
    doc.build(story); return dest
