"""Build the final presentation PDF from measured results.

The report is an IEEE LaTeX paper built by tools/build_report.py.
"""
from pathlib import Path
import json
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
FIGURES=RESULTS/'figures'
OUTPUT=ROOT/'submission'
OUTPUT.mkdir(exist_ok=True)
CONFIG=json.loads((ROOT/'project.json').read_text())
AUTHORS=' | '.join(a['name']+' ('+a['uni']+')' for a in CONFIG['authors'])
INK=colors.HexColor('#142e40')
BLUE=colors.HexColor('#176d91')
GREY=colors.HexColor('#627580')
def slide_text(c,text,x,y,width,size=19,color=INK,bold=False):
    style=ParagraphStyle('slide',fontName='Helvetica-Bold' if bold else 'Helvetica',fontSize=size,leading=size*1.35,textColor=color)
    item=Paragraph(text,style);w,h=item.wrap(width,500);item.drawOn(c,x,y-h);return y-h


def slide_image(c,name,x,y,width,height):
    from PIL import Image as PILImage
    path=FIGURES/(name+'.png')
    with PILImage.open(path)as pic:w,h=pic.size
    factor=min(width/w,height/h)
    c.drawImage(str(path),x+(width-w*factor)/2,y+(height-h*factor)/2,width=w*factor,height=h*factor,mask='auto')


def slide_base(c,title,number,total,kind):
    c.setFillColor(colors.white);c.rect(0,0,960,540,fill=1,stroke=0)
    c.setFillColor(BLUE);c.rect(0,0,960,9,fill=1,stroke=0)
    slide_text(c,title,45,499,870,31,bold=True)
    c.setStrokeColor(colors.HexColor('#d8e1e6'));c.line(45,444,915,444)
    c.setFont('Helvetica',10);c.setFillColor(GREY)
    c.drawString(45,26,'TexasGrid | '+kind+' | '+AUTHORS)
    c.drawRightString(915,26,f'{number} / {total}')


def slides():
    # The proposal deck is edited in Google Slides. Its PDF export is committed as
    # submission/xh2696_TexasGrid_Proposal.pdf, so this script leaves that file alone.
    outputs=[]
    seasons=pd.read_csv(RESULTS/'season_summary.csv').set_index('year')
    timing=pd.read_csv(RESULTS/'query_benchmark.csv').groupby('engine').seconds.median()
    c=canvas.Canvas(str(OUTPUT/'xh2696_TexasGrid_Presentation.pdf'),pagesize=(960,540))
    c.setTitle('TexasGrid final presentation');c.setAuthor(AUTHORS)
    slides_data=[
        ('Electricity prices during battery expansion','A public-data ERCOT study with reproducible experiments and a working monitoring application.',None),
        ('Public sources and a complete seasonal panel','3.09 million price rows | 11,808 matched hours | 4 independent inventory vintages','profiles'),
        ('Price tails and battery capacity','Raw USD 500/MWh spike hours fall from 128 in 2023 to 3 in 2026. Capacity uses September snapshots.','overview'),
        ('Conditional comparisons','The 2026 matched gap is -4.685 percentage points. Common support covers 82.6% of 2026 hours.','matching'),
        ('Storage energy opportunities','1 MW / 2 MWh, 85% round-trip efficiency. The foresight energy margin falls by 89.6%.','arbitrage'),
        ('Forecasts on a later year','2026 average precision 0.255. At the validation threshold, precision is 46.2% and recall is 19.4%.','forecast'),
        ('A directed price network','A stable order-2 VAR and 24-hour generalized decomposition describe 15 price locations.','connectedness'),
        ('A local research and monitoring system',f'DuckDB median {timing["DuckDB"]:.3f} s versus pandas {timing["pandas"]:.3f} s on an equal-result query.','benchmark'),
        ('Live demonstration','Historical view -> 2026 event replay -> ingestion retry -> live snapshot -> cited evidence question.',None),
        ('Interpretation and next steps','The evidence documents conditional price changes, smaller energy margins and a limited risk signal.',None)]
    for number,(title,subtitle,figure)in enumerate(slides_data,1):
        slide_base(c,title,number,len(slides_data),'Final presentation')
        y=slide_text(c,subtitle,50,419,860,20)
        if figure:slide_image(c,figure,55,76,850,290)
        elif number==1:
            slide_text(c,AUTHORS+'<br/>EECS E6893 Big Data Analytics<br/>Fall 2026',50,290,850,24)
            slide_text(c,'Data through October 31, 2026',50,130,850,18,GREY)
        elif number==9:
            slide_text(c,'http://127.0.0.1:8765',50,300,850,30,BLUE,True)
            slide_text(c,'The archived summer replay contains held-out predictions. The live view retains its observation timestamp and seasonal status.',50,230,850,22)
            slide_text(c,'Evidence question<br/>Can the study prove a battery-only causal effect?',50,130,850,20)
        else:
            slide_text(c,'Market reform, renewable supply and unobserved reserve conditions limit battery attribution.',50,320,850,24)
            slide_text(c,'The model misses 25 of 31 test events. Winter prices remain visible while seasonal forecasts use historical replay.',50,233,850,23)
            slide_text(c,'Further work adds reserves, outages, ancillary services and additional temporal test periods.',50,142,850,23)
        c.showPage()
    c.save();outputs.append(OUTPUT/'xh2696_TexasGrid_Presentation.pdf')
    return outputs


if __name__=='__main__':
    status_path=RESULTS/'pipeline_status.json'
    if status_path.exists() and json.loads(status_path.read_text())['status']!='complete':
        raise RuntimeError('Complete the research snapshot build before generating submission documents')
    paths=slides()
    import pymupdf
    for path in paths:
        with pymupdf.open(path)as doc:print(path.name,len(doc),'pages')
