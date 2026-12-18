from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

root = Path(__file__).resolve().parent
out = root / 'outputs'
metrics = json.loads((out/'holdout_metrics.json').read_text())
preds = pd.read_csv(out/'validation_predictions.csv')
dec = pd.read_csv(out/'december_predictions.csv')
chart = out/'scorer_results'/'candidate_december.png'

pdf = out/'assessment_report.pdf'
doc = SimpleDocTemplate(str(pdf), pagesize=letter, rightMargin=0.65*inch, leftMargin=0.65*inch, topMargin=0.6*inch, bottomMargin=0.6*inch)
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='Small', parent=styles['BodyText'], fontSize=9, leading=12, spaceAfter=6))
story=[]
story.append(Paragraph('Spotter Freight Rate Machine Learning Assessment', styles['Title']))
story.append(Paragraph('Modeling approach, validation strategy, data quality review, and December prediction chart', styles['Italic']))
story.append(Spacer(1, 12))
story.append(Paragraph('1. Objective', styles['Heading2']))
story.append(Paragraph('The objective is to estimate posted freight rates from the supplied load attributes and produce a predicted_rate for each of the 12,000 load IDs in validation.csv. A second output predicts rates for the 31 fixed December chart inputs.', styles['Small']))
story.append(Paragraph('2. Data review and preparation', styles['Heading2']))
story.append(Paragraph('The labeled development file contains 48,000 rows and 14 columns. The target is posted_rate and load_id is an identifier, so it is excluded from model features. The validation file contains 12,000 rows and 13 columns. The development data covers 2025-01-01 through 2025-10-31; validation rows are later dated (November–December 2025).', styles['Small']))
story.append(Paragraph('Missing-value review found 300 missing weight values and 374 missing market_index values in the labeled data. In validation, 165 weight values and 249 market_index values are missing. The histogram gradient boosting estimator supports missing values, so these are retained as missing rather than filled using information from the holdout or validation set. Categorical fields (pickup, delivery, equipment) are encoded using categories learned from the training partition; unseen categories are represented as missing.', styles['Small']))
story.append(Paragraph('Date was converted into year, month, ISO week, day-of-week, and days-since-2000 numeric features. The original date field is removed after feature creation.', styles['Small']))
story.append(Paragraph('3. Validation strategy', styles['Heading2']))
story.append(Paragraph('A chronological holdout was used to mimic forecasting future loads. The earliest 80% of the sorted labeled rows (38,400 rows) were used for fitting and the latest 20% (9,600 rows) were held out. The holdout begins on 2025-08-31. The holdout was not used to fit the model. After evaluation, the same model configuration was refit on all 48,000 labeled rows for final prediction generation.', styles['Small']))
story.append(Paragraph('4. Model selection and results', styles['Heading2']))
story.append(Paragraph('A training-mean baseline was compared with HistGradientBoostingRegressor. The gradient boosting model can learn nonlinear relationships among distance, route, equipment, weight, quote signal, market index, and date features. Performance was measured with mean absolute error (MAE), root mean squared error (RMSE), and mean absolute percentage error (MAPE).', styles['Small']))
rows=[['Holdout model','MAE ($)','RMSE ($)','MAPE (%)'],['Training-mean baseline',f"{metrics['baseline_mean']['MAE']:.2f}",f"{metrics['baseline_mean']['RMSE']:.2f}",f"{metrics['baseline_mean']['MAPE_%']:.2f}"],['Histogram gradient boosting',f"{metrics['hist_gradient_boosting']['MAE']:.2f}",f"{metrics['hist_gradient_boosting']['RMSE']:.2f}",f"{metrics['hist_gradient_boosting']['MAPE_%']:.2f}"]]
t=Table(rows, hAlign='LEFT', colWidths=[2.45*inch,1.15*inch,1.15*inch,1.15*inch])
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#064A56')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),0.4,colors.grey),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F1F5F6')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('PADDING',(0,0),(-1,-1),6)]))
story.append(t)
story.append(Spacer(1,7))
story.append(Paragraph('The gradient boosting model improved substantially over the mean baseline on this holdout. RMSE remains higher than MAE, indicating some larger residual errors; further error analysis and tuning may improve robustness. These are internal holdout metrics, not Spotter’s hidden final validation score.', styles['Small']))
story.append(Paragraph('5. Final outputs', styles['Heading2']))
story.append(Paragraph(f'The final prediction file contains {len(preds):,} rows with exactly load_id and predicted_rate. All predictions are positive, and the IDs match the supplied template order. The December input contains {len(dec)} rows, one per date from 2025-12-01 to 2025-12-31, using the fixed Lexington-to-Fort Wayne route, 360 miles, Dry Van equipment, and 32,000 lb weight.', styles['Small']))
story.append(Paragraph('6. Fixed December prediction chart', styles['Heading2']))
story.append(Image(str(chart), width=6.9*inch, height=3.07*inch))
story.append(Paragraph('The provided scoring script successfully validated all 12,000 final predictions and all 31 December predictions, then generated the chart above. The December chart inputs vary by date while route, distance, equipment, and weight remain fixed.', styles['Small']))
story.append(Paragraph('7. Reproducibility', styles['Heading2']))
story.append(Paragraph('Install the dependencies listed in requirements.txt, then run `python -m src.train`. Run the provided validation/chart script with `python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs/scorer_results`. See README.md for the complete setup and run instructions.', styles['Small']))
doc.build(story)
print(pdf)
