# ShopSmart | E-commerce Customer Purchase Prediction

Sapphire IQ machine learning project using Logistic Regression and the provided 10,000-row CSV. The project brief is included in `data/`.

## Run on Windows (PowerShell, VS Code terminal)

Extract the ZIP and open the `ShopSmart_Purchase_Prediction` folder in VS Code. Run the following in the terminal, not inside a Python file. Python 3.13 is recommended (the model was trained with 3.13.5).

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL displayed in the terminal (usually http://localhost:8501). No API key or cloud service is required. If `python` is not recognized, install Python and add it to PATH before retrying. Using the virtual environment executable avoids PowerShell activation-policy problems.

## Notebook

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook Purchase_Prediction.ipynb
```

The notebook includes executed output and charts. Run all cells to reproduce the analysis. It calls the reusable training and preprocessing modules.

## Batch prediction

```powershell
.\.venv\Scripts\python.exe predict.py outputs/example_customer.csv --output outputs/new_predictions.csv
```

New input CSVs must include the 17 feature columns in the example file (order does not matter). `Customer_ID` is optional and is not used by the model. Missing feature values are imputed; unknown categories are ignored. Output includes probability and prediction (1 if probability >= 0.50). Load only trusted joblib files; the included model requires compatible package versions. The training command regenerates it.

## Results (held-out 20%, seed 42)

- Accuracy: 70.35%; precision: 72.69%; recall: 86.88%; F1: 79.16%; ROC-AUC: 0.7411.
- Majority-class accuracy: 64.8%; five-fold training CV ROC-AUC: 0.7280 (SD 0.0071).
- Confusion matrix: TN 281, FP 423, FN 170, TP 1126.

## Project structure

- `Purchase_Prediction.ipynb`: executed notebook
- `train.py`: EDA, training, evaluation, export
- `preprocessing.py`: train-only IQR clipping transformer
- `predict.py`: reusable and command-line prediction
- `app.py`: Streamlit dashboard with individual and batch predictions
- `data/`: original CSV and brief
- `models/`: serialized preprocessing and Logistic Regression pipeline
- `outputs/`: charts, metrics, coefficients, schema, test predictions, example profile
- `Project_Report.pdf`: submission report

## Optional deployment

Upload the project contents to a GitHub repository (only if you have permission to publish the dataset). Create a Streamlit Community Cloud app pointing to `app.py`, select Python 3.13, and install from `requirements.txt`. No deployment has been performed. If package versions differ, retrain the pipeline in the target environment. Do not upload confidential datasets or customer identifiers publicly.

## Limitations

The 0.50 threshold favors recall and yields many false positives. Probability calibration, temporal validation, subgroup fairness and campaign lift have not been tested. Verify that every input, particularly payment method and rating, is known before purchase. The data source does not establish real-world generalization. Do not use this model to deny service or make consequential individual decisions. Training, notebook and CLI prediction were executed; the Streamlit runtime was unavailable in the build environment, so the dashboard was syntax-checked but not browser-tested.
