# RAP-Strength Predictor

A Streamlit GUI prototype for predicting compressive strength (MPa) of RAP-based concrete using a Random Forest model optimized with Golden Eagle Optimization (RF-GEO).

## Dataset schema

Input features (nine):
`Cement`, `NCA`, `NFA`, `CRAP`, `FRAP`, `ZSF`, `SS`, `Water`, `SP`

Target:
`Actual` (actual compressive strength; MPa as specified for this project).

The included workbook currently contains 103 observations. Three entries in `SS` are missing; the training pipeline uses median imputation fitted within each training fold/model pipeline. Verify that the supplied workbook is the complete final research dataset before using results in a manuscript.

## Setup (Windows)

1. Install Python 3.10 or later.
2. Open Command Prompt in this project folder.
3. Create and activate an environment (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate
```

4. Install packages:

```bash
pip install -r requirements.txt
```

5. Train the model:

```bash
python train_model.py
```

Training performs an 80:20 hold-out split and uses 5-fold cross-validation on the training partition to minimize RMSE during the GEO search. It writes the trained pipeline and evaluation outputs to `artifacts/`.

6. Start the GUI:

```bash
streamlit run app.py
```

## GUI functions

- Single mix-design prediction.
- Batch prediction from CSV or Excel.
- Download batch predictions as CSV.
- Display model parameters and held-out test metrics.

## Important scientific notes

- The optimizer in `train_model.py` is an explicit compact GEO implementation using attack and perpendicular cruise vectors, with attack propensity Pa from 0.5 to 2.0 and cruise propensity Pc from 1.0 to 0.5. Check it against the exact GEO implementation and equations used in the manuscript before describing the application as an exact reproduction of the published workflow.
- The search bounds and train/test split are documented in the training script. If the manuscript used different settings, update the script to match them before reporting metrics.
- The trained model is generated locally from the included workbook; the `.joblib` artifact is not included in the starter package.
- The application is a research decision-support prototype. Predictions should be validated using independent laboratory data and must not replace standard concrete testing or engineering judgement.

## GitHub publication

Create a public GitHub repository, upload the contents of this folder, and include the repository URL in the revised manuscript. Do not upload restricted or confidential data. If the dataset cannot be publicly shared, remove it from the public repository and provide instructions for users to supply their own data file.
