# JobShield — Fake Job & Internship Detector

A Streamlit application for screening suspicious job and internship messages. Users can paste a recruitment email or upload a CSV / Excel workbook and receive a clear result with warning signs.

## User workflow

1. Paste an email, job post, or internship description; or upload a spreadsheet containing multiple listings.
2. The app automatically checks the text using a classifier trained from the bundled labeled dataset.
3. Review the result, model risk score, and detected warning signs. Batch results can be downloaded as CSV.

No account, paid API, or user-supplied training dataset is required.

## Supported uploads

- CSV (.csv)
- Excel workbook (.xlsx)

Each row should represent one job or internship. The app recognizes common headings such as Job Title, Company, Job Description, Email Body, Requirements, Location, and Job Type. If headings are unfamiliar, it attempts to combine row text for analysis.

## Model and data

The application loads the labeled CSV stored inside archive.zip and trains a lightweight text-classification pipeline when the app starts. Streamlit caches the trained detector for the running app process. The model uses the bundled dataset and may not recognize new scam patterns or every legitimate recruitment format.

The risk score is an uncalibrated model score, not a probability. A low-risk result does not prove that an employer or vacancy is genuine. Users should verify the employer using its official website and never pay registration, interview, or placement fees.

## Technology

Python 3.12, Streamlit, pandas, NumPy, scikit-learn, SciPy, XGBoost (retained in the existing ML pipeline), and openpyxl for Excel uploads.

## Local setup

Use Python 3.12:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the existing pipeline tests with:

```bash
python -m pip install pytest==8.3.4
pytest -q
```

## Deployment

Deploy app.py from the main branch on Streamlit Community Cloud with Python 3.12 and the dependencies in requirements.txt.
