# Who's a LinkedIn User? – ML Prediction App

**Live app:** [vivcao-linkedin-predictor.streamlit.app](https://vivcao-linkedin-predictor.streamlit.app)

A machine learning app that helps a marketing team find its LinkedIn audience. Enter a person's demographic profile and a logistic regression model predicts whether they use LinkedIn, along with the probability and charts showing what drives LinkedIn adoption.

Built as the individual final project for OPAN 6607 (Programming II: Data Infrastructure) in Georgetown University's MS in Business Analytics program.

---

## What the app does

- **Predicts LinkedIn usage**: choose income, education, parent status, marital status, gender and age, then click *Predict* to see the classification and probability.
- **Shows how age affects usage**: an interactive line chart holds the profile fixed and varies only age.
- **Compares usage by segment**: bar charts show the share of LinkedIn users at each income and education level.
- **Summarizes takeaways** for marketing teams deciding where to run LinkedIn promotions.

## How the model works

| Step | Detail |
|---|---|
| Data | Social media usage survey data (`social_media_usage.csv`) |
| Target | `sm_li`: 1 if the respondent uses LinkedIn, 0 otherwise |
| Features | Income (1–9), education (1–8), parent, married, female, age |
| Cleaning | Recoded survey answers into binary/ordinal features; dropped missing and out-of-range values |
| Model | Logistic regression (scikit-learn) with balanced class weights |
| Split | 80% train / 20% test, stratified by the target |

## Tech stack

Python · pandas · NumPy · scikit-learn · Altair · Streamlit · Git/GitHub · Streamlit Community Cloud

## Repository structure

```
├── LinkedIn_App_V1.py          # Streamlit app (main file)
├── social_media_usage.csv      # Survey dataset
├── requirements.txt            # Python packages
├── in-logo/                    # Logo used in the app banner
└── OPAN6607 Final Project.ipynb  # Part 1 notebook: data cleaning and model building
```

## Run it locally

```bash
git clone https://github.com/vc603/linkedin-predictor.git
cd linkedin-predictor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run LinkedIn_App_V1.py
```

## Author

**Vivian Caonguyen**, MS in Business Analytics, Georgetown University
