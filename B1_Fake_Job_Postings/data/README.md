# Task B1 Dataset: Real or Fake Job Posting Prediction (EMSCAD)

- **Dataset Name:** Real or Fake Job Posting Prediction (Employment Scam Aegean Dataset — EMSCAD)
- **Source:** Kaggle (`shivamb/real-or-fake-fake-jobposting-prediction`)
- **Official URL:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Citation:** Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). *Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset*. Future Internet, 9(1), 6.
- **License:** CC0: Public Domain

## How to Download / Load

`B1_notebook.ipynb` loads `fake_job_postings.csv` automatically via `kagglehub.dataset_download("shivamb/real-or-fake-fake-jobposting-prediction")` (or from `data/fake_job_postings.csv`). You can also download manually via Kaggle CLI:

```bash
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p data/
```

## Preprocessing Summary
- 17,880 job postings (866 fraudulent, ~4.84%).
- Structured features: binary flags (`telecommuting`, `has_company_logo`, `has_questions`), missingness indicator flags (e.g. `missing_company_profile`), top-category One-Hot Encoding (`employment_type`, `required_experience`, `required_education`, `industry`, `function`, `location` country), and text-length/word-count features.
- Text features: concatenated and cleaned free-text fields (`title`, `company_profile`, `description`, `requirements`, `benefits`) vectorized with `TfidfVectorizer` (word unigrams & bigrams, `max_features=20000`).
- All imputers, scalers, encoders, and TF-IDF vectorizers are encapsulated in `ColumnTransformer` + `Pipeline` fitted strictly on the training split (70/15/15 stratified split, `random_state=42`).
