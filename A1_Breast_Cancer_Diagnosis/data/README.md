# Task A1 Dataset: Breast Cancer Wisconsin (Diagnostic)

- **Dataset Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** UCI Machine Learning Repository (ID: 17) / `scikit-learn` built-in dataset
- **Official URLs:**
  - UCI Repository: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
  - Scikit-learn API: `sklearn.datasets.load_breast_cancer()`
- **Citation:** Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- **License:** CC BY 4.0 (UCI ML Repository)

## How to Download / Load

This dataset is loaded directly inside `A1_notebook.ipynb` using `sklearn.datasets.load_breast_cancer(as_frame=True)`, so no manual file download is required.

Optionally, via the UCI Python package:
```python
from ucimlrepo import fetch_ucirepo
breast_cancer = fetch_ucirepo(id=17)
```
