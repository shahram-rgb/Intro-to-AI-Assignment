# Task A2 Dataset: Concrete Compressive Strength

- **Dataset Name:** Concrete Compressive Strength
- **Source:** UCI Machine Learning Repository (ID: 165)
- **Official URL:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Citation:** Yeh, I-Cheng (1998). *Modeling of strength of high-performance concrete using artificial neural networks*. Cement and Concrete Research, 28(12), 1797–1808. UCI Machine Learning Repository, https://doi.org/10.24432/C5PK67
- **License:** CC BY 4.0 (UCI ML Repository)

## How to Download / Load

The notebook `A2_notebook.ipynb` automatically fetches the dataset via the `ucimlrepo` Python package (no authentication required) and caches a local copy in `data/concrete_compressive_strength.csv` (ignored by Git):

```python
from ucimlrepo import fetch_ucirepo
concrete = fetch_ucirepo(id=165)
X = concrete.data.features
y = concrete.data.targets
```

## Preprocessing Summary
- All 8 input features are continuous numeric quantities (`Cement`, `Blast Furnace Slag`, `Fly Ash`, `Water`, `Superplasticizer`, `Coarse Aggregate`, `Fine Aggregate` in $\text{kg/m}^3$, and `Age` in days).
- Two domain-motivated engineered features are evaluated in an ablation study: `Water_Cement_Ratio = Water / Cement` (Abrams' law) and `Log_Age = ln(Age)` (hydration kinetics).
- Standardization (`StandardScaler`) and polynomial expansion (`PolynomialFeatures`) are placed strictly inside scikit-learn `Pipeline` objects fitted on the training fold only.
