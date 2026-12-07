# AI-101 Machine Learning Assignment — Three Data Modalities (All 9 Tasks)

## 1. Project & Course Information
| Field | Details |
| :--- | :--- |
| **University** | The University of Lahore |
| **Department** | Department of Intelligent Systems |
| **Course** | Introduction to Artificial Intelligence (AI-101) — Fall 2026 |
| **Instructor** | Dr. Muhammad Awais |

## 2. Student Information
| Field | Details |
| :--- | :--- |
| **Student Name** | Shahram Hassan |
| **Roll Number** | `70177893` |
| **Section** | BS RAI 5th B |
| **GitHub Username** | `shahram-rgb` |
| **Repository URL** | https://github.com/shahram-rgb/Intro-to-AI-Assignment |

## 3. Graded & Bonus Task Identification
Per the assignment rubric, **3 tasks (one per pool)** are designated as graded tasks and **all remaining 6 tasks** are attempted for bonus credit:

| Pool | Modality | Task ID & Title | Role | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Pool A** | Numerical | **A1** — Breast Cancer Diagnosis from Cell-Nucleus Measurements | **Graded** | Completed and verified |
| **Pool A** | Numerical | **A2** — Predicting Concrete Compressive Strength | Bonus | Completed and verified |
| **Pool A** | Numerical | **A3** — Dry Bean Variety Recognition from Shape Features | Bonus | Completed and verified |
| **Pool B** | Mixed (Num + Text) | **B1** — Detecting Fraudulent Job Postings (EMSCAD) | Bonus | Completed and verified |
| **Pool B** | Mixed (Num + Text) | **B2** — Predicting Wine Critic Scores (WineEnthusiast) | Bonus | Completed and verified |
| **Pool B** | Mixed (Num + Text) | **B3** — Predicting Star Ratings of E-Commerce Clothing Reviews | **Graded** | Completed and verified |
| **Pool C** | Seq2Seq (Text→Text) | **C1** — English-to-Urdu Neural Machine Translation (OPUS-100) | **Graded** | Completed and verified |
| **Pool C** | Seq2Seq (Text→Text) | **C2** — Abstractive Summarisation of BBC News Articles (XSum) | Bonus | Blocked by external requirement (GPU needed for BiGRU & `t5-small`) |
| **Pool C** | Seq2Seq (Image→Text) | **C3** — Image Captioning with CNN + LSTM (Flickr8k) | Bonus | Completed and verified |

## 4. Overview of Executed Results (All 9 Tasks)

### Pool A — Numerical Data
- **A1 (Breast Cancer Wisconsin, $N=569$):** Tuned L2 Logistic Regression ($C=0.1$, balanced) achieved **0.9912 Accuracy**, **0.9880 F1 (Malignant)**, **0.9762 Recall**, and **0.9977 ROC-AUC** on the 114-sample test set. Lowering the threshold from $0.50 \to 0.215$ eliminates the last false negative ($\text{Recall}=1.0000$) at a cost of 7 false positives ($\text{Precision}=0.8571$).
- **A2 (Concrete Strength, $N=1{,}030$):** Adding engineered `Water_Cement_Ratio` and `Log_Age` cut Linear Regression test RMSE from $9.7965 \to 6.5623\text{ MPa}$ ($R^2$ $0.6276 \to 0.8329$), while Gradient Boosting on engineered features reached **4.2508 MPa RMSE**, **2.8181 MPa MAE**, and **0.9299 $R^2$**.
- **A3 (Dry Bean, $N=13{,}611$, 7 classes):** Validation-selected `SVM RBF (cw=balanced)` reached **0.9337 Macro-F1** ($0.9216$ Accuracy) on test (`cw=None`: **0.9368 Macro-F1**, $0.9265$ Accuracy), and $k=8$ PCA components preserved **100.0%** of that Macro-F1 ($0.9337$).

### Pool B — Mixed Numerical + Text Data
- **B1 (Fake Job Postings, $N=17{,}880$, 4.84% fraud):** Validation-selected `LinearSVC (balanced)` achieved **0.9443 PR-AUC**, **0.9914 ROC-AUC**, and **0.8550 Fraud F1** (`LightGBM`: **0.8735 F1**), with combined features outperforming text-only ($0.9181$ PR-AUC) and structured-only ($0.4226$ PR-AUC).
- **B2 (Wine Reviews, $N=119{,}955$ after removing $10{,}016$ duplicates):** Combined `LightGBM` reached **1.1262 MAE**, **1.4481 RMSE**, and **0.7812 $R^2$**, beating metadata-only ($0.6256\ R^2$) and text-only ($0.6970\ R^2$). Pre-split deduplication prevented $13.91\%$ verbatim test leakage.
- **B3 (Clothing Reviews, $N=22{,}641$, excluding `Recommended IND`):** Balanced Logistic Regression achieved **0.4920 Macro-F1** ($0.6406$ Accuracy, $0.4404$ Ordinal MAE), structured metadata added $+0.0004$ F1 beyond text, and 3-class sentiment reframing achieved **0.6463 Macro-F1** ($0.8198$ Accuracy).

### Pool C — Unstructured Sequence-to-Sequence Data
- **C1 (OPUS-100 English→Urdu, 55k cleaned / 2k test):** Model 1 (BiGRU+Bahdanau Attention, SentencePiece BPE-8k) improved from **2.29 sacreBLEU / 14.16 chrF** (Greedy) to **2.85 sacreBLEU / 15.07 chrF** (Beam $k=4$), compared against pretrained MarianMT (`Helsinki-NLP/opus-mt-en-ur`) at **26.05 sacreBLEU / 43.79 chrF**.
- **C2 (XSum, 20k/1k/1k):** Full 20k/1k/1k statistics ($82.26\%$ novel test bigrams, $41.50\%$ articles $>400$ tokens) and Lead-1 evaluation (**16.62 ROUGE-1 / 1.58 ROUGE-2 / 12.25 ROUGE-L**) executed locally; empirical CPU benchmark of `t5-small` measured $17.67\text{ s/batch}$ ($\approx 12.27\text{ h/epoch}$), so BiGRU+Attn and `t5-small` training require a T4 GPU on Google Colab/Kaggle.
- **C3 (Flickr8k, 6,000/1,000/1,091 images):** Using cached `EfficientNet-B0` features, Spatial Attention LSTM with Beam Search ($k=5$) achieved **59.87 BLEU-1 / 42.91 BLEU-2 / 30.41 BLEU-3 / 21.15 BLEU-4** ($384$ distinct words), outperforming Merge LSTM ($20.20$ best BLEU-4) and Greedy decoding ($18.40$ BLEU-4).

## 5. Dataset Sources
| Task | Dataset | Source & Link |
| :--- | :--- | :--- |
| A1 | Breast Cancer Wisconsin (Diagnostic) | `sklearn.datasets.load_breast_cancer()` / [UCI ID 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |
| A2 | Concrete Compressive Strength | [UCI ID 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) |
| A3 | Dry Bean Dataset | [UCI ID 602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) |
| B1 | Real or Fake Job Postings (EMSCAD) | [Kaggle `shivamb/real-or-fake-fake-jobposting-prediction`](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) |
| B2 | Wine Reviews (WineEnthusiast) | [Kaggle `zynicide/wine-reviews`](https://www.kaggle.com/datasets/zynicide/wine-reviews) |
| B3 | Women's E-Commerce Clothing Reviews | [Kaggle `nicapotato/womens-ecommerce-clothing-reviews`](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) |
| C1 | OPUS-100 (`en-ur`) | [Hugging Face `Helsinki-NLP/opus-100`](https://huggingface.co/datasets/Helsinki-NLP/opus-100) |
| C2 | XSum (BBC News) | [Hugging Face `EdinburghNLP/xsum`](https://huggingface.co/datasets/EdinburghNLP/xsum) |
| C3 | Flickr8k | [Kaggle `adityajn105/flickr8k`](https://www.kaggle.com/datasets/adityajn105/flickr8k) |

## 6. Project Structure
```text
Assignment/
├── README.md
├── AI_DISCLOSURE.md
├── FINAL_CHECKLIST.md
├── requirements.txt
├── .gitignore
├── config/
│   └── student_config.json
├── A1_Breast_Cancer_Diagnosis/
│   ├── A1_notebook.ipynb
│   ├── data/README.md
│   ├── figures/
│   ├── outputs/
│   └── report/
│       ├── 70177893_A1_Report.pdf
│       └── source/A1_Report.tex
├── A2_Concrete_Strength/          [same structure]
├── A3_Dry_Bean_Classification/    [same structure]
├── B1_Fake_Job_Postings/          [same structure]
├── B2_Wine_Review_Scores/         [same structure]
├── B3_Clothing_Review_Ratings/    [same structure]
├── C1_English_Urdu_Translation/   [same structure]
├── C2_News_Summarisation/         [same structure]
└── C3_Image_Captioning/           [same structure]
```

## 7. Installation & Reproducibility
- **Required Python Version:** **Python 3.11** (tested with `3.11.14`).
- **Environment Setup:**
  ```bash
  python -m venv .venv
  .venv\Scripts\activate      # Windows (or source .venv/bin/activate on Linux/macOS)
  pip install -r requirements.txt
  python -m ipykernel install --user --name ai101-venv --display-name "Python 3.11 (AI-101)"
  ```
- **Running Any Notebook:**
  1. See the task's `data/README.md` (all UCI, Hugging Face, and `kagglehub` datasets download automatically).
  2. Execute top-to-bottom with fixed `RANDOM_SEED = 42`:
     ```bash
     cd A2_Concrete_Strength
     jupyter nbconvert --to notebook --execute --inplace A2_notebook.ipynb
     ```
- **Hardware / GPU Requirements:**
  - Tasks **A1, A2, A3, B1, B2, B3, C1, and C3** run completely on CPU (tested locally on Intel Core i5-7200U CPU, 16 GB RAM).
  - Task **C2** (`BiGRU+Attn` over 400-token articles and `t5-small` 3-epoch fine-tuning on 20k articles) requires a **CUDA GPU** (e.g., free Google Colab or Kaggle T4 GPU). Uploading `C2_News_Summarisation/C2_notebook.ipynb` to a T4 runtime automatically detects CUDA (`RUN_NEURAL_TRAINING = True`) and runs full training and evaluation in ~25–35 minutes.
- **Compiling LaTeX Reports:**
  ```bash
  cd <TaskFolder>/report/source
  pdflatex -interaction=nonstopmode -jobname=70177893_<TaskID>_Report <TaskID>_Report.tex
  pdflatex -interaction=nonstopmode -jobname=70177893_<TaskID>_Report <TaskID>_Report.tex
  ```

## 8. Direct Links to Notebooks & Reports
| Task | Notebook | 2-Page Report PDF | LaTeX Source |
| :--- | :--- | :--- | :--- |
| **A1** | [A1_notebook.ipynb](A1_Breast_Cancer_Diagnosis/A1_notebook.ipynb) | [70177893_A1_Report.pdf](A1_Breast_Cancer_Diagnosis/report/70177893_A1_Report.pdf) | [A1_Report.tex](A1_Breast_Cancer_Diagnosis/report/source/A1_Report.tex) |
| **A2** | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [70177893_A2_Report.pdf](A2_Concrete_Strength/report/70177893_A2_Report.pdf) | [A2_Report.tex](A2_Concrete_Strength/report/source/A2_Report.tex) |
| **A3** | [A3_notebook.ipynb](A3_Dry_Bean_Classification/A3_notebook.ipynb) | [70177893_A3_Report.pdf](A3_Dry_Bean_Classification/report/70177893_A3_Report.pdf) | [A3_Report.tex](A3_Dry_Bean_Classification/report/source/A3_Report.tex) |
| **B1** | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177893_B1_Report.pdf](B1_Fake_Job_Postings/report/70177893_B1_Report.pdf) | [B1_Report.tex](B1_Fake_Job_Postings/report/source/B1_Report.tex) |
| **B2** | [B2_notebook.ipynb](B2_Wine_Review_Scores/B2_notebook.ipynb) | [70177893_B2_Report.pdf](B2_Wine_Review_Scores/report/70177893_B2_Report.pdf) | [B2_Report.tex](B2_Wine_Review_Scores/report/source/B2_Report.tex) |
| **B3** | [B3_notebook.ipynb](B3_Clothing_Review_Ratings/B3_notebook.ipynb) | [70177893_B3_Report.pdf](B3_Clothing_Review_Ratings/report/70177893_B3_Report.pdf) | [B3_Report.tex](B3_Clothing_Review_Ratings/report/source/B3_Report.tex) |
| **C1** | [C1_notebook.ipynb](C1_English_Urdu_Translation/C1_notebook.ipynb) | [70177893_C1_Report.pdf](C1_English_Urdu_Translation/report/70177893_C1_Report.pdf) | [C1_Report.tex](C1_English_Urdu_Translation/report/source/C1_Report.tex) |
| **C2** | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [70177893_C2_Report.pdf](C2_News_Summarisation/report/70177893_C2_Report.pdf) | [C2_Report.tex](C2_News_Summarisation/report/source/C2_Report.tex) |
| **C3** | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70177893_C3_Report.pdf](C3_Image_Captioning/report/70177893_C3_Report.pdf) | [C3_Report.tex](C3_Image_Captioning/report/source/C3_Report.tex) |
