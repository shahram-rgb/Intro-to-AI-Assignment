# Final Verification Checklist — AI-101 ML Assignment (All 9 Tasks)

**Student:** Shahram Hassan (`70177893`, `BS RAI 5th B`)  
**Repository:** https://github.com/shahram-rgb/Intro-to-AI-Assignment  

## Task-by-Task Verification Table

| Task | Dataset Acquired | Notebook Executed Top-to-Bottom | Figures & Outputs Saved | 2-Page IEEE PDF Compiled | All Analysis Questions Answered | >=5 Meaningful Git Commits | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1 — Breast Cancer Diagnosis** | Yes | Yes (13/13 code cells) | Yes (5 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes | **Completed and verified** |
| **A2 — Concrete Strength** | Yes | Yes | Yes (4 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (5 commits) | **Completed and verified** |
| **A3 — Dry Bean Varieties** | Yes | Yes | Yes (3 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (5 commits) | **Completed and verified** |
| **B1 — Fake Job Postings** | Yes | Yes | Yes (2 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (6 commits) | **Completed and verified** |
| **B2 — Wine Review Scores** | Yes | Yes | Yes (2 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (6 commits) | **Completed and verified** |
| **B3 — Clothing Review Ratings** | Yes | Yes | Yes (3 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (6 commits) | **Completed and verified** |
| **C1 — English→Urdu NMT** | Yes | Yes | Yes (4 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (5 commits) | **Completed and verified** |
| **C2 — News Summarisation (XSum)** | Yes | Partial (EDA & Lead-1 executed; BiGRU & `t5-small` skipped on CPU-only host) | Yes (1 fig, JSON/CSVs) | Yes (2 pages, honest GPU status) | Partial (Lead-1 & truncation answered; 20-summary hallucination audit requires GPU run) | Yes (6+ commits) | **Blocked by external requirement** |
| **C3 — Image Captioning (Flickr8k)** | Yes | Yes | Yes (3 figs, JSON/CSVs) | Yes (2 pages) | Yes | Yes (5 commits) | **Completed and verified** |

## Repository-Wide Checks
- `config/student_config.json`: Present and configured.
- `README.md`, `AI_DISCLOSURE.md`, `requirements.txt`, `.gitignore`: Present and complete.
- Every task folder contains `<TaskID>_notebook.ipynb`, `data/README.md`, `figures/`, `outputs/`, `report/70177893_<TaskID>_Report.pdf`, and `report/source/<TaskID>_Report.tex`.
- **External Requirements / Remaining Actions:**
  1. **GPU Runtime for Task C2:** Run `C2_News_Summarisation/C2_notebook.ipynb` on a T4 GPU (Google Colab or Kaggle) to train Model 1 (`BiGRU+Attn`) and Model 2 (`t5-small` for 3 epochs; local CPU benchmark was `17.67 s/batch` $\approx 12.27\text{ h/epoch}$), inspect the 20 generated summaries for hallucinations, and update `C2_Report.tex` with the GPU results.
  2. **GitHub Remote & Visibility:** Add the GitHub remote (`https://github.com/shahram-rgb/Intro-to-AI-Assignment.git`), push `main` and the `submission` tag, and verify public visibility in an incognito browser before sharing the link with the Class Representative.
