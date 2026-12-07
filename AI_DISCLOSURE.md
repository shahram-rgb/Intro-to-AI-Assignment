# AI Use Disclosure — AI-101 Machine Learning Assignment (All 9 Tasks)

**Student:** Shahram Hassan  
**Roll Number:** 70177893  
**Section:** BS RAI 5th B  
**Course:** AI-101 Introduction to Artificial Intelligence (Fall 2026)  
**Instructor:** Dr. Muhammad Awais  

---

## General Disclosure Statement

I used **Antigravity AI Assistant (Google DeepMind / Gemini)** for code generation, debugging scikit-learn and PyTorch pipelines, designing matplotlib/seaborn visualisations, troubleshooting LaTeX two-column formatting, and drafting report prose across all nine tasks.

For every task, I verified the generated code by executing the Jupyter notebooks top-to-bottom in Python 3.11.14 on the official datasets, inspecting saved JSON/CSV outputs, visually verifying all generated figures and compiled PDF pages, and cross-checking every numerical table entry in the nine reports against the executed notebook outputs. No metrics or experimental results were fabricated; where local CPU hardware prevented training Task C2's `BiGRU+Attention` and `t5-small` models within practical bounds, the limitation and empirical CPU benchmark ($17.67\text{ s/batch}$, $\approx 12.27\text{ h/epoch}$) are explicitly documented.

All experiments, results, and analysis in this repository were produced and checked by me, and I take full responsibility for this work.

---

## Task-by-Task Breakdown

- **Task A1 (`A1_Breast_Cancer_Diagnosis`):** AI assisted with `GridSearchCV` pipeline boilerplate, threshold-sweep plotting, and `A1_Report.tex` formatting. Verified by full top-to-bottom execution and matching `outputs/results_a1.json`.
- **Task A2 (`A2_Concrete_Strength`):** AI assisted with `Water_Cement_Ratio`/`Log_Age` ablation code, residual/permutation-importance plotting, and `A2_Report.tex`. Verified by full execution and matching `outputs/results_a2.json`.
- **Task A3 (`A3_Dry_Bean_Classification`):** AI assisted with stratified 70/15/15 validation tuning loops, PCA dimensionality experiment ($k=2,4,8,16$), 7×7 confusion matrix plotting, and `A3_Report.tex`. Verified by full execution and matching `outputs/results_a3.json`.
- **Task B1 (`B1_Fake_Job_Postings`):** AI assisted with `ColumnTransformer` mixed-modality preprocessing, missingness indicators, training-only oversampling, PR-curve plotting, and `B1_Report.tex`. Verified by full execution and matching `outputs/results_b1.json`.
- **Task B2 (`B2_Wine_Review_Scores`):** AI assisted with pre-split deduplication, leakage diagnostic, points-band MAE stratification, Ridge word-weight extraction, and `B2_Report.tex`. Verified by full execution and matching `outputs/results_b2.json`.
- **Task B3 (`B3_Clothing_Review_Ratings`):** AI assisted with `ColumnTransformer` pipelines, 5-class and 3-class reframing evaluation, error-example extraction, and `B3_Report.tex`. Verified by full execution and matching `outputs/results_b3.json`.
- **Task C1 (`C1_English_Urdu_Translation`):** AI assisted with OPUS-100 sequential cleaning filters, SentencePiece BPE-8k training, PyTorch BiGRU+Bahdanau attention encoder–decoder, beam search ($k=4$), MarianMT evaluation, RTL Urdu rendering via `arabic_reshaper`/`python-bidi`, and `C1_Report.tex`. Verified by full execution and matching `outputs/results_c1.json`.
- **Task C2 (`C2_News_Summarisation`):** AI assisted with XSum 20k/1k/1k sampling, novel-bigram/truncation diagnostics, Lead-1 ROUGE evaluation, GPU-ready BiGRU+Attention and `t5-small` training cells, and `C2_Report.tex`. Local CPU execution verified dataset statistics and Lead-1 ROUGE (`outputs/results_c2.json`); neural training cells remain gated on CUDA GPU availability.
- **Task C3 (`C3_Image_Captioning`):** AI assisted with image-level 6,000/1,000/1,091 splitting, `EfficientNet-B0` feature caching, Merge LSTM and Spatial Attention LSTM decoders, Greedy/Beam ($k=3,5$) decoding, qualitative example plots, and `C3_Report.tex`. Verified by full execution and matching `outputs/results_c3.json`.
