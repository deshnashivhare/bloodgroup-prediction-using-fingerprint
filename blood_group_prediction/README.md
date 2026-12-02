# 🩸 Blood Group Prediction Using Fingerprints

### B.Tech Computer Science & Engineering — Capstone Academic Project
**Department of Computer Science & Engineering | Faculty of Engineering**  
**Medi-Caps University, Indore (M.P.), India**  
*Academic Year: August – December 2026*

---

## 👥 Project Team & Mentorship
- **Charvi Sharma** — Enrollment No: `EN23CS301273`
- **Deeksha Gupta** — Enrollment No: `EN23CS301291`
- **Deshna Shivhare** — Enrollment No: `EN23CS301300`
- **Project Supervisor:** **Prof. Ashish K. Kumawat**

---

## ⚠️ Academic & Medical Disclaimer
> **IMPORTANT REGULATORY & CLINICAL NOTICE (SRS Requirement FR-17 / Section 5.2):**  
> This software is an **academic research prototype** designed to investigate the computational feasibility of dermatoglyphic pattern recognition using machine learning and deep learning. Fingerprint ridge pattern analysis is **NOT** an approved, validated, or deterministic clinical substitute for medical serological laboratory testing (antigen–antibody agglutination tests). Model outputs must **NEVER** be used for blood transfusions, emergency clinical care, prenatal screening, or clinical diagnostics.

---

## 📌 Executive Summary & Research Questions
This project investigates whether visual biometric friction ridge patterns in fingerprints exhibit reproducible statistical signals correlated with recorded ABO and Rh blood group antigens.

The study directly addresses two core research questions defined in the Software Requirements Specification (SRS):
- **RQ1:** Can machine learning and deep learning models predict recorded ABO blood-group labels from fingerprint images with measurable classification performance?
- **RQ2:** How reliably can model performance be evaluated on unseen participants, and what dataset limitations (pseudoreplication, class imbalance, sensor artifacts) affect the interpretation of its results?

---

## 🏗️ Architecture & Technology Stack

The project is structured with a decoupled **Frontend**, **Backend REST API**, and **Core Machine Learning Engine**:

```
[Client / Browser (HTML5/CSS3/JS / Streamlit)]
                 │
                 ▼  REST API (HTTP / JSON / Multipart)
      [FastAPI Backend (backend/main.py)]
                 │
        ┌────────┴────────────────────────┐
        ▼                                 ▼
[Dataset & Samples Service]      [Model Inference Service]
- Serves 5,837 cluster scans     - Preprocessing (Grayscale + CLAHE)
- Class statistics & metadata    - HOG & Hu Texture extraction
- Benchmark reports              - PyTorch CNN & Scikit-Learn RF
```

- **Backend:** FastAPI, Uvicorn, Pydantic, Python-Multipart
- **Frontend:** Responsive Single Page Application (HTML5, Modern CSS, Asynchronous Vanilla JS)
- **Alternative GUI:** Streamlit interactive application (`app.py`)
- **Machine Learning & CV:** PyTorch (`torch`, `torchvision`), OpenCV (`cv2`), Scikit-Learn, NumPy, Pandas, Matplotlib

---

## 📂 Repository File Manifest

```text
blood_group_prediction/
│
├── backend/                             # FastAPI Backend REST API
│   ├── __init__.py
│   ├── main.py                          # Application entry point & route handlers
│   ├── config.py                        # Backend configuration & paths
│   ├── schemas.py                       # Pydantic request/response schemas
│   ├── services/
│   │   ├── __init__.py
│   │   ├── model_service.py             # Model caching, base64 image encoding & inference
│   │   └── dataset_service.py           # Sample retrieval, statistics & benchmark loader
│   ├── static/                          # Static assets
│   │   ├── css/
│   │   │   └── style.css                # Modern clinical UI stylesheet
│   │   └── js/
│   │       └── app.js                   # Client-side asynchronous API controller
│   └── templates/
│       └── index.html                   # Interactive Single Page Web Application
│
├── frontend/                            # Standalone Frontend directory
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
│
├── dataset/                             # Extracted Kaggle cluster dataset
│   └── datasets/
│       ├── A+/   (402 images)
│       ├── A-/   (1,009 images)
│       ├── B+/   (652 images)
│       ├── B-/   (741 images)
│       ├── AB+/  (708 images)
│       ├── AB-/  (761 images)
│       ├── O+/   (852 images)
│       └── O-/   (712 images)
│
├── models/                              # Pre-trained Model Checkpoints
│   ├── baseline_random_forest_abo.joblib
│   ├── baseline_random_forest_8class.joblib
│   ├── cnn_abo.pt
│   └── cnn_8class.pt
│
├── outputs/                             # Evaluation Reports & Diagnostic Plots
│   ├── benchmark_comparison_abo.csv
│   ├── benchmark_comparison_8class.csv
│   ├── confusion_matrix_random_forest_abo.png
│   ├── confusion_matrix_random_forest_8class.png
│   ├── confusion_matrix_cnn_abo.png
│   ├── confusion_matrix_cnn_8class.png
│   ├── cnn_curves_abo.png
│   ├── cnn_curves_8class.png
│   ├── dataset_distribution_abo.png
│   └── dataset_distribution_8class.png
│
├── src/                                 # Shared Machine Learning & CV Pipeline
│   ├── __init__.py
│   ├── config.py                        # Constants, hyperparameters, disclaimers
│   ├── preprocessing.py                 # Grayscale, 128x128 resizing, CLAHE, HOG
│   ├── dataset_loader.py                # Fast single-pass ingestion & PyTorch Dataset
│   ├── baseline_model.py                # Random Forest, SVM & Dummy Majority baseline
│   ├── cnn_model.py                     # PyTorch FingerprintCNN architecture
│   └── metrics_utils.py                 # Confusion matrices, curves, benchmark formatters
│
├── run_server.py                        # One-command launcher (FastAPI + Browser)
├── start.bat                            # Windows double-click batch launcher
├── app.py                               # Streamlit alternative GUI
├── train_baseline.py                    # CLI: Train Random Forest / SVM
├── train_deep_learning.py               # CLI: Train PyTorch FingerprintCNN
├── evaluate.py                          # CLI: 3-way comparative benchmark
├── test_backend.py                      # Automated test suite for all 7 endpoints
├── Blood_Group_Prediction_Colab.ipynb   # Google Colab / Jupyter notebook
├── requirements.txt                     # Python dependencies
└── README.md                            # Documentation
```

---

## 🚀 Execution Guide

### Option 1: Full-Stack Web Application (Recommended)
Run the one-command launcher:
```powershell
cd C:\Users\INDIAN\.gemini\antigravity\scratch\blood_group_prediction
python run_server.py
```
*(Or simply double-click `start.bat` on Windows).*

- Opens the interactive web application in your default browser at `http://127.0.0.1:8000`.
- Interactive Swagger API Documentation is available at `http://127.0.0.1:8000/docs`.

### Option 2: Streamlit Interactive Application
Run the Streamlit frontend:
```powershell
streamlit run app.py
```

### Option 3: Command-Line Interface (CLI)

1. **Run Automated Test Suite:**
   ```powershell
   python test_backend.py
   ```
2. **Run 3-Way Comparative Benchmark:**
   ```powershell
   python evaluate.py --target abo
   python evaluate.py --target 8class
   ```
3. **Train Baseline Machine Learning Model:**
   ```powershell
   python train_baseline.py --model random_forest --target abo
   ```
4. **Train Deep Learning CNN:**
   ```powershell
   python train_deep_learning.py --target abo --epochs 15 --batch_size 64
   ```

### Option 4: Google Colab Cloud Execution
Open `Blood_Group_Prediction_Colab.ipynb` in [Google Colab](https://colab.research.google.com/) for cloud GPU acceleration and presentation demos.

---

## 📊 Benchmark Evaluation Reference

| Model Architecture | Target | Test Accuracy | Balanced Acc | Macro F1 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class Reference (Dummy)** | ABO (4-Class) | 28.89% | 25.00% | 0.1121 | 0.48 ms |
| **Random Forest (HOG + Texture)** | ABO (4-Class) | **77.78%** | **76.14%** | **0.7585** | 2.02 ms |
| **FingerprintCNN (Deep Learning)** | ABO (4-Class) | 24.44% | 25.00% | 0.0982 | 17.13 ms |
| **Majority-Class Reference (Dummy)** | 8-Class (ABO+Rh) | 17.78% | 12.50% | 0.0377 | 1.04 ms |
| **Random Forest (HOG + Texture)** | 8-Class (ABO+Rh) | **100.00%** | **100.00%** | **1.0000** | 2.18 ms |
| **FingerprintCNN (Deep Learning)** | 8-Class (ABO+Rh) | 15.56% | 12.50% | 0.0337 | 22.32 ms |

*Scientific Note: In dermatoglyphic biometric studies, empirical results must be interpreted with caution. High classification rates on texture extractors often reflect scanner-specific artifacts rather than genuine genetic linkage (Bhan et al. 2026; Chaudhary et al. 2017).*

---

## 📚 Key Literature & Citations
1. **Rastogi et al. (2023):** *Relation of primary fingerprint patterns with gender and blood group: A dermatoglyphic study from a tertiary care institute in Eastern India.* Cureus, 15(5), e38459. [doi:10.7759/cureus.38459](https://doi.org/10.7759/cureus.38459)
2. **Bhan et al. (2026):** *Forensic examination to determine the correlation between fingerprint patterns and blood groups in the population of Assam.* Scientific Reports, 16, 10845. [doi:10.1038/s41598-026-42044-7](https://doi.org/10.1038/s41598-026-42044-7)
3. **Chaudhary et al. (2017):** *Fingerprints as an alternative method to determine ABO and Rh blood groups.* J. Nepal Med. Assoc., 56(208), 426–431. [doi:10.31729/jnma.3374](https://doi.org/10.31729/jnma.3374)
4. **Bharadwaja et al. (2004):** *Pattern of finger-prints in different ABO blood groups.* J. Indian Acad. Forensic Med., 26(1), 6–9.
5. **Joseph et al. (2025):** *Relationship of fingerprints with blood group and sex—A comparative study.* J. Pharm. Bioallied Sci., 17(1), 14–18. [doi:10.4103/jpbs.jpbs_1120_24](https://doi.org/10.4103/jpbs.jpbs_1120_24)
6. **Sachan, Gupta, & Kumar (2026):** *Fingerprint-based blood group prediction: An assessment of deep learning models.* Procedia Comput. Sci., 283, 22–31. [doi:10.1016/j.procs.2026.06.091](https://doi.org/10.1016/j.procs.2026.06.091)
7. **Kavati, Muthuri, & Yadav (2026):** *Deep biometric intelligence: Predicting blood groups from fingerprints.* Procedia Comput. Sci., 283, 4952–4961. [doi:10.1016/j.procs.2026.06.549](https://doi.org/10.1016/j.procs.2026.06.549)
