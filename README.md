# 🧠 NeuroDetect — Early-Stage Alzheimer's Detection System

A Django-based clinical decision support web application that uses **Machine Learning (Gradient Boosting)** to detect early-stage Alzheimer's disease and Mild Cognitive Impairment (MCI) from clinical and neuroimaging features.

---

## 📋 Project Overview

NeuroDetect helps clinicians assess Alzheimer's risk by analyzing:
- Cognitive assessment scores (MMSE, CDR, domain scores)
- Brain volumetric measurements (eTIV, NWBV, ASF)
- Genetic risk factors (APOE-ε4 alleles, family history)
- Demographic factors (age, education, socioeconomic status)

The ML model classifies patients into three categories:
| Label | Description |
|-------|-------------|
| **Cognitively Normal** | No significant impairment |
| **Mild Cognitive Impairment (MCI)** | Early warning stage — monitor closely |
| **Alzheimer's Disease** | Early indicators — urgent specialist referral |

---

## 🏗️ Project Structure

```
alzheimer_detection/
├── core/                        # Django project config
│   ├── settings.py
│   └── urls.py
├── alzheimer_app/               # Main application
│   ├── models.py                # PatientAssessment model
│   ├── views.py                 # Dashboard, assessment, result, history
│   ├── forms.py                 # AssessmentForm with validation
│   ├── ml_service.py            # ML model loading & prediction
│   ├── urls.py                  # URL routing
│   └── templates/alzheimer_app/
│       ├── base.html            # Layout with sidebar navigation
│       ├── dashboard.html       # Stats, charts, recent records
│       ├── assessment.html      # Multi-section patient form
│       ├── result.html          # Prediction result with confidence scores
│       └── history.html         # Filterable/searchable records table
├── utils/
│   ├── train_model.py           # ML training script
│   ├── alzheimer_model.pkl      # Trained model (auto-generated)
│   └── feature_names.pkl        # Feature list (auto-generated)
├── media/                       # Uploaded files
├── requirements.txt
└── manage.py
```

---

## ⚙️ Setup & Installation

### 1. Clone / Extract the project
```bash
cd alzheimer_detection
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the ML model
```bash
python utils/train_model.py
```
This generates `utils/alzheimer_model.pkl` and `utils/feature_names.pkl`.

### 5. Run migrations
```bash
python manage.py migrate
```

### 6. (Optional) Create superuser for admin panel
```bash
python manage.py createsuperuser
```

### 7. Start the development server
```bash
python manage.py runserver
```

Visit: **http://127.0.0.1:8000/**

---

## 🤖 Machine Learning Details

### Algorithm
**Gradient Boosting Classifier** (scikit-learn) wrapped in a `Pipeline` with `StandardScaler`.

### Features Used (15 total)

| Feature | Description |
|---------|-------------|
| `age` | Patient age (years) |
| `mmse` | Mini-Mental State Exam (0–30) |
| `cdr` | Clinical Dementia Rating (0, 0.5, 1, 2, 3) |
| `educ` | Years of formal education |
| `ses` | Socioeconomic status (1–5) |
| `etiv` | Estimated Total Intracranial Volume (cm³) |
| `nwbv` | Normalized Whole Brain Volume |
| `asf` | Atlas Scaling Factor |
| `memory_score` | Episodic & working memory (0–100) |
| `attention_score` | Sustained & divided attention (0–100) |
| `language_score` | Verbal fluency & naming (0–100) |
| `visuospatial_score` | Spatial reasoning (0–100) |
| `gender` | Binary encoded (0=F, 1=M) |
| `family_history` | First-degree relative with AD (0/1) |
| `apoe4` | APOE-ε4 allele count (0, 1, 2) |

### Model Performance (on held-out test set)
```
              precision    recall  f1-score
Healthy           1.00      1.00      1.00
MCI               0.97      1.00      0.99
Alzheimer's       1.00      0.97      0.98
Accuracy: 99%
```

> ⚠️ Model is trained on **synthetic data** modeled after the OASIS dataset distribution. For production use, retrain with real clinical data.

---

## 📡 REST API

### POST `/api/predict/`
Run a prediction without saving to the database.

**Request body (JSON):**
```json
{
  "patient_age": 75,
  "mmse_score": 22,
  "cdr_score": 1,
  "education_years": 12,
  "socioeconomic_status": 3,
  "etiv": 1410,
  "nwbv": 0.75,
  "asf": 1.28,
  "memory_score": 55,
  "attention_score": 60,
  "language_score": 58,
  "visuospatial_score": 53,
  "gender": "F",
  "family_history": true,
  "apoe4_alleles": 1
}
```

**Response:**
```json
{
  "success": true,
  "prediction": "mci",
  "confidence_healthy": 3.2,
  "confidence_mci": 71.5,
  "confidence_alzheimer": 25.3,
  "risk_score": 62.7
}
```

---

## 🔒 Medical Disclaimer

This system is intended **for research and clinical decision support only**. It must not replace professional medical diagnosis. All results should be reviewed and interpreted by a qualified neurologist or geriatrician.

---

## 🛠️ Extending the Project

### Retrain with real data
Replace `generate_synthetic_dataset()` in `utils/train_model.py` with your own CSV loader:
```python
import pandas as pd
df = pd.read_csv('oasis_longitudinal.csv')
```

### Add new features
1. Add field to `PatientAssessment` model
2. Add to `AssessmentForm`
3. Update `feature_vec` in `ml_service.py`
4. Retrain the model

### Switch ML algorithm
In `train_model.py`, swap `GradientBoostingClassifier` with:
- `RandomForestClassifier` — faster training
- `SVC(probability=True)` — good for small datasets
- `XGBClassifier` (requires xgboost) — higher accuracy potential
