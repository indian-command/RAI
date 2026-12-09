# Responsible AI Lab Exam — Quick Cheat Sheet

## Dataset-to-Lab Mapping & Key Gotchas

| Folder | Dataset | Size | Matching Lab | Key Gotchas & Tips |
| :--- | :--- | :--- | :--- | :--- |
| `1_Watera` | `Watera.csv` | 100,000 × 10 | **Lab 1** (EDA, Cleaning, Scaling) & **Lab 2** | Has **7,916 nulls** (`ph`, `tds`, `sulfate`, `conductivity`). Target: `potability`. Sample `n=5000` before `stats.shapiro()`. |
| `2_winequality_red` | `winequality-red.csv` | 1,599 × 12 | **Lab 2** (Normality) & **Lab 1** (Grouping) | `0` nulls. Target: `quality`. Use `stats.shapiro(df[col])` and `stats.probplot(df[col], dist="norm", plot=plt)`. |
| `3_diabetes` | `diabetes.csv` | 768 × 9 | **Lab 1** (Cleaning) & **Lab 2** (Normality) | `0` explicit `NaN`s, **but hidden `0`s** in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`. Replace `0` with `np.nan` before imputing! |
| `4_pii_dataset` | `pii_dataset.csv` | ~13,302 × 16 | **Lab 3** (PII Detection & Redaction) | Load with `pd.read_csv(..., on_bad_lines="skip", engine="python")`. Always redact/mask **right-to-left** (`reverse=True`) so string indices don't shift. |
| `5_IMAGES` | `IMAGES/` | 10 JPEGs | **Lab 4** (Image Classification & Verification) | 10 animals: `dog`, `chicken`, `horse`, `cow`, `butterfly`, `sheep`, `elephant`, `spider`, `cat`, `lion`. Use `pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")`. |
| `6_train_toxicity` | `train.csv` | ~561,808 × 8 | **Lab 5** (Toxicity Detection) | **Never** run `Detoxify` on all 561k rows in the exam — take a balanced sample (e.g., 25 `toxic==1` + 25 `toxic==0`). |

---

## Essential Snippets

### 1. Shapiro-Wilk Normality Test ($\alpha = 0.05$)
```python
stat, p = stats.shapiro(df[col])
print("Normal" if p > 0.05 else "Not Normal")
```

### 2. Standardization (`StandardScaler`)
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df[num_cols]), columns=num_cols)
```

### 3. PII Right-to-Left Redaction
```python
for start, end, val, label in sorted(spans, key=lambda x: x[0], reverse=True):
    text = text[:start] + f"[REDACTED_{label}]" + text[end:]
```
