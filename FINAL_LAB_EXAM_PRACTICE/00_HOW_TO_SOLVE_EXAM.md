# How to Solve the Responsible AI Lab Exam (`00_HOW_TO_SOLVE_EXAM.md`)

---

## 1. How to Identify What the Question Is Asking

Read the exam question and look for **keywords** + **the dataset name**:

| Keywords in Exam Question | Technique / Topic |
| :--- | :--- |
| *missing values, dropna, imputation, StandardScaler, groupby, potability* | Data Preprocessing & EDA (Lab 1) |
| *normality test, Shapiro-Wilk, p-value, alpha=0.05, Q-Q plot, histogram* | Statistical Normality Analysis (Lab 2) |
| *invalid zeros, replace 0 with NaN, median imputation, age groups* | Medical Data Cleaning & Grouping (Lab 1 + Lab 2) |
| *PII, personal information, regex, spaCy NER, redact, mask, precision/recall/F1* | PII Detection & Anonymisation (Lab 3) |
| *zero-shot, CLIP, image classification, confidence score, human verification* | Image Classification Reliability (Lab 4) |
| *toxicity, hate speech, Detoxify, threshold 0.5, false positives/negatives* | Toxicity Detection in Text (Lab 5) |

---

## 2. Dataset-to-Notebook Mapping

| Dataset Given in Exam | Starting Notebook |
| :--- | :--- |
| `Watera.csv` | `01_WATER_QUALITY_PRACTICE.ipynb` |
| `winequality-red.csv` | `02_WINE_QUALITY_PRACTICE.ipynb` |
| `diabetes.csv` | `03_DIABETES_PRACTICE.ipynb` |
| `pii_dataset.csv` | `04_PII_DETECTION_PRACTICE.ipynb` |
| `IMAGES/` | `05_IMAGE_CLASSIFICATION_PRACTICE.ipynb` |
| `train.csv` | `06_TOXICITY_DETECTION_PRACTICE.ipynb` |

---

## 3. Important Python Functions to Remember

- **Inspection & Cleaning:** `df.shape`, `df.dtypes`, `df.isnull().sum()`, `df.duplicated().sum()`, `df.dropna()`, `df.fillna(df.median(numeric_only=True))`, `df.replace(0, np.nan)`
- **Grouping & Binning:** `df.groupby(col).mean()`, `pd.cut(series, bins=[...], labels=[...])`
- **Scaling:** `StandardScaler().fit_transform(X)`, `MinMaxScaler().fit_transform(X)`
- **Normality:** `stats.shapiro(series)` (sample $\le 5000$), `stats.probplot(series, dist="norm", plot=plt)`
- **Visualisation:** `plt.hist()`, `sns.boxplot()`, `sns.heatmap(df.corr(), annot=True, cmap="coolwarm")`
- **PII / NLP:** `re.finditer(pattern, text)`, `spacy.load("en_core_web_sm")`, `ast.literal_eval()`
- **Vision / Toxicity:** `CLIPProcessor` + `CLIPModel` (`local_files_only=True`), `Detoxify("original")`
- **Metrics:** `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`

---

## 4. Common Errors & Quick Fixes

1. **`FileNotFoundError`:** Check the exact filename (`Watera.csv` vs `winequality-red.csv`) and use `find_dataset()`.
2. **`ParserError` on `pii_dataset.csv`:** Always pass `on_bad_lines="skip", engine="python"`.
3. **Shapiro-Wilk Warning (`N > 5000`):** On `Watera.csv` (100k rows), sample 5,000 rows first: `df_clean.sample(5000, random_state=42)`.
4. **Detoxify/CLIP Hanging on 561k rows:** Never pass all 561k rows of `train.csv` to `Detoxify`; take a balanced sample (`25` toxic + `25` non-toxic).
5. **String Index Shift in PII Redaction:** Always sort spans `reverse=True` (right-to-left) before slicing `text[:start] + ... + text[end:]`.
6. **Zero-Encoded Missingness in `diabetes.csv`:** `isnull().sum()` returns `0`! Replace `0` with `np.nan` in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` before `fillna()`.

---

## 5. How to Execute Notebooks in Jupyter

- **Terminal:** `jupyter notebook` (opens in browser) → open the `.ipynb` → **Run → Run All Cells**.
- **VS Code / Antigravity:** Open the `.ipynb` → select Python kernel (`anaconda3`) → click **Run All**.

---

## 6. How to Modify Code When the Examiner Changes the Question

- *"Use median imputation instead of dropna"* → Replace `df.dropna()` with `df.fillna(df.median(numeric_only=True))`.
- *"Use MinMaxScaler instead of StandardScaler"* → Swap `StandardScaler` with `MinMaxScaler`.
- *"Change threshold from 0.5 to 0.7"* → Change `THRESHOLD = 0.5` to `THRESHOLD = 0.7`.
- *"Add a boxplot / correlation heatmap"* → Copy the `sns.boxplot(...)` or `sns.heatmap(...)` block from Section 6 (Exam Variations).

---

## 7. Last-Minute Revision Checklist

- [ ] **Shapiro-Wilk rule:** $p > 0.05 \rightarrow$ Normal; $p \le 0.05 \rightarrow$ Not Normal.
- [ ] **Diabetes invalid zeros:** `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` (`Pregnancies=0` is valid!).
- [ ] **PII redaction order:** Right-to-left (`reverse=True`).
- [ ] **CLIP prompt:** `"a photo of a {label}"`, `.convert("RGB")`, `local_files_only=True`.
- [ ] **Toxicity:** Balanced sample first, threshold `0.5`, explain False Positives vs False Negatives.
