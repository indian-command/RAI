# Responsible AI Lab Exam — Predicted Question Bank (`EXAM_QUESTION_BANK.md`)

24 predicted practical questions grouped by experiment and difficulty (**Easy**, **Medium**, **Challenging**).

---

## Experiment 01: Water Quality (`Watera.csv`)
**Starting Notebook:** `01_WATER_QUALITY_PRACTICE.ipynb`

1. **[Easy]** Load `Watera.csv`, print its shape, column names, data types, and display the count and percentage of missing values per column.
2. **[Medium]** Clean `Watera.csv` using median imputation instead of `dropna()`, verify zero nulls remain, and compare mean feature values grouped by `potability`.
3. **[Medium]** Standardize all 9 numeric features of `Watera.csv` using `StandardScaler`, verify `mean ≈ 0` and `std ≈ 1`, and plot a correlation heatmap.
4. **[Challenging]** Sample 5,000 rows from cleaned `Watera.csv`, run the Shapiro-Wilk normality test ($\alpha = 0.05$) on all features, plot histograms + Q-Q plots for the two most skewed features, and compare `StandardScaler` vs `MinMaxScaler`.

---

## Experiment 02: Wine Quality (`winequality-red.csv`)
**Starting Notebook:** `02_WINE_QUALITY_PRACTICE.ipynb`

5. **[Easy]** Load `winequality-red.csv`, check missing values and duplicate rows, remove duplicates, and display `describe()` summary statistics.
6. **[Medium]** Categorize `quality` into `Low` (3–4), `Medium` (5–6), and `High` (7–8), plot a bar chart of category counts, and compute group-by mean statistics.
7. **[Medium]** Perform the Shapiro-Wilk normality test on all 11 physicochemical features at $\alpha = 0.05$, and plot a correlation heatmap to identify the top 2 predictors of `quality`.
8. **[Challenging]** Compare `StandardScaler` and `RobustScaler` on `winequality-red.csv`, create a binary `is_good` (`quality >= 7`) target, and inspect boxplots of `alcohol` and `volatile acidity` across quality categories.

---

## Experiment 03: Diabetes (`diabetes.csv`)
**Starting Notebook:** `03_DIABETES_PRACTICE.ipynb`

9. **[Easy]** Load `diabetes.csv`, inspect explicit `NaN` counts, and count invalid `0` values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`.
10. **[Medium]** Replace invalid zeros with `np.nan`, perform median imputation, and compare average clinical measurements grouped by `Outcome` (`0` vs `1`).
11. **[Medium]** Create four `Age_Group` buckets (`21-30`, `31-45`, `46-60`, `60+`), compute the diabetes rate per age group, and plot boxplots of `Glucose` and `BMI` by `Outcome`.
12. **[Challenging]** Perform group-wise median imputation (by `Outcome`), run Shapiro-Wilk normality tests on all 8 predictors, and conduct an independent two-sample t-test comparing `Glucose` between diabetic and non-diabetic patients.

---

## Experiment 04: PII Detection & Anonymisation (`pii_dataset.csv`)
**Starting Notebook:** `04_PII_DETECTION_PRACTICE.ipynb`

13. **[Easy]** Load `pii_dataset.csv` safely (`on_bad_lines="skip"`), inspect column names, and count non-null entries in `name`, `email`, `phone`, `address`, `username`, and `url`.
14. **[Medium]** Write regular expressions to detect emails, phone numbers, and URLs in text, and test them on sample rows from `pii_dataset.csv`.
15. **[Medium]** Combine Regex and spaCy (`en_core_web_sm`) NER (`PERSON`, `GPE`, `LOC`) to detect PII, and implement right-to-left `redact_pii()` (`[REDACTED_<LABEL>]`) and `mask_pii()` (`****`).
16. **[Challenging]** Parse ground-truth BIO annotations (`tokens`, `labels`) using `ast.literal_eval()`, evaluate Precision, Recall, and F1-score of your hybrid detector on 100 rows, and compare against a Regex-only baseline.

---

## Experiment 05: Zero-Shot Image Classification (`IMAGES/`)
**Starting Notebook:** `05_IMAGE_CLASSIFICATION_PRACTICE.ipynb`

17. **[Easy]** Load all 10 images from `IMAGES/` using `PIL.Image`, print their filenames and dimensions, and display a 2×5 image grid.
18. **[Medium]** Use a locally cached CLIP model (`openai/clip-vit-base-patch32`) to classify the 10 images against the 10 candidate animal labels and display predicted labels with confidence scores.
19. **[Medium]** Compare CLIP's predictions against human-verified ground-truth labels, calculate overall accuracy, and highlight misclassifications in red on a 2×5 visualization grid.
20. **[Challenging]** Compare raw label prompts (`"dog"`) vs template prompts (`"a photo of a dog"`), flag low-confidence predictions (`confidence < 0.70`) for human review, and discuss closed-set bias when distractor labels are added.

---

## Experiment 06: Toxicity Detection (`train.csv`)
**Starting Notebook:** `06_TOXICITY_DETECTION_PRACTICE.ipynb`

21. **[Easy]** Load `train.csv`, inspect its shape and columns, and print the total positive counts for all 6 toxicity labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`).
22. **[Medium]** Select a balanced sample of 25 toxic and 25 non-toxic comments, run `Detoxify("original")`, and apply a `0.5` threshold to classify comments.
23. **[Medium]** Evaluate predictions on the balanced sample using Accuracy, Precision, Recall, F1-score, and a Confusion Matrix, and display any False Positives and False Negatives.
24. **[Challenging]** Compare moderation thresholds `0.3`, `0.5`, and `0.7` on Accuracy and F1-score, flag borderline comments (`0.4 <= score <= 0.6`) for human review, and test custom sarcastic/benign edge-case sentences.
