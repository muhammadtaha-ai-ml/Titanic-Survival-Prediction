# 🚢 Titanic: Logistic Regression & Random Forest

Predicting which passengers survived the Titanic disaster using Python and scikit-learn.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)
![CV Accuracy](https://img.shields.io/badge/CV%20Accuracy-83.7%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

This project is my solution to the Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic). It covers the full machine learning workflow: data exploration, cleaning, feature engineering, model building, hyperparameter tuning and creating a submission file.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Highlights](#-highlights)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Key Findings from the Data](#-key-findings-from-the-data)
- [Feature Engineering](#-feature-engineering)
- [Models and Results](#-models-and-results)
- [Visual Results](#-visual-results)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Technologies Used](#-technologies-used)
- [Skills Demonstrated](#-skills-demonstrated)
- [What I Learned](#-what-i-learned)
- [Future Improvements](#-future-improvements)
- [License](#-license)
- [Author](#-author)

---

## 🎯 Project Overview

On 15 April 1912, the RMS Titanic sank after hitting an iceberg. Not everyone had the same chance of survival. The goal of this project is to build a model that predicts whether a passenger **survived (1)** or **did not survive (0)** using details such as gender, passenger class, age and family size.

**Main goals:**
- Understand which factors affected survival.
- Build a clean, reusable preprocessing and modelling pipeline.
- Compare two models and tune the better one.
- Create a `submission.csv` file in the format Kaggle expects.

---

## ✨ Highlights

- **End-to-end workflow:** from raw CSV files to a ready-to-submit `submission.csv`.
- **Clean pipelines:** preprocessing and models are chained with scikit-learn `Pipeline` and `ColumnTransformer`, so the same steps apply to training, validation and test data.
- **Feature engineering:** three new features (`FamilySize`, `IsAlone`, `Title`) built from the raw columns.
- **Two models compared** on five metrics: accuracy, precision, recall, F1 score and ROC-AUC.
- **Systematic tuning:** `GridSearchCV` over 108 combinations with 5-fold cross-validation (540 fits), reaching about **83.7% CV accuracy**.
- **Reproducible:** fixed `random_state=42` and automatic data-path detection for Kaggle or a local computer.
- **Well documented:** every code cell in the notebook has a plain-language explanation of the code and its output.

---

## 📂 Dataset

The data comes from the Kaggle Titanic competition.

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `train.csv` | 891 | 12 | Passenger details and the target column `Survived` |
| `test.csv` | 418 | 11 | Passenger details without `Survived` (to be predicted) |
| `gender_submission.csv` | 418 | 2 | Example of the submission format |

**Column descriptions**

| Column | Meaning |
|--------|---------|
| `PassengerId` | Unique ID of the passenger |
| `Survived` | Target: 0 = died, 1 = survived |
| `Pclass` | Ticket class: 1 = first, 2 = second, 3 = third |
| `Name` | Passenger name |
| `Sex` | Gender |
| `Age` | Age in years |
| `SibSp` | Number of siblings / spouses on board |
| `Parch` | Number of parents / children on board |
| `Ticket` | Ticket number |
| `Fare` | Ticket price |
| `Cabin` | Cabin number |
| `Embarked` | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |

**Class balance in the training data:** 549 passengers died (61.6%) and 342 survived (38.4%).

---

## 🔄 Project Workflow

1. **Import libraries** — pandas, numpy, matplotlib, seaborn and scikit-learn.
2. **Load the data** — read `train.csv` and `test.csv`.
3. **Dataset overview** — shape, columns, data types, summary statistics and duplicate check.
4. **Exploratory Data Analysis (EDA)** — missing values, survival by gender and class, age and fare distributions, correlation heatmap.
5. **Data cleaning** — drop `Cabin`, fill missing `Age` with the median and missing `Embarked` with the most common value.
6. **Feature engineering** — create `FamilySize`, `IsAlone` and `Title`.
7. **Train / validation split** — 80% training (712 rows) and 20% validation (179 rows).
8. **Preprocessing pipeline** — imputing, scaling and one-hot encoding with `ColumnTransformer`.
9. **Model 1: Logistic Regression**
10. **Model 2: Random Forest**
11. **Model comparison** — accuracy, precision, recall, F1 score and ROC-AUC.
12. **Hyperparameter tuning** — `GridSearchCV` with 5-fold cross-validation.
13. **Final training and prediction** — retrain on all labelled data and predict the test set.
14. **Submission** — save `submission.csv` and run sanity checks.

---

## 🔍 Key Findings from the Data

- **Gender mattered the most.** Most women survived, while most men did not.
- **Passenger class mattered.** First-class passengers survived more often than third-class passengers, and most third-class passengers did not survive.
- **Age alone was a weak signal.** Survivors and non-survivors have a very similar median age (about 28), and the correlation between `Age` and `Survived` is only about -0.08.
- **Fare is linked to survival.** Higher fares are linked to higher survival (correlation about +0.26), mostly because fare and class are closely related (-0.55).
- **Missing data:** `Cabin` is missing for 77.1% of passengers, `Age` for 19.9% and `Embarked` for 0.2%.
- **Fare is heavily skewed.** Most people paid a small fare, while a few paid several hundred (maximum about 512).

---

## 🛠 Feature Engineering

| New feature | How it is created | Why it helps |
|-------------|-------------------|--------------|
| `FamilySize` | `SibSp + Parch + 1` | One number that shows the size of the travelling group |
| `IsAlone` | `1` if `FamilySize == 1`, otherwise `0` | Shows whether the passenger travelled alone |
| `Title` | Extracted from `Name` (Mr, Mrs, Miss, Master, ...) | Carries information about gender, age group and status |

**Preprocessing pipeline**

- **Numeric features** (`Age`, `Fare`, `SibSp`, `Parch`, `FamilySize`, `Pclass`, `IsAlone`): median imputation → `StandardScaler`
- **Categorical features** (`Sex`, `Embarked`, `Title`): most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")`

Using a scikit-learn `Pipeline` means the same cleaning is applied automatically to training, validation and test data.

---

## 📊 Models and Results

Both models were evaluated on the same validation set of 179 passengers.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.8156 | 0.7733 | 0.7838 | 0.7785 | 0.8885 |
| Random Forest | 0.8268 | 0.8209 | 0.7432 | 0.7801 | 0.8982 |

**Logistic Regression confusion matrix**

|  | Predicted: died | Predicted: survived |
|--|-----------------|---------------------|
| **Actual: died** | 88 | 17 |
| **Actual: survived** | 16 | 58 |

**Hyperparameter tuning (Random Forest)**

`GridSearchCV` tested 108 parameter combinations with 5-fold cross-validation (540 model fits in total).

| Parameter | Values tested | Best value |
|-----------|---------------|------------|
| `n_estimators` | 100, 200, 300 | 200 |
| `max_depth` | 5, 8, 10, None | 5 |
| `min_samples_split` | 2, 5, 10 | 2 |
| `min_samples_leaf` | 1, 2, 4 | 1 |

- **Best cross-validation accuracy:** 0.8370
- **Validation accuracy of the tuned model:** 0.8212

The tuned model scored slightly lower than the untuned forest on this single validation split (0.821 vs 0.827). The difference is small and within normal variation. The cross-validation score is the more reliable estimate, so the tuned settings were used for the final model.

**Final predictions:** the final model was retrained on all 891 labelled passengers and predicted **255 deaths and 163 survivors** for the 418 test passengers (about 39% survivors, which is close to the 38.4% in the training data).

---

## 🖼 Visual Results

**Survival by gender**

![Survival by gender](images/survival_by_gender.png)

**Survival by passenger class**

![Survival by passenger class](images/survival_by_class.png)

**Feature correlation heatmap**

![Correlation heatmap](images/correlation_heatmap.png)

**Logistic Regression confusion matrix**

![Confusion matrix](images/confusion_matrix_lr.png)

**Model accuracy comparison**

![Model accuracy comparison](images/model_accuracy_comparison.png)

---

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
│
├── images/
│   ├── survival_by_gender.png
│   ├── survival_by_class.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix_lr.png
│   └── model_accuracy_comparison.png
│
├── notebooks/
│   └── titanic_analysis.ipynb
│
├── outputs/
│   └── submission.csv
│
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### Option 1: On Kaggle

1. Create a new notebook on Kaggle and import `titanic_analysis.ipynb` (**File → Import Notebook**).
2. Click **Add Input → Competition** and add **Titanic - Machine Learning from Disaster**.
3. Click **Save Version → Save & Run All**.
4. Open the **Output** tab and click **Submit** to send `submission.csv` to the competition.

The notebook automatically finds the data inside `/kaggle/input` and saves the submission to `/kaggle/working/`.

### Option 2: On your own computer

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/titanic-survival-prediction.git
cd titanic-survival-prediction

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install the requirements
pip install -r requirements.txt

# 4. Download train.csv and test.csv from Kaggle and place them in the data/ folder

# 5. Start Jupyter and open the notebook
jupyter notebook notebooks/titanic_analysis.ipynb
```

When the notebook cannot find `/kaggle/input`, it automatically uses `../data` for the input files and `../outputs` for the submission file.

### requirements.txt

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

## 🧰 Technologies Used

- **Python 3**
- **pandas** and **NumPy** for data handling
- **Matplotlib** and **Seaborn** for visualisation
- **scikit-learn** for preprocessing, pipelines, models, evaluation and tuning
- **Jupyter Notebook / Kaggle Notebooks**

---

## 🎓 Skills Demonstrated

| Area | What I practised |
|------|------------------|
| **Data analysis** | pandas, summary statistics, missing-value analysis, correlation analysis |
| **Data visualisation** | Matplotlib and Seaborn: count plots, histograms, boxplots, heatmaps |
| **Data cleaning** | Median and mode imputation, dropping columns with too much missing data |
| **Feature engineering** | Creating `FamilySize`, `IsAlone` and `Title` from raw columns |
| **Machine learning** | Logistic Regression, Random Forest, train/validation split |
| **Model evaluation** | Confusion matrix, precision, recall, F1 score, ROC-AUC |
| **Model tuning** | `GridSearchCV`, 5-fold cross-validation |
| **ML engineering** | `Pipeline`, `ColumnTransformer`, reproducible code, Kaggle submission format |
| **Communication** | Clear markdown explanations of every step and result |

---

## 📚 What I Learned

- Simple features can carry a lot of signal. Gender and passenger class explain much of the survival pattern.
- Wrapping preprocessing and the model in one pipeline keeps the workflow tidy and makes it easy to apply the same steps to new data.
- Accuracy alone does not tell the whole story. Precision and recall showed that Random Forest was more careful (higher precision), while Logistic Regression caught more real survivors (higher recall).
- A single validation split is noisy with only 179 rows. Cross-validation gives a more trustworthy score for choosing settings.
- A tuned model does not always win on one validation split, so it is important to look at more than one number.

---

## 🚀 Future Improvements

- Group rare titles (for example Dr, Rev, Col) into one category.
- Extract the deck letter from `Cabin` instead of dropping the column.
- Create features from `Ticket`, such as how many passengers share the same ticket.
- Fill missing ages using the median age of each title group instead of one overall median.
- Try gradient boosting models such as XGBoost, LightGBM or CatBoost.
- Use cross-validation for model comparison instead of a single validation split.
- Try ensembling (stacking or voting) of several models.
- Do all imputation inside the pipeline only. At the moment `Age` and `Embarked` are filled on the full training data before the train/validation split, which can leak a small amount of information.
- Add feature-importance and SHAP plots to explain the model's decisions.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🤝 Feedback

Suggestions and improvements are welcome. Feel free to open an issue or send a pull request.

---

## 👤 Author

**Muhammad Taha**

- Kaggle: `<add your Kaggle profile link>`
- GitHub: [`<add your GitHub profile link>`](https://github.com/muhammadtaha-ai-ml)
- LinkedIn: `<add your LinkedIn profile link>`

---

## 🙏 Acknowledgements

- [Kaggle](https://www.kaggle.com/competitions/titanic) for the competition and dataset.
- The scikit-learn, pandas and seaborn communities for their excellent documentation.

If you found this project helpful, please consider giving it a ⭐ on Kaggle or GitHub.
