
# 🎓 Student Performance Prediction Using Machine Learning

A machine learning-based web application built with Python and Streamlit to analyze student academic performance, predict final grades, identify academically at-risk students, and generate performance reports.

The project uses the UCI Student Performance datasets and compares multiple regression algorithms to estimate students' final grades.


## 🖥️ Application Preview

### Student Performance Dashboard

![Student Performance Dashboard](screenshots/dashboard.webp)

---

## 🚀 Key Features

- 📂 **Dataset Management:** Upload CSV files and use UCI Mathematics and Portuguese datasets.
- 🧹 **Data Preprocessing:** Handle missing values, duplicate records, data validation, and outliers.
- 📊 **Data Visualization:** Interactive charts and academic performance analysis using Plotly and Seaborn.
- 🔍 **Feature Analysis:** Correlation analysis and feature importance visualization.
- 🤖 **Machine Learning:** Compare multiple regression algorithms.
- 🎯 **Grade Prediction:** Predict students' final grades using academic and demographic information.
- ⚠️ **Risk Detection:** Identify academically at-risk students.
- 🔮 **What-If Analysis:** Explore how changes in input features affect predictions.
- 👤 **Individual Prediction:** Predict academic performance for individual students.
- 📁 **Bulk Prediction:** Generate predictions for multiple students.
- 🗄️ **Prediction History:** Store prediction records using SQLite.
- 📄 **Report Generation:** Export prediction results as CSV and PDF reports.
- 💡 **Recommendations:** Provide suggestions based on predicted performance.

---

## 🛠️ Technologies Used

| Technology   | Purpose                   |
| ------------ | ------------------------- |
| Python       | Core Programming          |
| Pandas       | Data Manipulation         |
| NumPy        | Numerical Computing       |
| Scikit-learn | Machine Learning          |
| Matplotlib   | Data Visualization        |
| Seaborn      | Statistical Visualization |
| Plotly       | Interactive Charts        |
| Streamlit    | Web Application           |
| SQLite       | Database Management       |

---

## 🤖 Machine Learning Algorithms

The application compares four regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

### Model Evaluation Metrics

Models are evaluated using:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score (Coefficient of Determination)

The best-performing model is selected using RMSE.

---

## 📊 Dataset Information

This project uses the UCI Student Performance dataset.

| Dataset     | Records | Attributes |
| ----------- | ------: | ---------: |
| Mathematics |     395 |         33 |
| Portuguese  |     649 |         33 |

**Target Variable:** `G3` (Final Grade)

The final grade is measured on a scale of 0–20.

---

## 🎯 Prediction Scenarios

### Scenario 1: Later-Stage Prediction

Uses previous academic grades:

- G1: First Period Grade
- G2: Second Period Grade

This scenario estimates final performance using students' earlier academic results.

### Scenario 2: Early Prediction

Uses demographic and academic-context features without G1 and G2.

This scenario supports earlier estimates when previous period grades are unavailable.

**Note:** Both scenarios produce estimates, not guaranteed academic outcomes.

---

## 📁 Project Structure

```text
Student-Performance-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── student-mat.csv
│   └── student-por.csv
│
├── database/
│   ├── __init__.py
│   └── database.py
│
├── models/
│   └── trained_model.pkl
│
├── src/
│   ├── data_loader.py
│   ├── feature_selection.py
│   ├── model_evaluation.py
│   ├── model_training.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── recommendations.py
│   └── report_generator.py
│
└── utils/
    ├── __init__.py
    └── helpers.py
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/chhotukr07/Student-Performance-AI.git
```

### 2. Navigate to Project Directory

```bash
cd Student-Performance-AI
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📈 Model Evaluation

The project evaluates machine learning models using unseen test data.

RMSE is used as the primary metric for model selection. A lower RMSE indicates smaller prediction errors.

R² measures how well the model explains variation in the target variable. It should not be interpreted as classification accuracy.

---

## 🔮 Future Improvements

- Deploy the application online.
- Improve prediction performance through hyperparameter tuning.
- Add more machine learning algorithms.
- Improve the dashboard and user experience.
- Introduce additional student performance datasets.
- Add advanced academic performance analytics.

---

## 👨‍💻 Author

**Chhotu Kumar**

Python Developer | Machine Learning Enthusiast

- GitHub: https://github.com/chhotukr07

---

## 📚 Dataset Reference

UCI Machine Learning Repository:

Student Performance Dataset

https://archive.ics.uci.edu/dataset/320/student+performance

---

## ⭐ Support

If you find this project useful, consider giving the repository a star!

**Built with Python, Machine Learning, and Streamlit.**
