# 💊 Medical Cost Prediction using Machine Learning

This Internship project predicts **medical insurance costs** based on personal and health-related features using a **Linear Regression model**.

---

## 📌 Project Overview

Healthcare costs vary significantly based on multiple factors such as age, BMI, smoking habits, and region.  
This project builds a machine learning model that estimates **insurance charges** using these inputs.

---

## 📊 Dataset Features

- **age** – Age of the individual  
- **sex** – Gender  
- **bmi** – Body Mass Index  
- **children** – Number of dependents  
- **smoker** – Smoking status   
- **region** – Residential area  
- **charges** – Medical insurance cost (Target Variable)

---

## ⚙️ Workflow

1. **Data Exploration**
   - Summary statistics
   - Missing value check
   - Distribution visualization

2. **Data Visualization**
   - Charges distribution
   - Correlation heatmap

3. **Data Preprocessing**
   - Encoding categorical variables
   - Feature scaling

4. **Model Building**
   - Train-test split
   - Linear Regression model training

5. **Evaluation**
   - MAE (Mean Absolute Error)
   - MSE (Mean Squared Error)
   - R² Score

6. **Visualization**
   - Actual vs Predicted comparison

---

## 📈 Results

- The model successfully captures trends in medical costs  
- **Smoking status** is the most influential feature  
- Achieved a reasonable **R² score**, showing good predictive ability  

---

## 🧠 Key Insights

- Smokers have significantly higher medical costs  
- BMI and age are strong contributing factors  
- Linear models can capture general trends but may miss complex patterns  

---

## 🚀 Future Improvements

- Implement advanced models:
  - Random Forest 🌳  
  - Gradient Boosting 🚀  
  - XGBoost 🔥  

- Hyperparameter tuning  
- Feature engineering  
- Deploy as a web app (Streamlit/Flask)

---

## 🛠️ Tech Stack

- Python   
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  

---

## 📌 How to Run

```bash
git clone https://github.com/your-username/medical-cost-prediction.git
cd medical-cost-prediction
pip install -r requirements.txt
python main.py
