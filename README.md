# Credit Risk Scoring MVP

A minimal, production-ready credit risk scoring tool.  
Supports both **CLI batch predictions** and **Streamlit web UI** for interactive use.

---

## 🚀 Features
- **Binary classification**: Predicts likelihood of loan default.
- **RandomForest** model (easy to swap with LogisticRegression or others).
- **CLI interface** for batch scoring from CSV.
- **Streamlit app** for interactive file upload and predictions.
- **Configurable inputs** with `requirements.txt` for reproducible environments.
- **Clean `.gitignore`** to keep the repository lightweight.

---

## 📂 Project Structure
├── app.py # Streamlit app for web UI
├── risk_mvp.py # CLI tool for training & predicting
├── requirements.txt # Python dependencies
├── examples/ # Sample input files for quick testing
│ └── new_applications.csv # Example applications to score
└── README.md # Project documentation
---

## 📊 Example Workflow

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```
###2️⃣ Train & Evaluate
```bash
python risk_mvp.py --train data.csv
```
###3️⃣ Predict (CLI)
```bash
python risk_mvp.py --predict examples/new_applications.csv
```
Outputs preds.csv with a default_proba column.
 ###4️⃣ Launch Web UI
 ```bash
streamlit run app.py

```
Upload CSV

View metrics

Download scored file


##📈 Example Output (CLI)
 ### Command:
 ```bash
python risk_mvp.py --predict examples/new_applications.csv
```
### Output:

```bash
Predictions saved to preds.csv
   id  default_proba
0   1        0.823
1   2        0.127
...

```


## ⚙️ Configuration & Customization
Swap RandomForestClassifier for LogisticRegression to view feature coefficients.

Use --cv flag (if implemented) to perform k-fold cross-validation.

Extend with a model card and fairness notes for production readiness.

## 📌 Intended Use
Educational/demo purposes for credit risk modeling.

Not certified for actual lending decisions.

## 🛡️ Limitations
Uses sample dataset; real-world performance depends on data quality.

No hyperparameter tuning by default.

Not tested for large-scale distributed deployment.

## 📜 License
This project is licensed under the MIT License — see the LICENSE file for details.

## ✨ Acknowledgements
Scikit-learn for model training & evaluation.

Streamlit for web app.

Pandas & NumPy for data handling.



