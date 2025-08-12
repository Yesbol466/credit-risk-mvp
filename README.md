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


# Chinese below:
# 信用风险评分 MVP

一个最小化、可投入生产的信用风险评分工具。  
同时支持 **CLI 批量预测** 和 **Streamlit 网页界面** 进行交互式使用。

---

## 🚀 功能特性
- **二分类**：预测贷款违约的可能性。
- 使用 **RandomForest** 模型（可轻松替换为 LogisticRegression 或其他模型）。
- **CLI 接口**：从 CSV 文件进行批量评分。
- **Streamlit 应用**：支持交互式文件上传与预测。
- **可配置输入**，配合 `requirements.txt` 实现可复现的环境。
- **简洁的 `.gitignore`**，保持仓库轻量化。

---

## 📂 项目结构
├── app.py # 用于网页界面的 Streamlit 应用  
├── risk_mvp.py # 用于训练与预测的 CLI 工具  
├── requirements.txt # Python 依赖  
├── examples/ # 用于快速测试的示例输入文件  
│ └── new_applications.csv # 待评分的示例申请文件  
└── README.md # 项目文档  

---

## 📊 示例工作流程

### 1️⃣ 安装依赖
```bash
pip install -r requirements.txt
```
###2️⃣  训练与评估
```bash
python risk_mvp.py --train data.csv
```
###3️⃣ 预测（CLI）
```bash
python risk_mvp.py --predict examples/new_applications.csv
```
生成的 preds.csv 文件中包含 default_proba 列。
 ###4️⃣ 启动网页界面
 ```bash
streamlit run app.py

```
上传 CSV 文件

查看模型指标

下载评分文件

##📈 CLI 示例输出
 ### 命令:
 ```bash
python risk_mvp.py --predict examples/new_applications.csv
```
### 输出:

```bash
Predictions saved to preds.csv
   id  default_proba
0   1        0.823
1   2        0.127
...

```


## ⚙️ 配置与自定义
将 RandomForestClassifier 替换为 LogisticRegression 可查看特征系数

使用 --cv 参数（如果已实现）可进行 k 折交叉验证。

可扩展为生产级别的模型卡片与公平性说明。

## 📌 适用范围
用于信用风险建模的教育/演示目的。

不用于实际贷款决策。

## 🛡️  限制
使用的是示例数据集；实际效果取决于数据质量。

默认不进行超参数调优。

未在大规模分布式环境中测试。

## 📜许可证
本项目基于 MIT 许可证 — 详情见 LICENSE 文件。
## ✨ 致谢
Scikit-learn：模型训练与评估

Streamlit：网页应用框架

Pandas 与 NumPy：数据处理






