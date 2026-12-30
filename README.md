# E-Commerce Customer Intelligence Platform

An end-to-end Machine Learning and Business Intelligence system built on the **Olist Brazilian E-Commerce Dataset**. This platform transforms raw transactional CSVs into a **MySQL Star Schema Data Warehouse**, applying **Data Mining & Machine Learning algorithms** (RFM Clustering, Churn Classification, Market Basket Analysis, and Revenue Forecasting), and serving real-time analytics via a **Streamlit Web Application** and a **Power BI Executive Dashboard**.

---

## Application Overview
### 1. Executive Overview 
![Executive Overview KPIs](images/executive%20overview%20KPI.png)
![Executive Overview Plots](images/executive%20overview%20plots.png)

### 2. RFM Customer Segmentation
![RFM Customer Segmentation](images/RFM%20customer%20segmentation.png)
![PCA RFM Segment Visualization](images/PCA%20RFM-segment%20visualization.png)

### 3. Churn-Risk Predictor
![Repeat Purchase Predictor](images/repeat%20purchase%20predictor.png)

### 4. Cross-Sell Recommendations
![Cross-Sell Recommendations](images/cross-sell%20recommendations.png)

### 5. Sales Forecasting
![Sales Forecasting](images/sales%20forecasting.png)
![Sales Forecasting Chart](images/sales%20forecasting%20chart.png)

### For live demo of the app, click here:
[**E-Commerce Customer Intelligence – Live App**](https://ecom-insights.streamlit.app/)

---

## Power BI Executive Dashboard

An interactive dashboard built using Power BI Desktop and connected to the MySQL Star Schema data warehouse. It provides insights into business performance, customer behaviour, product sales, and ML models evaluation.

### 1. Executive Overview
Provides a high-level summary of business performance through revenue, orders, customer KPIs, and sales trends.

![Power BI Executive Overview](images/powerbi/executive_overview.png)

### 2. Customer Intelligence
Analyses customer purchasing behaviour, RFM segmentation, and single versus repeat purchase patterns.

![Power BI Customer Intelligence](images/powerbi/customer_intelligence.png)

### 3. Sales & Product Analysis
Explores product category performance, top-selling products, geographic sales distribution, and monthly revenue trends.

![Power BI Sales & Product Analysis](images/powerbi/sales_product_analysis.png)

### 4. Model Performance
Presents the evaluation results of the Random Forest, Apriori, K-Means and Holt-Winters models.

![Power BI Model Performance](images/powerbi/model_performance.png)

---

## System Architecture

```text
Olist CSVs ➔ Python ETL ➔ MySQL Star Schema ➔ ML / Forecasting ➔ Power BI / Streamlit App
```

### Tech Stack
| Layer | Technology |
|---|---|
| **Data Storage** | MySQL 8.x/ TiDB Cloud |
| **Data Engineering & ETL** | Python 3.11, Pandas, SQLAlchemy, PyMySQL |
| **Customer Segmentation** | Scikit-learn (K-Means, PCA) |
| **Predictive Classification** | Scikit-learn (Random Forest) |
| **Cross-Sell Mining** | Mlxtend (Apriori Algorithm) |
| **Time Series Forecasting** | Statsmodels (Holt-Winters ES) |
| **Deployment & UI** | Streamlit Community Cloud, Plotly, Power BI Desktop |

---

## ETL & MySQL Star Schema Design
The Data Engineering pipeline extracts data from 9 CSV files, translates Portuguese category names into formatted English, handles missing value imputations using medians, and loads structured dimensional tables into MySQL:

- **fact_sales:** Central fact table containing order item metrics, monetary spend, customer keys, product keys, seller IDs, and date keys.
- **dim_customer:** Customer geographic and unique identity metadata.
- **dim_product:** Product categories (translated to English) and physical dimensions.
- **dim_date:** Calendar metadata (year, quarter, month, day, day of week, weekend flags).

---

## Machine Learning & Data Mining Modules
- **RFM Customer Segmentation:** Unsupervised K-Means Clustering operating on log-transformed Recency, Frequency, and Monetary metrics, paired with 2D Principal Component Analysis (PCA) for visualization.

- **Churn / Repeat Purchase Classifier:** Binary classification using Random Forest to predict the likelihood of repeat purchases based on historical order behaviors.

- **Market Basket Cross-Sell Engine:** Apriori Association Rule Mining evaluated on lifetime customer category baskets to generate cross-selling recommendations based on Support, Confidence, and Lift metrics.

- **Time Series Revenue Forecasting:** Holt-Winters Exponential Smoothing models aggregated on monthly sales data ('MS') to project 6-month future revenue trends.

---

## Model Evaluation & Performance Metrics

| Algorithm | Model Type | Evaluation Metrics & Results |
| :--- | :--- | :--- |
| **Random Forest Classifier** | Classification | **Accuracy:** 98.92%<br>**Precision:** 85.16%<br>**Recall:** 78.24%<br>**F1-Score:** 81.55%<br>**ROC-AUC:** 0.9761 |
| **K-Means RFM Clustering** | Unsupervised Learning | **Silhouette Score:** 0.3913<br>**Inertia:** 84,900.16<br>**Optimal Clusters (k):** 4 |
| **Apriori Association Engine** | Market Basket Analysis | **Average Lift:** 1.97<br>**Maximum Lift:** 105.33<br>**Average Confidence:** 9.23%<br>**Association Rules Discovered:** 468 |
| **Holt-Winters Smoothing** | Time Series Forecasting | **RMSE:** $80,924.03<br>**MAE:** $63,597.29<br>**MAPE:** 12.76% |

---

## Dataset Insights & RFM Segmentation Behavior
### 1. Dataset Reality & Distribution Characteristics
The **Olist Brazilian E-Commerce dataset** exhibits a heavy long-tail distribution typical of consumer marketplaces, characterized by an approximately 97% single-purchase rate:

- **Single-Order Customers (~97%):** The vast majority of unique customers in the dataset recorded only one historical purchase (`Frequency = 1`).
- **Repeat Purchasers (~3%):** Only a small fraction of unique buyers made multiple purchases (`Frequency >= 2`).

### 2. Mathematical Impact on K-Means Clustering
K-Means clustering operates on log-transformed features using the formula `ln(1 + x)` to reduce the impact of extreme skewness.

1. **Feature Invariance on Frequency:** For single-purchase customers, the transformed frequency feature is calculated as:

   `Log_Frequency = ln(1 + 1) ≈ 0.693`

   Since approximately 97% of observations share this same frequency value, the K-Means algorithm relies primarily on **Monetary Spend** and **Recency** to segment the main customer base.

2. **Dynamic Bucket Allocation:** Consequently, single-purchase customers may fall into two primary clusters based on their single-transaction monetary value:
   - **Regular Customer:** Moderate lifetime spenders (e.g., $10–$200).
   - **VIP / High Spender:** High lifetime spenders (e.g., $300 and above).

### 3. Cluster Verification & Slider Test Bench
The remaining segments (**Low-Value / At-Risk** and **VIP Loyal Customer**) are activated when evaluating customers with elevated **Recency** (extended inactivity) or **Frequency** (repeat purchases). 

To verify that all four cluster boundaries function correctly in the Streamlit application, test the following feature parameter combinations:

| Target Segment | Recency (Days) | Frequency (Orders) | Monetary ($ Spend) | Expected Model Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **Low-Value / At-Risk** | **300+** | **1** | **$20.00** | `Low-Value / At-Risk` |
| **Regular Customer** | **30** | **1** | **$80.00** | `Regular Customer` |
| **High Spender** | **60** | **2** | **$450.00** | `High Spender` |
| **VIP Loyal Customer** | **15** | **4+** | **$1,200.00** | `VIP Loyal Customer` |

## Project Setup & Execution Guide

### 1. Prerequisites
- Python 3.9+
- MySQL Server 8.x
- Power BI Desktop 
- MySQL Connector/NET 8.0.x 
- Git

### 2. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Anee006/E-Commerce-Customer-Intelligence.git
cd E-Commerce-Customer-Intelligence

# Create & activate virtual environment
python -m venv .venv

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Database Configuration
1. Run `sql/01_star_schema.sql` inside MySQL Workbench to create the `olist_dw` database schema.
2. Copy `src/config.example.py` to `src/config.py` and update your MySQL password.

### 4. Pipeline Execution
```bash
# Run ETL Pipeline 
python scripts/01_run_etl.py

# Train & Save ML Models
python scripts/02_train_rfm_kmeans.py
python scripts/03_train_churn_classifier.py
python scripts/04_train_apriori.py
python scripts/05_train_forecasting.py

# Evaluate Trained Models
python scripts/06_evaluate_models.py   

# Launch Streamlit Dashboard
streamlit run app/main.py

# For Streamlit Community Cloud: Configure the required database credentials in your app's Secrets 
# settings. The deployed app must use a database server that is accessible from the cloud environment; 
# localhost refers to the cloud server, not your personal computer.

# Power BI Dashboard
# 1. Ensure MySQL Connector/NET is installed on your machine.
# 2. Open power_bi/customer_intelligence.pbix in Power BI Desktop.
# 3. Connect using Server: localhost:3306, Database: olist_dw.
# 4. Click Refresh to load live data directly from your MySQL Data Warehouse.
```

Note: The database schema, ETL pipeline, trained models, and evaluation report should be prepared before using the dashboards. Follow the project scripts and configuration requirements for your local setup.