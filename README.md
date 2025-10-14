# InsightX-Lite Console
Data-Driven Student Loan Risk Analysis Platform  
Developed by Logan Cherry

## Overview
InsightX-Lite is an educational demo that combines data analytics and machine learning to evaluate potential risk within student-loan applications. It uses synthetic data only and demonstrates how automated scoring and visualization can support better decision-making.

Built with Python, Streamlit, Pandas, and scikit-learn.

## Features
- Interactive web dashboard (Streamlit)
- Risk filters: Band, Purpose, Institution, Name, Email, ID
- KPI metrics and charts (Risk Band Mix, Final Risk Distribution)
- Queue: prioritized list of high-risk applications
- Case: detailed view per applicant (loan data, scores, flags)
- Demo Mode: safely rebalance risk bands for presentations
- Transparent scoring (Rule Score + ML Score → Final Risk)

## How it Works
InsightX-Lite runs locally on your computer and follows this process:
1. Generate synthetic data (no real users)
2. Prepare the data into features
3. Train a small ML model
4. Blend ML and rule-based logic into a final risk score
5. Display results in the dashboard

## Run the App

### Requirements
- Python 3.11 or newer
- PowerShell or Terminal

### Steps
```bash
# Create and activate virtual environment
python -m venv .venv311
.\.venv311\Scripts\Activate.ps1

# Install required packages
pip install -r requirements.txt

# Generate data, build features, and train model
python scripts/generate_synthetic.py
python src/features.py
python src/train.py

# Run the dashboard
streamlit run app/streamlit_app.py
