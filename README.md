# 📊 Exploratory Data Analysis (EDA) Portfolio

A comprehensive EDA project analyzing **3 real-world datasets** — Titanic survival, Netflix content, and IPL cricket matches — to uncover patterns, trends, and actionable insights through Python data analysis and visualization.

---

## 📌 Why This Project Stands Out

- 3 real popular datasets analyzed end-to-end
- Clean modular Python code — one file per dataset
- 15+ visualizations saved as PNG files
- Statistical summaries and business insights
- Perfect for Data Analyst / ML Engineer interviews

---

## 📁 Project Structure

```
eda-analysis/
├── data/                    # Datasets (auto-downloaded)
├── outputs/                 # All saved charts and plots
├── titanic_eda.py           # Titanic survival analysis
├── netflix_eda.py           # Netflix content analysis
├── ipl_eda.py               # IPL cricket analysis
├── run_all.py               # Run all 3 analyses at once
├── utils.py                 # Shared plotting helpers
├── requirements.txt
└── README.md
```

---

## 🧠 Datasets & Key Questions Answered

### 1. Titanic Survival Analysis
- What was the overall survival rate?
- Did gender affect survival chances?
- Did passenger class affect survival?
- What age groups survived most?

### 2. Netflix Content Analysis
- How has Netflix content grown over the years?
- What is the Movies vs TV Shows ratio?
- Which countries produce the most content?
- What are the most popular genres?

### 3. IPL Cricket Analysis
- Which teams win the most matches?
- Who are the top run scorers and wicket takers?
- Which venues have the most matches?
- What is the toss win vs match win correlation?

---

## ⚙️ Setup

```bash
git clone https://github.com/YOUR_USERNAME/eda-analysis.git
cd eda-analysis
python -m venv venv
source venv/bin/activate       # Mac/Linux
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

---

## 🚀 Run

**All analyses at once:**
```bash
python run_all.py
```

**Individual analyses:**
```bash
python titanic_eda.py
python netflix_eda.py
python ipl_eda.py
```

All charts are saved to the `outputs/` folder.

---

## 📊 Sample Insights

```
=== TITANIC ===
Overall survival rate  : 38.4%
Female survival rate   : 74.2%
Male survival rate     : 18.9%
1st class survival     : 62.9%
3rd class survival     : 24.2%

=== NETFLIX ===
Total titles           : 8,807
Movies percentage      : 69.6%
TV Shows percentage    : 30.4%
Peak content year      : 2019
Top country            : United States

=== IPL ===
Total matches          : 950+
Most winning team      : Mumbai Indians
Toss win = match win   : 50.4%
```

---

## 🛠 Requirements

Python 3.9+, pandas, numpy, matplotlib, seaborn

---

## 📄 License

MIT License
