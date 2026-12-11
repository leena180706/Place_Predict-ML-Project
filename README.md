# PlacePredict – Student Placement Prediction

## 1. Project structure

```text
PlacePredict_Project/
│
├── data/
│   └── archive.zip
├── models/
├── src/
│   ├── __init__.py
│   └── features.py
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## 2. Requirements
- Python 3.10 or newer
- VS Code (recommended)

## 3. Setup in Windows PowerShell

Open PowerShell inside the `PlacePredict_Project` folder.

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run:

```cmd
venv\Scripts\activate.bat
```

## 4. Add the dataset

Copy your downloaded `archive.zip` into the `data` folder.
Do not unzip it manually; `train_model.py` extracts the CSV automatically.

## 5. Train the models

```powershell
python train_model.py
```

This trains Logistic Regression, Decision Tree and Random Forest, prints evaluation
metrics, saves the best model in `models/placement_model.pkl`, and writes
`model_comparison.csv`.

## 6. Run the web application

```powershell
streamlit run app.py
```

The app opens in your browser. Enter student details and click Predict Placement.

## 7. Important project notes
- `Placement_Status` is the target column.
- `Employability_Score`, company tier, career field, placement mode and salary are
  excluded because they can reveal information available only after placement.
- Age, gender and student ID are excluded.
- `Interview_Score` is treated as a mock interview score available before placement.
  If it is a final interview score, do not use it for an early prediction.
- The dataset is synthetic. Results demonstrate a machine-learning workflow and
  should not be presented as real-world placement accuracy.
- The displayed probability is an estimate, not a placement guarantee.
