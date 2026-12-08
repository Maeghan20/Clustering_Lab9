# MAI511-2 Advanced Machine Learning — Lab Exercise 9
## Evaluation of Clustering Quality

This package contains a complete Jupyter Notebook implementation and an interactive Streamlit application.

### Dataset
The project uses the **Wine Recognition dataset** bundled with scikit-learn (`sklearn.datasets.load_wine`). It contains 178 real observations and 13 continuous chemical measurements of wine samples. The class labels are intentionally excluded from clustering: clustering is unsupervised, and the labels are not used for fitting, selecting K, or scoring the clusters.

### Project files
- `notebooks/Lab9_Clustering_Quality.ipynb` — full practical implementation with explanations, plots, metric comparison, cluster interpretation and limitations.
- `app/streamlit_app.py` — interactive Streamlit dashboard.
- `requirements.txt` — dependencies.
- `VIVA_AND_SELF_LEARNING.md` — viva preparation and meaningful extension for the self-learning marks.
- `REPORT_TEMPLATE.md` — concise report structure and places to insert outputs.
- `outputs/` — folder for saving screenshots/exports from your run.

### Run the notebook
1. Open the notebook in Jupyter or Google Colab.
2. Run all cells from top to bottom.
3. The notebook downloads no data; it uses the dataset packaged with scikit-learn.
4. Save the notebook with your required name, for example: `YourName_123_Lab9.ipynb`.

### Run Streamlit
Open a terminal in this extracted folder and run:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

If Streamlit is already installed, only install missing packages.

### Important academic note
Unsupervised clustering metrics do not prove that clusters are objectively “true”. Hopkins assesses spatial clustering tendency; the Elbow and internal metrics help compare candidate K values. Different metrics can prefer different K values. The notebook reports the evidence rather than pretending there is always one universally correct answer.

### Submission checklist
- Run all notebook cells and check that plots/tables appear.
- Run the Streamlit app and take screenshots of the dashboard and cluster visualisation.
- Replace the filename placeholder with your name and last 3 register-number digits, following your instructor's naming rule.
- Upload the `.ipynb` and any other file format specifically requested by your faculty. Keep this ZIP as your working package.
