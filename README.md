# Arabic Medical Question Classifier

A small NLU project that classifies Arabic medical questions into five broad categories. The model routes questions by topic; it does not provide a diagnosis or medical advice.

## Project layout

```text
data/raw/                         Scraped Q&A dataset used for training
notebooks/01_scrape_altibbi_qa.ipynb
notebooks/02_train_arabic_medical_classifier.ipynb
models/arabic_medical_qa_classifier/  Exported model and inference code
models/arabic_medical_qa_classifier.zip
reports/results.csv               Model comparison metrics
reports/figures/                  Training and evaluation plots
```

## Run the project

Use the existing dataset at `data/raw/selenium_altibbi_medical_qa_NLU.csv`. Open Jupyter from the repository root and run `notebooks/02_train_arabic_medical_classifier.ipynb` to retrain the baselines and recurrent models and refresh the reports and exported model.

`notebooks/01_scrape_altibbi_qa.ipynb` can regenerate the dataset. It uses Selenium and Chrome to collect public Q&A from Altibbi; scraping may take time and depends on the site remaining available.

The training notebook records its Python dependencies in the exported model package's `requirements.txt`. The notebook also uses pandas, matplotlib, scikit-learn, and Jupyter.

## Inference package

`models/arabic_medical_qa_classifier/` contains the Keras model, label and vocabulary files, Arabic text normalization, and `ArabicMedicalClassifier` in `predictor.py`. Install the listed inference dependencies, then load the classifier with the package directory:

```python
from models.arabic_medical_qa_classifier import ArabicMedicalClassifier

classifier = ArabicMedicalClassifier("models/arabic_medical_qa_classifier")
print(classifier.predict("أعاني من ألم في الركبة"))
```

The exported model card documents its evaluation scores and limitations. It is a research classifier trained on a small dataset from one source, not a medical decision tool.

