# Arabic Medical Question Classifier

A small NLU project that classifies Arabic medical questions into five broad categories. The model routes questions by topic; it does not provide a diagnosis or medical advice.

## Project layout

```text
backend/app/                      FastAPI application source
backend/requirements.txt          Backend dependencies
frontend/                        Arabic RTL web interface and theme assets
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


## FastAPI backend

Install the API and model dependencies from the repository root, then start the server:

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload
```

The frontend supports light and dark themes, remembers the selected mode, and follows the system appearance on first visit. The frontend is served at `http://127.0.0.1:8000/`; interactive API documentation is available at `http://127.0.0.1:8000/docs`. Open the frontend through that server URL; opening `frontend/index.html` directly does not connect it to the API.

- `GET /health` reports whether the model loaded.
- `POST /api/v1/predict` classifies one question. Send `{"text": "أعاني من ألم في الركبة", "top_k": 3}`.
- `POST /api/v1/predict/batch` classifies up to 32 questions. Send `{"texts": ["سؤال أول", "سؤال ثان"], "top_k": 3}`.

Requests accept text up to 2,000 characters. `top_k` can be from 1 to 5. The response includes the predicted category, confidence, whether the classifier accepted the result using its configured confidence threshold, and the top categories. An empty or whitespace-only question receives an empty, unaccepted prediction from the model.

