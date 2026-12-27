# SMS Spam Detection

A machine-learning project that classifies SMS messages as **ham** (legitimate) or **spam** (unwanted). The notebook compares four classifiers using TF-IDF text features and selects a model with stratified cross-validation.

## Project highlights

- Data loading, validation, cleaning, and duplicate removal
- Exploratory data analysis of class balance and message length
- TF-IDF features with unigrams and bigrams
- Four candidate models:
  - Multinomial Naive Bayes
  - Logistic Regression
  - Decision Tree
  - Linear Support Vector Machine (Linear SVM)
- Five-fold stratified cross-validation for model selection
- Held-out test-set evaluation, classification report, and confusion matrix
- ROC and precision-recall curves where supported
- Custom SMS predictions
- Export and reload of the complete scikit-learn pipeline

## Repository structure

```text
SMS-Spam-Detection/
├── SMS_Spam_Detection.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── models/
    └── (generated model file; not committed)
```

## Dataset

This project uses the **SMS Spam Collection** dataset from the UCI Machine Learning Repository:

- Dataset page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Dataset contains SMS messages labelled `ham` or `spam`.
- Download the dataset from the UCI page and place the CSV/text file in the same folder as the notebook. Name it `spam.csv` for the simplest setup.
- The notebook also prompts for a file upload when run in Google Colab if it cannot find `spam.csv`.

Please review the dataset's terms and citation guidance on the source page before redistributing the dataset. This repository does not bundle the dataset.

## Run the project

### Option 1: Google Colab

1. Download or clone this repository.
2. Open `SMS_Spam_Detection.ipynb` in Google Colab.
3. Run the cells from top to bottom.
4. When prompted, upload the SMS Spam Collection data file.

### Option 2: Local Jupyter

```bash
git clone <your-repository-url>
cd SMS-Spam-Detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook SMS_Spam_Detection.ipynb
```

Place `spam.csv` beside the notebook before running it.

## Evaluation approach

The data is split into training and test sets using an 80/20 stratified split. Candidate models are compared using five-fold stratified cross-validation on the training set, with **spam-class F1 score** as the primary selection metric. The selected pipeline is then evaluated on the held-out test set, which is not used for model selection.

The notebook calculates accuracy, precision, recall, F1-score, a confusion matrix, ROC-AUC, and average precision where the selected estimator supports score output. Run the notebook to reproduce the current metrics; results can vary if the dataset or preprocessing changes.

## Model output

Running the notebook saves the fitted TF-IDF + classifier pipeline to:

```text
models/sms_spam_detection_model.joblib
```

The generated model is ignored by Git by default. Do not load joblib/pickle model files from untrusted sources.

## Technologies

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- TF-IDF
- joblib
- Google Colab / Jupyter Notebook

## Limitations

- The model is trained on a specific SMS dataset and may not generalize to other languages, newer spam patterns, or other message platforms.
- Accuracy alone can hide errors on an imbalanced dataset, so spam precision, recall, and F1 are also reported.
- This is an educational machine-learning project, not a production-ready spam filtering service.

## Author

Add your name and profile links here:

- GitHub: [your GitHub profile](https://github.com/your-username)
- LinkedIn: [your LinkedIn profile](https://www.linkedin.com/in/your-profile/)

## Acknowledgements

Dataset: SMS Spam Collection, UCI Machine Learning Repository. See the dataset page above for the original dataset details and citation guidance.
