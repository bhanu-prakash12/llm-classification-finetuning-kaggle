# LLM Classification Finetuning — Local Workflow

This folder contains a local TF-IDF and logistic-regression baseline for the
Kaggle competition
[LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning).
It predicts whether response A won, response B won, or the result was a tie.

> **Competition status:** This was a 2024 competition and may be closed to new
> leaderboard submissions. Check the competition page's Rules and Submit tabs
> before starting. You can still build and inspect the submission CSV locally.

## What this workflow creates

- `submission.csv` in this folder.
- One prediction row per test example, with the `id` and the three probability
  columns in the exact order used by `sample_submission.csv`.
- A validation log-loss value printed while the script runs. Log loss is useful
  for comparing experiments; this simple baseline is not expected to be
  state-of-the-art.

## 1. Join the competition

Sign in to Kaggle, open the competition page, join it, and accept its rules.
Kaggle may deny data downloads or submissions until you have done this.

## 2. Create and activate a Python environment

Run these commands in PowerShell from this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either use
`.\.venv\Scripts\python.exe` in place of `python`, or allow activation for this
PowerShell process with:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Keep Kaggle credentials private

The existing `.env` file should define `KAGGLE_USERNAME` and `KAGGLE_KEY`.
`python-dotenv`'s `dotenv run` loads those variables for the command it starts;
the Kaggle CLI does not load `.env` automatically. This project’s `.gitignore`
excludes `.env`, the virtual environment, downloaded data, and the generated
submission. Never paste credential values into chat or commit them.

`HF_TOKEN` is not needed for this baseline, the Kaggle download, or submission.

## 4. Download and extract competition files

From the folder containing `.env`, run:

```powershell
dotenv run -- kaggle competitions files -c llm-classification-finetuning
New-Item -ItemType Directory -Force data\raw | Out-Null
dotenv run -- kaggle competitions download -c llm-classification-finetuning -p data\raw
Expand-Archive .\data\raw\llm-classification-finetuning.zip -DestinationPath .\data\raw -Force
```

The extracted folder should contain:

- `data\raw\train.csv`
- `data\raw\test.csv`
- `data\raw\sample_submission.csv`

The shared model input fields are `prompt`, `response_a`, and `response_b`.
`train.csv` also includes the model-name fields `model_a` and `model_b`, but
`test.csv` does not, so the baseline intentionally does not use them. The
training file also contains the one-hot target columns `winner_model_a`,
`winner_model_b`, and `winner_tie`.

## 5. Train, validate, and generate the submission

Run:

```powershell
python train.py
```

The script:

1. Checks that the expected files and columns are present.
2. Splits off a stratified validation set and prints its log loss.
3. Fits the model again using all training rows.
4. Predicts probabilities for the test rows.
5. Checks IDs, output columns, missing predictions, and probability sums.
6. Writes `submission.csv` in this folder.

The console output will resemble:

```text
Validation log loss: <measured value>
Wrote <this folder>\submission.csv with <test row count> rows.
Columns: id, winner_model_a, winner_model_b, winner_tie
```

The measured score and row count depend on the downloaded competition files.
The three prediction probabilities in each row must be between 0 and 1 and
sum to 1.

### Latest local run

On the downloaded competition files, the script reported:

```text
Loaded 57477 training and 3 test rows.
Validation log loss: 1.097117
Wrote submission.csv with 3 rows.
Columns: id, winner_model_a, winner_model_b, winner_tie
```

The generated `submission.csv` contained:

| id | winner_model_a | winner_model_b | winner_tie |
|---:|---:|---:|---:|
| 136060 | 0.349365 | 0.341732 | 0.308903 |
| 211333 | 0.350010 | 0.342105 | 0.307885 |
| 1233961 | 0.350040 | 0.342184 | 0.307776 |

These are local baseline predictions, not a Kaggle leaderboard score. The
downloaded `test.csv` has only 3 rows; check the competition page to understand
whether it is accepting submissions and how it evaluates them.

## 6. Submit the CSV

If the competition still accepts submissions, run:

```powershell
dotenv run -- kaggle competitions submit llm-classification-finetuning -f submission.csv -m "Local TF-IDF baseline"
```

Check the competition's Submissions page for processing status and score.

### Submission attempt in this workspace

On 2026-12-05, the Kaggle CLI uploaded the 244-byte CSV twice, but both
submission requests returned `400 Client Error: Bad Request` from Kaggle's
`CreateSubmission` endpoint. The submissions list then reported `No submissions
found`, so Kaggle did not register a submission. The API response did not give a
reason; verify eligibility and submission status on the competition page before
retrying.

## Troubleshooting

- **Authentication error:** Confirm the `.env` file is in the current folder
  and that the credential values are valid. Do not print or share them.
- **403 or access denied:** Join the competition and accept its rules on Kaggle.
- **Competition closed:** Local training and CSV generation still work, but
  Kaggle may not accept a leaderboard submission.
- **Missing CSV files:** Confirm the download completed and the archive was
  extracted into `data\raw`.
- **Missing input or target columns:** Inspect the downloaded CSV headers; the
  script stops with an explicit error if the competition files differ from
  the expected format.
- **Submission returns HTTP 400:** The file was not registered in this run.
  Check Kaggle's Submit page, competition eligibility, and current submission
  requirements; the API error did not specify which condition failed.

## 7. Upload the notebook to Kaggle

For a fresh upload, use
[`llm_classification_finetuning_submission.ipynb`](./llm_classification_finetuning_submission.ipynb)
from this folder. In Kaggle, choose **Create Notebook**, create a Python
notebook, and use the notebook editor's **Import Notebook** option to select
this `.ipynb`. Then use **Add Input** to attach the **LLM Classification
Finetuning** competition data. The notebook searches recursively under
`/kaggle/input` for the three competition CSVs and writes its result to
`/kaggle/working/submission.csv`.

Run every cell, then choose **Save Version** and **Save & Run All**. Once the
run succeeds, return to **Submit to Competition**, select the notebook and
successful version, and submit its `submission.csv` output. Direct file upload
may be unavailable for this competition.

The earlier notebook upload at
[LLM Classification TF-IDF Baseline](https://www.kaggle.com/code/bhanuprakash4499/llm-classification-tf-idf-baseline)
was not accessible from the user's browser and its run failed because the
competition data was not found. Use the fresh local notebook above instead.
