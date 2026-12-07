# COMP 451 Project#1: Links for the instructor

Team: Alper Yusuf Yaman (042201066), Ceyda Akgün (042201054), Derin Yayımlı (042301094), Zeynep Çakır (042301152)

| What | Where | Link |
|---|---|---|
| Demo video (all four members) | Google Drive, `NLP_Final.mp4` | https://drive.google.com/file/d/1uqjiiyRqP3tHEmYRMrRT3V2JMbUR7wh8/view?usp=drive_link |
| Trained models (Model 1, 2, 3), about 254 MB | Google Drive folder | https://drive.google.com/drive/folders/1oftyMpJ-FuuJwuVUrAXdoQu5oNsYHZO6?usp=drive_link |
| Base model of Model 3 (before our fine-tuning) | Hugging Face Hub | https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english |
| Dataset (TweetEval, sentiment) | Hugging Face Hub | https://huggingface.co/datasets/cardiffnlp/tweet_eval |
| Source code, to browse online (same code as this zip, public repository) | GitHub | https://github.com/minniesmick/comp451-project1 |

## What is where in this zip

| Path | Content |
|---|---|
| `run.sh` | Train the models (needs internet for the dataset and the base model) |
| `run_pipeline.sh` | Test only: run the three saved models on the 250-tweet test set |
| `src/` | `train.py`, `fine_tune.py`, `pipeline.py` |
| `data/dataset2_test.jsonl` | Test set (Dataset2, 250 tweets) |
| `outputs/` | Our results: one JSON per model, `summary.md`, `summary.json` |
| `report/COMP451_Report.docx` | Team report (the one to grade, includes the video link) |
| `model_lab/` | Optional local results UI (`python model_lab/serve.py`, port 8780) |
| `README.md`, `README_Tr.md` | Setup and usage (English, Turkish) |

## How to run the test phase

1. Download the trained models from the Google Drive folder above. Unzip so that the folders `models/model1_char`, `models/model2_bpe`, `models/model3_distilbert` exist next to `run_pipeline.sh`.
2. `pip install -r requirements.txt`
3. `bash run_pipeline.sh`

The model weights are not inside this zip because of their size (254 MB). `run.sh` trains them again from scratch instead.
