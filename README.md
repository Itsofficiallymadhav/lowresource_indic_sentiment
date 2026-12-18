# Cross-Lingual Sentiment and Intent Alignment for Low-Resource Languages

I trained on Hindi and evaluated on Hindi, Bengali and Marathi. The two tasks are sentiment (Negative, Positive, Neutral) and intent (Opinion, Factual, Inquiry). A separate supervised experiment uses 300 Bengali training labels and 300 development labels.

The [dataset summary](Week_2/data/dataset_summary.csv) shows the current data by source, language, split and class. The [Week 3 comparison](Week_3/outputs/comparison.csv) gives the mean and standard deviation across three seeds. The [Week 1 report](Reports/Week1_Report.pdf) and [Week 2 report](Reports/Week2_Report.pdf) cover the earlier work, including the original binary baseline.

## Setup

I used Python 3.10. From the repository root on macOS or Linux, run the following once.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name indic-nlu --display-name "Python (Indic NLU)"
```

Select **Python (Indic NLU)** in VS Code or Jupyter. Run each notebook from top to bottom in a fresh kernel, starting with Week 1, then Week 2 A and B, then Week 3 A through D. You can start from the repository root or the corresponding week folder. The first run needs internet access for the datasets and XLM-R weights. Keep several GB free for local files.

If a restricted environment blocks PyTorch shared memory during Samanantar streaming, run `%env USE_TORCH=0` before the first import in Week 1. Restart the kernel before Week 2 so PyTorch is available for training.

## Week 1 — Data curation and preprocessing

[Week1_CrossLingual_Preprocessing.ipynb](Week_1/Week1_CrossLingual_Preprocessing.ipynb) cleans text, checks labels and duplicates, and saves five local files in `Week_1/data/processed/`.

| Source | File | Use |
|---|---|---|
| IndicSentiment | `indic_sentiment_processed.csv` | Parallel reviews with Positive and Negative labels |
| Samanantar | `samanantar_parallel_sample.csv` | First 5,000 English–Indic pairs per language for alignment |
| UMSAB, SentNoB and MahaSent | `supplementary_sentiment.csv` | Three-class sentiment |
| MASSIVE | `inquiry_candidates.csv` | Six information-seeking Hindi intents mapped to Inquiry |
| IndicQA | `inquiry_eval.csv` | Evaluation questions with a derived Inquiry label |

I normalised whitespace and digits, removed URLs, email addresses and mentions, and kept emojis and hashtag words. IndicNLP tokenisation is used for exploration. The model uses XLM-R's own tokenizer on the cleaned text.

## Week 2 — Dataset preparation and baselines

1. [Week2_A_DataPrep.ipynb](Week_2/Week2_A_DataPrep.ipynb) reads the Week 1 files, [split_manifest.csv](Week_2/data/split_manifest.csv) and [intent_labels.csv](Week_2/data/intent_labels.csv). The manifest contains review IDs, sentiment, splits and numbers extracted from the English reviews for alignment checks. The intent file contains silver labels and uncertainty flags.
2. [Week2_B_Baseline.ipynb](Week_2/Week2_B_Baseline.ipynb) trains logistic regression on frozen XLM-R embeddings. It selects regularisation and class weights on Hindi validation and saves [three-class metrics](Week_2/outputs/three_class/metrics.csv). The last cell runs [hindi_sentiment.py](Week_2/hindi_sentiment.py) for the [additional Hindi review and intent experiments](Week_2/outputs/hindi_sentiment/weighted_results.csv).

### Current dataset

Week 2 A builds `Week_2/data/week2_dataset_three_class.csv` locally. Both weeks use this same file. Git tracks the two inputs and [dataset_summary.csv](Week_2/data/dataset_summary.csv). The generated review text, embedding caches and model checkpoints stay local.

| Source | Train | Validation | Test |
|---|---:|---:|---:|
| IndicSentiment | 2,418 | 519 | 519 |
| UMSAB | 1,828 | 324 | 868 |
| MASSIVE | 1,869 | 347 | 0 |
| IndicQA | 0 | 0 | 4,906 |
| SentNoB | 0 | 0 | 1,569 |
| MahaSent | 0 | 0 | 2,250 |
| **Total** | **6,115** | **1,190** | **10,112** |

Of 17,448 candidate rows, 17,417 remain after conflict and duplicate checks. An extra check for punctuation and spacing variants removed seven UMSAB and one MASSIVE training rows that matched held-out examples. It preserves symbols such as emoji. Translations of each review stay together.

Only IndicSentiment has both labels. Questions have no sentiment annotation, and the extra sentiment datasets have no intent annotation. Each task skips missing labels. Neutral always requires an explicit sentiment label.

### Original binary experiment

Week 2 A also regenerates `week2_dataset.csv` for the original review-only experiment. Two reviews lacked sentiment and two were duplicates, leaving 1,152 reviews in three languages. Each language has 806 training, 173 validation and 173 test reviews. The English number checks matched the corresponding translation in 98% of Hindi, 97% of Bengali and 96% of Marathi cases.

The [archived binary results](Week_2/outputs/binary/metrics.csv) use only 173 test reviews per language. They cover a different task and test population from the three-class results.

| Test macro-F1 | Hindi | Bengali | Marathi |
|---|---:|---:|---:|
| Sentiment, frozen XLM-R | 0.942 | 0.878 | 0.884 |
| Intent, frozen XLM-R | 0.697 | 0.627 | 0.536 |

## Week 3 — Joint sentiment and intent classification

1. [Week3_A_Training.ipynb](Week_3/Week3_A_Training.ipynb) caches the frozen layers and fine-tunes the final XLM-R layer with two classifiers.
2. [Week3_B_Evaluation.ipynb](Week_3/Week3_B_Evaluation.ipynb) compares the models with Week 2, plots errors and checks confidence calibration. It uses 1,000 bootstrap samples for seed 42.
3. [Week3_C_Sentiment.ipynb](Week_3/Week3_C_Sentiment.ipynb) tests a sentiment adapter and checks both predictions on 16 validation reviews. It requires the local IIT Patna archive and vectors from Week 2 B.
4. [Week3_D_Transfer.ipynb](Week_3/Week3_D_Transfer.ipynb) tests a second adapter, Samanantar alignment and supervised Bengali transfer. It downloads MUBASE and creates the local prediction heads.

### Training

I used 4,503 Hindi training rows and 844 Hindi validation rows. Each loss skips its missing labels. I also masked 84 uncertain training intents, including 35 of 66 Factual labels. The main experiment uses no Bengali or Marathi training labels.

| Task | Labels, in ID order | Hindi training counts after masking |
|---|---|---|
| Sentiment | Negative, Positive, Neutral | 1,012 / 1,015 / 607 |
| Intent | Opinion, Factual, Inquiry | 691 / 31 / 1,869 |

I froze the embeddings and first 11 transformer layers, cached their token vectors in half precision and trained layer 12 and both heads in float32 with AdamW, batch size 32 and a limit of 128 tokens. Sentiment uses balanced weights. I compared balanced and equal intent weights for seeds 42, 43 and 44. Each run keeps the epoch with the highest mean of the two Hindi validation macro-F1 scores.

### Three-class results

The [comparison table](Week_3/outputs/comparison.csv) reports test macro-F1. The last two columns average three seeds. Only classes present in each evaluated subset contribute to its macro-F1.

| Task | Language | Week 2 frozen | Week 3 balanced intent | Week 3 equal intent |
|---|---|---:|---:|---:|
| Intent | Hindi | 0.7144 | 0.7339 | 0.6437 |
| Intent | Bengali | 0.6317 | 0.6952 | 0.6334 |
| Intent | Marathi | 0.6596 | 0.6581 | 0.6292 |
| Sentiment | Hindi | 0.5062 | 0.4490 | 0.4652 |
| Sentiment | Bengali | 0.3603 | 0.3509 | 0.3952 |
| Sentiment | Marathi | 0.4340 | 0.4055 | 0.4511 |

Balanced intent training improved intent macro-F1 over Week 2 in Hindi and Bengali. Marathi was 0.0015 lower. With equal intent weights, Factual F1 was zero in all three languages across all seeds. Only 13 test reviews per language are Factual. Review intents are silver labels and the main scores include uncertain test annotations for consistency with Week 2.

With balanced intent weights the joint model trailed the frozen sentiment baseline in all three languages. All 607 Hindi training examples labelled Neutral came from UMSAB and none contained Devanagari. Source and script may therefore act as shortcuts. Similarly, Inquiry comes from MASSIVE during training and IndicQA at test time, while Opinion and Factual come from reviews. See the [per-class results](Week_3/outputs/per_class.csv) and [scores by source](Week_3/outputs/metrics.csv).

### Separate sentiment experiment

I added 4,172 Hindi product reviews from IIT Patna to 2,634 Hindi sentiment examples. Week 2 selected the review weight by maximising average validation macro-F1 across the original Hindi and IIT Patna validation sets while preserving the original Hindi baseline score. The [validation results](Week_2/outputs/hindi_sentiment/validation.csv) selected 0.25 before class balancing.

Following the [Databricks overview of fine-tuning](https://www.databricks.com/blog/llm-fine-tuning), I tested rank-8 LoRA on the last layer’s query and value projections. Only 24,576 parameters changed. I chose a common epoch across seeds using the same two validation sets. An adapter had to improve their mean while preserving the original Hindi validation score of the frozen classifier.

The frozen classifier averaged 0.6115 macro-F1 across the two validation sets. The best one-layer adapter averaged 0.6051 at epoch 1. I kept the frozen sentiment classifier and the weighted seed-42 intent checkpoint.

| Sentiment test macro-F1 | Joint, balanced | Frozen + IIT Patna | LoRA + IIT Patna |
|---|---:|---:|---:|
| Hindi | 0.4490 | 0.5082 | 0.5160 |
| Bengali | 0.3509 | 0.3782 | 0.3835 |
| Marathi | 0.4055 | 0.5849 | 0.5911 |

The joint and LoRA scores average three seeds. The frozen model is the single Week 2 reference. Only the last two columns use the same training data. See the [validation runs](Week_3/outputs/adapter_validation.csv) and [sentiment comparison](Week_3/outputs/sentiment_comparison.csv).

### Bengali and Marathi transfer

With rank-8 adapters on layers 11 and 12, I sampled 1,043 extra reviews per epoch for 3,677 training rows. The best two-layer validation mean was 0.6052 at epoch 2, below the frozen model's 0.6115. See the [two-layer validation runs](Week_3/outputs/two_layer_validation.csv).

For each language I used 512 English–Indic Samanantar pairs to estimate a mean shift and another 128 pairs to check distances. The supervised Bengali experiment uses 100 examples per sentiment class and another 300 for development. I removed normalised duplicates and matches with earlier datasets from [MUBASE](https://github.com/AridHasan/MUBASE/tree/f312f8c89f38fa1f5ddc8505f3d0633085d83253/Dataset) before sampling.

| Test macro-F1 | Rows | Frozen Hindi | Samanantar | Bengali 300 |
|---|---:|---:|---:|---:|
| Original Bengali | 1,742 | 0.3782 | 0.4237 | 0.3945 |
| Original Marathi | 2,423 | 0.5849 | 0.5733 | — |
| MUBASE Bengali | 6,464 | 0.2790 | 0.3449 | 0.5243 |

On the original Bengali test set, alignment reduced Neutral predictions from 1,166 to 728 for 358 true Neutral examples. Neutral F1 changed from 0.360 to 0.330. Marathi scored higher without alignment. The language defaults reflect these exploratory comparisons. See the [transfer results](Week_3/outputs/transfer_metrics.csv).

### Predicting from Python

Run the notebooks once to build the local models. Then load [IndicClassifier](Week_3/predict.py) from the repository root and pass a list of cleaned texts in one language.

```python
from Week_3.predict import IndicClassifier

model = IndicClassifier()
print(model.predict(["এই বইটা আমার ভালো লেগেছে।"], language="bn"))
print(model.predict(["इसे इस्तेमाल करना आसान है।"], language="hi"))
```

The default uses Samanantar for Bengali and the frozen Hindi classifier for Hindi and Marathi. Use `method="hindi"` for the unadjusted baseline, `method="aligned"` for alignment or `method="bn300"` for supervised Bengali sentiment. All modes use the weighted seed-42 intent checkpoint. Both labels are returned in input order. Sentiment predictions for questions have limited evidence because the question sources supply no sentiment labels.

The predictor shares the first eleven layers, batches similar lengths and processes duplicate inputs once. Notebook D checks both labels against saved predictions for 64 Bengali examples in all three modes and times individual and batched inference.

### Reproducing the results

[Week 3 outputs](Week_3/outputs) include training history, settings, scores, calibration and the transfer experiments. The three-class settings store the dataset SHA-256 and XLM-R revision. If the data changes, rerun Week 2 A and B, then Week 3 A through D. The local caches, predictions, error examples and checkpoints in `Week_3/outputs/local/` stay out of Git.

The reported comparisons are exploratory. These test sets were inspected during development, including when choosing the language defaults. A deployment claim would need fresh evaluation with independently reviewed labels.
