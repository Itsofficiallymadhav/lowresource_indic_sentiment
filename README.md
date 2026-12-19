# Cross-lingual sentiment and intent for Hindi, Bengali and Marathi

Model A trains one XLM-R encoder with two heads on 4,503 Hindi rows and tests transfer to Bengali and Marathi.<br>
Its sentiment macro-F1 stayed near 0.46. All 607 Neutral training examples came from UMSAB and none used Devanagari.<br>
A question-mark rule scored 0.79–0.81 on intent and fell to about 0.10 when question marks were removed.<br>
Model B adds local labels and separate classifiers for reviews and social media. Marathi sentiment rose from 0.457 to 0.817.<br>
The table shows **macro-F1** on the same test rows in **Hindi / Bengali / Marathi** order.

| Setting | Sentiment | Intent |
|---|---|---|
| [Frozen XLM-R](Week_2/outputs/three_class/metrics.csv) | 0.506 / 0.360 / 0.434 | 0.714 / 0.632 / 0.660 |
| [A · Hindi-only fine-tuning](Week_4/outputs/metrics.csv) | 0.456 / 0.464 / 0.457 | 0.665 / 0.612 / 0.628 |
| [B · supervised, second pass](Week_4/outputs/refined_paired_results.csv) | **0.589 / 0.649 / 0.817** | **0.819 / 0.785 / 0.766** |

Use **A** to measure transfer without target-language task labels. Choose **B** when local labels are available and the extra classifiers, storage and maintenance are affordable. The scores are exploratory because earlier test errors informed later changes.

[Final report](Reports/Final_Report.pdf) · [Six-example demo](Final/Demo.ipynb) · [Final pipeline](Final/Final_Pipeline.ipynb) · [Model downloads](https://github.com/Itsofficiallymadhav/lowresource_indic_sentiment/releases/tag/v1.0-models)

## Run it

Use Python 3.10 and select **Python (Indic NLU)** in Jupyter or VS Code.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name indic-nlu --display-name "Python (Indic NLU)"
```

- **Try six reviews.** Run [Demo.ipynb](Final/Demo.ipynb). It downloads the frozen XLM-R encoder and checks the SHA-256 of the 91 KB review and intent heads. Confidence refers to sentiment. The demo skips the social-media classifier.
- **Try Model A.** Run [Final_Pipeline.ipynb](Final/Final_Pipeline.ipynb) with the default settings. It verifies the 1.11 GB checkpoint. Without the CSV it shows saved metrics and runs live predictions. With the CSV it recomputes all six scores and confusion matrices.
- **Train Model A.** Run Week 1 and Week 2 A first. Set `QUICK_RUN = True` for a 500-row check or `RETRAIN = True` for the full run. `ADD_TARGET = True` adds Bengali and Marathi training rows from Week 2 to the shared model. This is a separate experiment from B.
- **Rebuild Model B.** Run Week 1, Week 2 A and B, then Week 4 A and B with training enabled in B. Only aggregate results are needed to view Week 4 B. Its full social-media classifiers contain training vocabulary and stay local.

## Repository map

| Folder | Notebooks and results |
|---|---|
| Week 1 | [Preprocessing and label checks](Week_1/Week1_CrossLingual_Preprocessing.ipynb) |
| Week 2 | [Splits](Week_2/Week2_A_DataPrep.ipynb) · [Frozen baselines](Week_2/Week2_B_Baseline.ipynb) · [Data counts](Week_2/data/dataset_summary.csv) |
| Week 3 | [Training](Week_3/Week3_A_Training.ipynb) · [Evaluation](Week_3/Week3_B_Evaluation.ipynb) · [Sentiment](Week_3/Week3_C_Sentiment.ipynb) · [Transfer](Week_3/Week3_D_Transfer.ipynb) |
| Week 4 | [A](Week_4/Week4_A_FineTuning.ipynb) · [B](Week_4/Week4_B_Optimisation.ipynb) · [Tokenizer analysis](Week_4/Tokenizer_Analysis.ipynb) |
| Final | [Inference demo](Final/Demo.ipynb) · [Model A from data to predictions](Final/Final_Pipeline.ipynb) |
| Data | [Annotation guide](Data/annotation_guide.md) · [Independent intent check](Data/Intent_Check.ipynb) |
| Reports | [Six-page summary](Reports/Final_Report.pdf) · [Weekly reports](Reports/) |

## What the checks showed

On [1,000 sentiment texts per language](Week_4/outputs/fertility.csv), XLM-R used 1.54 / 1.80 / 2.30 tokens per whitespace word and MuRIL used 1.39 / 1.33 / 1.95. Run Week 4 A first to generate the local predictions for this analysis. Only Marathi showed a steady rise in [Model A errors](Week_4/outputs/fertility_errors.csv) across thirds of XLM-R fertility (38.6%, 45.9%, 46.5%). This compares tokenizer behaviour. MuRIL classification was not tested.

### CPU and Kaggle T4 benchmark

One Model A epoch used 500 Hindi training rows, 250 validation rows and 498 test rows. Both runs used seed 42, 32 examples per batch and two gradient accumulation steps. Training time excludes validation, downloads and checkpoint saving.

| Metric | [CPU · FP32](Week_4/outputs/quick_run_cpu.json) | [Tesla T4 · FP16](Week_4/outputs/Kaggle_T4_FP16.ipynb) |
|---|---:|---:|
| Epoch time | 69.60 s | 2.72 s |
| Peak allocated GPU memory | — | 5.587 GiB |
| Validation sentiment macro-F1 | 0.2359 | 0.1914 |
| Validation intent macro-F1 | 0.2838 | 0.2838 |
| Mean test sentiment macro-F1 | 0.2483 | 0.2051 |
| Mean test intent macro-F1 | 0.3142 | 0.3143 |

The T4 run was **25.59× faster**. Both hardware and precision changed, so this single comparison cannot isolate the effect of FP16. Test scores average the three language scores equally. The GPU means use the four-decimal values in the notebook. The full training results above are unchanged.

To repeat the GPU check, attach the Week 2 CSV privately on Kaggle, enable a GPU and internet access, and run the linked notebook. The full [pipeline](Final/Final_Pipeline.ipynb) supports the same check with `QUICK_RUN = True`.

## Threats to validity

Review intents are silver labels and Inquiry comes from question sources. Each language has just 13 Factual test reviews. [Punctuation](Week_4/outputs/punctuation_probe.csv), script and source can reveal the label. The old tests were inspected during development. Paired intervals cannot correct this bias.

The [450 candidate texts](Data/intent_gold_test.csv) are synthetic, matched across languages and unlabelled. They include rhetorical and unpunctuated questions. The [blind subset](Data/second_reviewer.csv) contains 50 of them. The check waits for independent human labels and adjudication. No gold macro-F1 or Cohen’s kappa has been measured.

## Code and data terms

The [MIT license](LICENSE) covers original project code. The external datasets, model weights and pretrained encoders have separate terms. Keep generated data local.

<details>
<summary>Dataset sources and terms</summary>

| Dataset | Upstream terms |
|---|---|
| [IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment) | No explicit license on the linked dataset card. Check with AI4Bharat before redistribution. |
| [Samanantar](https://huggingface.co/datasets/ai4bharat/samanantar) | CC BY-NC 4.0 on the dataset card. |
| [UMSAB](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual#licensing-information) | The card cites CC BY 3.0 and Twitter platform and API terms. |
| [SentNoB](https://huggingface.co/datasets/khondoker/SentNoB) | CC BY-ND 4.0 on the dataset card. |
| [MahaSent](https://github.com/l3cube-pune/MarathiNLP/tree/main/L3CubeMahaSent%20Dataset) | No explicit license verified for the tweet files. Consult L3Cube before reuse. |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) | CC BY 4.0. Selected queries were mapped to Inquiry. |
| [IndicQA](https://huggingface.co/datasets/ai4bharat/IndicQA) | CC BY 4.0. Questions were used for intent evaluation. |
| [IndicSQuAD](https://huggingface.co/datasets/l3cube-pune/indic-squad) | CC BY 4.0. Endait et al. (2025). Sampled questions were mapped to Inquiry. |
| [SentiMix](https://aclanthology.org/2020.semeval-1.100/) and [IIT Patna reviews](https://www.kaggle.com/datasets/warcoder/iit-patna-product-reviews) | Consult the original providers for distribution terms. |

</details>

<details>
<summary>Weekly experiments, ablations and published comparisons</summary>

Select **Python (Indic NLU)** in VS Code or Jupyter. Run each notebook from top to bottom in a fresh kernel. For all experiments, run Week 1, Week 2 A and B, Week 3 A through D and Week 4 A and B in order. For the final experiment you can skip Week 3 and use its saved settings and scores. You can start from the repository root or the corresponding week folder. The first run needs internet access for the datasets and XLM-R weights. Keep several GB free for local files.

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

Week 2 A builds `Week_2/data/week2_dataset_three_class.csv` locally. Weeks 2, 3 and 4 use this same file. Git tracks the two inputs and [dataset_summary.csv](Week_2/data/dataset_summary.csv). The generated review text, embedding caches and training runs stay out of Git.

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

IndicSentiment provides official validation and test sets. This project combines them and creates its own grouped train, validation and test split. Of the official test reviews, 700 review IDs appear in our Hindi training split. Their Bengali and Marathi translations are kept out of our evaluation split. The results on IndicSentiment therefore measure transfer on our custom split and cannot be submitted as official IndicXTREME benchmark scores.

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

[Week 3 outputs](Week_3/outputs) include training history, settings, scores, calibration and the transfer experiments. The three-class settings store the dataset SHA-256 and XLM-R revision. If the data changes, rerun Week 2 A and B, Week 3 A through D and Week 4 in order. The local caches, predictions, error examples and checkpoints in `Week_3/outputs/local/` stay out of Git.

The reported comparisons are exploratory. These test sets were inspected during development, including when choosing the language defaults. A deployment claim would need fresh evaluation with independently reviewed labels.

## Week 4 A — Fine-tuning and evaluation

[Week4_A_FineTuning.ipynb](Week_4/Week4_A_FineTuning.ipynb) trains a shared XLM-R encoder and two classification heads on the same 4,503 Hindi training rows. The two heads predict sentiment and intent separately. I used 844 Hindi validation rows to select epoch 2 of 2 by mean macro-F1. I also fitted a separate softmax temperature for each task on its labelled validation rows.

All 12 transformer layers were trainable. AdamW used a learning rate of 2e-5 for the encoder, 5e-4 for the heads and 10% warmup. I accumulated gradients over two batches of 32. The recorded run used seed 42 and float32 on CPU. The CUDA mixed-precision path was not tested here.

### Test results

| Task | Language | Rows | Accuracy | Micro-F1 | Frozen macro-F1 | Full macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Sentiment | Hindi | 1,041 | 0.4659 | 0.4659 | 0.5062 | 0.4563 |
| Sentiment | Bengali | 1,742 | 0.5545 | 0.5545 | 0.3603 | 0.4644 |
| Sentiment | Marathi | 2,423 | 0.5477 | 0.5477 | 0.4340 | 0.4567 |
| Intent | Hindi | 1,717 | 0.9476 | 0.9476 | 0.7144 | 0.6648 |
| Intent | Bengali | 1,935 | 0.9152 | 0.9152 | 0.6317 | 0.6120 |
| Intent | Marathi | 1,773 | 0.9408 | 0.9408 | 0.6596 | 0.6282 |

Full fine-tuning raised sentiment macro-F1 over the frozen baseline in Bengali (0.3603 to 0.4644) and Marathi (0.4340 to 0.4567). Hindi sentiment and all three intent scores declined. Of 1,935 Bengali intent examples, 1,762 were questions. Accuracy reached 91.5% while Factual precision was 9.8% (6 of 61 predictions).

The [source breakdown](Week_4/outputs/metrics.csv) includes confidence calibration before and after temperature scaling. The [per-class table](Week_4/outputs/per_class.csv) gives precision, recall, F1 and predicted counts. The [paired analysis](Week_4/outputs/paired_transfer.csv) compares the same 173 translated reviews in each language, with bootstrap intervals for the accuracy gaps.

### Context from published work

These are source-level scores. The full model uses Hindi training labels only, and the papers use different training data and evaluation protocols.

| Dataset | Metric | Week 2 | Week 4 | Published reference |
|---|---|---:|---:|---|
| IndicSentiment (Bengali) | Accuracy | 82.1% | 90.8% | XLM-R 88.7%; IndicBERT + Samanantar 93.0% |
| IndicSentiment (Marathi) | Accuracy | 84.4% | 89.6% | XLM-R 89.3%; IndicBERT + Samanantar 93.8% |
| UMSAB (Hindi) | Macro-F1 | 42.0% | 30.7% | XLM-R 36.6%; XLM-T 40.3% (Hindi-only) |
| SentNoB (Bengali) | Micro-F1 | 42.9% | 51.6% | mBERT 52.8%; n-gram model 64.6% (paper-reported F1) |
| MahaSent (Marathi) | Accuracy | 52.0% | 52.1% | XLM-R 82.0% (Marathi training labels) |

References:
- [Doddapaneni et al., ACL 2023, IndicXTREME, Table 15](https://aclanthology.org/2023.acl-long.693.pdf)
- [Barbieri et al., LREC 2022, XLM-T, Table 5](https://aclanthology.org/2022.lrec-1.27.pdf)
- [Islam et al., Findings of EMNLP 2021, SentNoB, Table 3](https://aclanthology.org/2021.findings-emnlp.278.pdf)
- [Joshi, WILDRE 2022, MahaCorpus and MahaBERT, Table 2](https://aclanthology.org/2022.wildre-1.17.pdf)

The IndicSentiment paper trained on different data and retained the official test set. Our sample contains 173 held-out reviews in each language from our custom split. Our UMSAB and SentNoB tests also exclude a few rows after cleaning. SentNoB describes its evaluation metric as micro-F1, though its reported precision, recall and F1 values differ. These references provide context for our results, rather than a leaderboard comparison.

### Does extra Hindi review data help?

The original Hindi training set has 607 Neutral examples. All came from UMSAB and none contained Devanagari. On 521 separate IIT Patna product reviews the full model missed all 213 Neutral examples. I kept its encoder fixed and refitted the sentiment classifier with 4,172 additional training reviews. The [comparison of three heads](Week_4/outputs/sentiment_heads.csv) includes a refit without the added reviews.

The revised classifier recognised 157 of 213 Neutral reviews (F1 0.7458). Marathi test macro-F1 rose from 0.4567 to 0.5977 and Bengali fell from 0.4644 to 0.4303. I kept the original classifier as the default because the revised classifier lowered the original Hindi validation score from 0.5436 to 0.5290. I tried this after seeing errors on the product test, so these results need confirmation on new data.

### Reusing the model

Run Week 4 A to load the saved checkpoint or train one if needed. Set `retrain = True` to train again.

```python
classify(["यह किताब मुझे बहुत पसंद आई।", "ট্রেন কখন ছাড়বে?", "हा फोन वापरायला सोपा आहे."])
```

For product reviews, use `classify(["इस फोन में दो सिम लगते हैं।"], review_head=review_head)` to change only the sentiment prediction.

The weights, logits, example-level predictions and review queue stay in `Week_4/outputs/local/`. The final notebooks also support inference from released weights. Allow about 1.1 GB for the Week 4 checkpoint alone. The [Week 4 report](Reports/Week4_Report.pdf) includes six confusion matrices, the tokenizer analysis and checks on uncertain Factual labels and Neutral sentiment in Hindi product reviews.

## Week 4 B — Optimisation

[Week4_B_Optimisation.ipynb](Week_4/Week4_B_Optimisation.ipynb) adds Bengali and Marathi training examples and separate classifiers for reviews and social media. Both passes use the same test rows as Week 4 A. The gains reflect changes in both training data and models.

| Task | Language | Test rows | Hindi-only macro-F1 | First-pass macro-F1 | Change in points (95% interval) |
|---|---|---:|---:|---:|---:|
| Sentiment | Hindi | 1,041 | 0.4563 | 0.5891 | +13.3 [9.4, 17.2] |
| Sentiment | Bengali | 1,742 | 0.4644 | 0.6386 | +17.4 [14.6, 20.3] |
| Sentiment | Marathi | 2,423 | 0.4567 | 0.8215 | +36.5 [34.3, 38.5] |
| Intent | Hindi | 1,717 | 0.6648 | 0.7415 | +7.7 [1.2, 14.1] |
| Intent | Bengali | 1,935 | 0.6120 | 0.6115 | −0.1 [−3.3, 3.2] |
| Intent | Marathi | 1,773 | 0.6282 | 0.6185 | −1.0 [−8.2, 5.3] |

The [paired intervals](Week_4/outputs/paired_results.csv) use 5,000 bootstrap samples per task and language. They reflect test-row variation for fitted models. Previous development used these test sets. I also reserved 600 balanced examples per language from newly introduced training sources and 450 more from validation sources. The [sentiment results](Week_4/outputs/final_metrics.csv) include both reserves. No confidence threshold removes rows from the main scores.

### What changed the results?

- **Domain and script.** The original Hindi Neutral training rows came entirely from UMSAB. I added [SentiMix](https://aclanthology.org/2020.semeval-1.100/), SentNoB and MahaSent training data, then tested word and character n-grams, XLM-R and [XLM-T](https://aclanthology.org/2022.lrec-1.27/). The final ensemble used the tuned XLM-T layer only for Hindi. The [validation weights](Week_4/outputs/final_validation.csv) show exactly which components contributed. In the original three-class social-media tests, macro-F1 reached 0.5333 on UMSAB, 0.6226 on SentNoB and 0.8155 on MahaSent. The corresponding Marathi accuracy was 81.6%, close to the 82.0% published XLM-R reference above. Training data and preprocessing differ.
- **Cost of validation.** With [540 labels per language](Week_4/outputs/allocation.csv), moving from 90 training and 450 validation labels to 450 training and 90 validation labels raised mean held-out macro-F1 in all three languages. Three-fold calibration with all 540 examples gave the highest mean in Bengali and Marathi. Hindi favored 450/90. These estimates use three random draws and a shared Hindi prior.
- **Translation consistency.** Giving each group of translated reviews one total unit of weight worked well. A penalty of 0.1 raised agreement with Hindi for both target languages but lowered IIT Patna macro-F1 from 0.705 to 0.684. [Validation](Week_4/outputs/parallel_validation.csv) selected zero penalty. See the [ablation](Week_4/outputs/parallel_metrics.csv).
- **Intent.** Hindi improved. The Bengali and Marathi intervals include zero. There are only 13 silver Factual examples per language in the test set. See the [class breakdown](Week_4/outputs/first_per_class.csv). In a separate [MASSIVE](https://www.amazon.science/code-and-datasets/massive) test restricted to questions and commands, the two-way classifier scored 0.9530 in Hindi and 0.9353 in Bengali. These scores describe assistant-mode inputs only.

The [punctuation experiment](Week_4/outputs/punctuation_probe.csv) shows why intent needs a more varied test set. A question-mark rule with the same review classifier scored 0.792–0.814 across languages. After removing question marks, it fell to 0.097–0.105. The learned classifier scored 0.601–0.766 after removal. I kept the rule as a diagnostic only.

The research contribution is the controlled comparison of label allocation, translation agreement and source effects. Both [consistency regularization](https://aclanthology.org/2021.acl-long.264/) and [domain experts](https://dspace.mit.edu/entities/publication/453bf148-0799-40dc-a68b-ccf8c9b72016) have prior work. A stronger test would collect independently annotated Opinion, Factual and Inquiry examples from the same domains, including questions without punctuation.

### Reproduce or predict

Week 4 B shows saved results by default. To train both passes, run Week 4 A first, then set `retrain = True` in Week 4 B and run all cells. The [sentiment](Week_4/outputs/sources.json) and [intent](Week_4/outputs/intent_matched_sources.json) files list source revisions and checksums.

After training, try these examples in Week 4 B.

```python
classifier = IndicClassifier()
classifier.predict(["हा फोन वापरायला सोपा आहे."], language="mr")
classifier.predict(["আগামীকাল আবহাওয়া কেমন থাকবে?"], language="bn", assistant=True)
```

The default returns both predictions, the selected domain and sentiment confidence. Sentiment on questions is unverified. Assistant mode returns only Inquiry or Action and supports Hindi and Bengali. The audit compares live predictions on 108 original texts and 24 assistant utterances with predictions from cached features and checks every paired label against Week 4.

### Second pass

I added 1,200 [IndicSQuAD](https://arxiv.org/abs/2505.03688) training questions per language alongside assistant queries, with another 300 each for validation and recall checks. Translations with the same question ID share a split. I removed normalized matches with the earlier datasets and stripped question marks from intent inputs. The original IndicQA questions stayed in the test set. The new classifier missed 19 of 4,906 questions, down from 343. Opinion and Factual still use silver labels, with only 13 Factual test examples per language.

For sentiment I trained linear classifiers and three neural networks per language on the full filtered social training data. I chose the blend on validation data. The product review and assistant classifiers stayed fixed. All values below are macro-F1 on the original test rows.

| Task | Language | Hindi-only | First pass | Second pass | Rows |
|---|---|---:|---:|---:|---:|
| Sentiment | Hindi | 0.4563 | 0.5891 | 0.5891 | 1,041 |
| Intent | Hindi | 0.6648 | 0.7415 | 0.8193 | 1,717 |
| Sentiment | Bengali | 0.4644 | 0.6386 | 0.6493 | 1,742 |
| Intent | Bengali | 0.6120 | 0.6115 | 0.7853 | 1,935 |
| Sentiment | Marathi | 0.4567 | 0.8215 | 0.8174 | 2,423 |
| Intent | Marathi | 0.6282 | 0.6185 | 0.7660 | 1,773 |

The [paired intervals](Week_4/outputs/refined_paired_results.csv) compare the second pass with Week 4 and the first pass. The [class breakdown](Week_4/outputs/refined_per_class.csv) and [validation choices](Week_4/outputs/refined_sentiment_validation.csv) show where gains were limited. Earlier test errors informed this work, so the comparisons are exploratory. Questions and reviews still come from different sources.

Use `IndicClassifier(refined=False)` for the first pass. The [source manifest](Week_4/outputs/question_sources.json) records the first 16 MiB sampled from each training file of [L3Cube IndicSQuAD](https://huggingface.co/datasets/l3cube-pune/indic-squad), Endait et al. (2025), CC BY 4.0.

</details>
