# Week 3 · Fine-tuning XLM-R

I used the same split as the three-class Week 2 baseline. Both tasks share the last transformer layer. Each has a separate classifier.

| Task | Labels | Hindi training examples used |
|---|---|---|
| Sentiment | Negative, Positive, Neutral | 1,013 / 1,017 / 611 |
| Intent | Opinion, Factual, Inquiry | 691 / 31 / 1,870 |

## Running the notebooks

1. Run Week 2 first to generate `Week_2/data/week2_dataset_three_class.csv`. The notebooks check its hash against the Week 2 settings.
2. Open `Week3_A_Training.ipynb` and run all cells. The first run needs the XLM-R base weights. It saves the frozen layers’ token vectors for reuse.
3. Run `Week3_B_Evaluation.ipynb` with the same local outputs. It reads the saved logits, compares Week 2 and Week 3 and plots the errors and confidence scores.
4. Run [Week3_C_Sentiment.ipynb](Week3_C_Sentiment.ipynb) to test LoRA and predict both labels. It needs the Hindi review experiment at the end of Week 2 B, including its local IIT Patna archive and embedding cache. The final cell defines `classify` for a list of cleaned texts.
5. Run [Week3_D_Transfer.ipynb](Week3_D_Transfer.ipynb) with the Week 1 Samanantar sample available. It downloads MUBASE once, checks the file hashes and saves the small prediction heads under `outputs/local/transfer/`.

All four notebooks work from the repository root or the Week_3 folder. The saved runs used Python 3.10 on CPU. For a fresh notebook kernel, the tested packages are

```bash
python -m pip install torch==2.8.0 transformers==4.57.6 sentencepiece numpy==2.0.2 pandas==2.3.3 scikit-learn==1.6.1 scipy==1.15.3 matplotlib==3.10.9 ipykernel requests
```

## Training

I used 4,511 Hindi training rows and 844 Hindi validation rows. Only the first 11 transformer layers and embeddings are frozen. I fine-tuned layer 12 and both heads with AdamW, batch size 32 and a maximum of 128 tokens. The frozen token vectors are stored in half precision and converted to float32 for training.

Each loss skips its own missing labels. I also masked the 84 uncertain Hindi training intents, including 35 of the 66 Factual labels. Sentiment uses balanced weights throughout. For intent I compared balanced and equal weights using seeds 42, 43 and 44. Each run keeps the epoch with the highest mean of the two Hindi validation macro-F1 scores.

## Test results

Macro-F1 averaged over the three Week 3 seeds. Both Week 3 columns use balanced sentiment weights.

| Task | Language | Week 2 frozen | Week 3 balanced intent | Week 3 equal intent |
|---|---|---:|---:|---:|
| Intent | Hindi | 0.7144 | 0.7428 | 0.6440 |
| Intent | Bengali | 0.6320 | 0.6902 | 0.6355 |
| Intent | Marathi | 0.6628 | 0.6793 | 0.6330 |
| Sentiment | Hindi | 0.5019 | 0.4335 | 0.4603 |
| Sentiment | Bengali | 0.3603 | 0.3793 | 0.3660 |
| Sentiment | Marathi | 0.4352 | 0.3752 | 0.4559 |

Balanced intent training improved mean intent macro-F1 over the frozen baseline in all three languages. With equal intent weights, Factual F1 was zero across every seed and language. Balanced training helped, though Factual remained the weakest intent class.

Sentiment was less consistent. With balanced intent weights, Bengali sentiment macro-F1 ranged from 0.287 to 0.435 across seeds. Neutral F1 averaged 0.507 in Hindi, 0.130 in Bengali and 0.069 in Marathi. The Hindi training split has Neutral labels only in UMSAB, so label and source are closely linked.

## Separate sentiment experiment

The [Databricks guide](https://www.databricks.com/blog/llm-fine-tuning) suggested trying a lightweight adapter. Notebook C starts with the frozen Week 2 sentiment classifier that used 4,172 additional IIT Patna training reviews, weighted at 0.1 each before class balancing. I kept that classifier fixed and trained rank-8 LoRA updates on the last layer's query and value projections. Only 24,576 parameters changed.

I picked a single epoch across seeds using the mean macro-F1 of the original Hindi validation set and the IIT Patna validation set. The adapter had to improve this mean and preserve the original Hindi score. Epoch 1 scored 0.5997 against 0.6021 for the frozen classifier. The selected combination keeps the frozen sentiment classifier and the weighted seed-42 intent checkpoint. Both predictions matched the saved model paths on 16 validation reviews.

| Sentiment test macro-F1 | Joint model | Frozen + IIT Patna | LoRA + IIT Patna |
|---|---:|---:|---:|
| Hindi | 0.4335 | 0.5147 | 0.5164 |
| Bengali | 0.3793 | 0.3678 | 0.3746 |
| Marathi | 0.3752 | 0.5849 | 0.5792 |

The joint and LoRA columns average three seeds. The frozen classifier is the single Week 2 reference. Only the last two columns use identical training data. The selected classifier overpredicts Neutral in Bengali, with 1,136 predictions for 358 true Neutral examples. The selected model's Bengali accuracy is 0.3691, down from 0.4740 for the joint model. See [validation scores](outputs/adapter_validation.csv) and [test results](outputs/sentiment_comparison.csv).

## Reading the results

The main comparison uses the six-source Week 2 dataset. The separate IIT Patna experiment added product reviews, so Notebook B shows it separately. Scores on these test sets are exploratory because the same examples were evaluated in Week 2.

The main intent scores include unsure test reviews for comparison with Week 2. Only 13 test examples per language are Factual. Inquiry comes from MASSIVE during training and IndicQA during testing. The model may learn to distinguish questions from reviews using dataset-specific wording. Only the IndicSentiment subset has aligned translations for a paired comparison.

## Transfer and faster prediction

[Notebook D](Week3_D_Transfer.ipynb) keeps the Week 3 intent checkpoint and compares three sentiment methods. The frozen classifier uses Hindi sentiment labels including the IIT Patna reviews. Samanantar adjusts its class scores using unlabelled parallel sentences. Bengali 300 trains a separate classifier with 300 Bengali labels and selects regularisation using another 300 development labels.

| Test set | Rows | Frozen Hindi | Samanantar | Bengali 300 |
|---|---:|---:|---:|---:|
| Original Bengali | 1,742 | 0.3678 | 0.4183 | 0.3945 |
| Original Marathi | 2,423 | 0.5849 | 0.5423 | — |
| MUBASE Bengali | 6,464 | 0.2817 | 0.3589 | 0.5243 |

The table shows sentiment macro-F1. The [MUBASE benchmark](https://github.com/AridHasan/MUBASE/tree/f312f8c89f38fa1f5ddc8505f3d0633085d83253/Dataset) was separate from the earlier experiments. I removed repeated normalized texts and matches with the earlier datasets. Its test labels were reserved for reporting. [Detailed scores](outputs/transfer_metrics.csv) include class-level F1, accuracy and Neutral prediction counts.

For each language, 512 English–Indic pairs estimate the mean shift and 128 pairs check the distance after alignment. In Bengali the adjustment reduced Neutral predictions from 1,136 to 557 on the original 1,742 examples. Neutral F1 still dropped from 0.351 to 0.295. The improvement in overall macro-F1 came from Positive and Negative. Marathi performed better without the adjustment. The language defaults reflect these observations and need another evaluation before a deployment claim.

I also trained rank-8 adapters on layers 11 and 12 across three seeds. Caching the first ten layers and sampling the extra reviews reduced each epoch from 6,813 to 3,058 rows. The best two-layer validation mean was 0.5997, below the frozen model's 0.6021. The deeper adapters did not replace it. See the [validation runs](outputs/two_layer_validation.csv).

### Predicting from Python

Run A through D once to create the ignored local files. After that, start Python from the repository root and load the model once.

```python
from Week_3.predict import IndicClassifier

model = IndicClassifier()
print(model.predict(["এই বইটা আমার ভালো লেগেছে।"], language="bn"))
print(model.predict(["इसे इस्तेमाल करना आसान है।"], language="hi"))
```

The default uses Samanantar alignment for Bengali and the frozen Hindi classifier for Hindi and Marathi. Set `method="hindi"` for the unadjusted comparison, `method="aligned"` to request the language correction, or `method="bn300"` for the supervised Bengali classifier. All modes return both labels in input order. A sentiment prediction for a question is uncertain because the question datasets do not supply sentiment labels.

[The predictor](predict.py) shares the first eleven layers between tasks, sorts texts by length and processes repeated inputs once per call. On 64 Bengali examples, the median CPU time over three runs fell from 1.897 seconds at batch size 1 to 0.857 seconds at batch size 16, excluding model loading. Both labels matched saved predictions in all three modes.

## Files

The small tables in `outputs/` contain training history, settings, overall comparisons, source scores, per-class scores and calibration. The notebooks include the figures and bootstrap intervals. `outputs/local/` holds the token cache, logits, predictions, selected mistakes and the weighted seed-42 checkpoint. That checkpoint contains the final layer and the two heads and requires the base model. The local files stay out of Git.
