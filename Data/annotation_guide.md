# Intent annotation

These are **unlabelled candidates** for a future check. The 450 sentences are synthetic examples generated after model development. They cover 50 topics in three languages, with three utterances per topic. The design targets 50 examples per class and language. Keep natural disagreements and report the actual counts. Related translations and scripted examples limit generalisation.

**Assign one label to the speaker’s main purpose.** Use the words, not the question mark. Ignore whether a claim is true. Use a fluent reviewer for each language.

| Label | Meaning | Hindi | Bengali | Marathi |
|---|---|---|---|---|
| Opinion | A judgement, preference or rhetorical reaction | ये कैसी बेकार सेवा है? | গানটা বেশ মিষ্টি। | रंग मला आवडला नाही. |
| Factual | A checkable statement, including a reported question | उन्होंने पूछा कि कौन आया। | দোকানটি দশটায় খুলেছে। | पेटीत सहा कप आहेत. |
| Inquiry | A genuine request for information | इसकी कीमत जानना चाहता हूँ | এই পথটা কি খোলা? | इथून गाव किती दूर आहे |

If an answer is expected, choose Inquiry. A question inside a title or quotation alone does not make an Inquiry. Mark a genuinely ambiguous case for discussion outside the form before adjudication.

1. Leave the two original CSVs unchanged. Copy them as `primary.csv` and `secondary.csv` in this folder. The first reviewer fills the blank intent column in all 450 rows. An independent reviewer sees only the shuffled 50 rows in the second file. Neither sees model predictions or the other person's answers.
2. Keep both original judgements. Resolve disagreements together and save the agreed 450 rows as `adjudicated.csv`. Keep the same IDs, languages and wording. Only change labels on disputed rows. Kappa uses the two independent labels before resolution.
3. Run [Intent_Check.ipynb](Intent_Check.ipynb) once after review. It checks file hashes, IDs and labels, then scores the frozen Week 4 B intent head. It saves only aggregate metrics and hashes. Never use these texts, labels or scores for model selection, threshold changes or training.
