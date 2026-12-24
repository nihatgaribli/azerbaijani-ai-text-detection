# Analysis plan

Written 2026-12-23, before any detector was run on the calibration or test passages. Changes after that date are listed at the end with the reason.

## Data
- Human: `data/human/passages.parquet`. Thresholds from the calibration split only; every reported number from the test split.
- Machine, test: 300 topics (100 each from web, matched and wiki test passages) by five models. Half of the topics ask for a text on the topic,
  half for a continuation of the opening. Machine, plain: natural test topics, asking the model to write without the letters.
- Machine, train: one passage for each web and matched training topic, from three models only (Gemini 3.1 Flash-Lite, GPT-5.4-nano, gpt-oss-120b).
  Claude Sonnet 5 and Gemini 3 Flash are never seen in training.
- Every passage is 100 words, scored as written and folded by rule.

## Detectors
- Zero-shot: Fast-DetectGPT with Qwen3-1.7B-Base, mGPT-1.3B-azerbaijan and Llama-3.2-3B; Binoculars with the Qwen3-1.7B pair.
- Public, English-trained, first 70 words: fakespot RoBERTa, ChatGPT-detector RoBERTa; also at their own cut-off.
- Trained here: XLM-R base and mDeBERTa-v3-base, three seeds, fixed number of epochs, no choice made on test data.
- Baselines: logistic regression on surface features.

## Main measures
1. False positives: share of human test passages above the threshold, by group (web, matched, wiki, natural).
2. Machine text caught, by generator.
Threshold: the 95th percentile of the calibration passages in standard spelling (web and matched). Also 99th. Both measured for standard, folded, and
restored spelling. AUROC is secondary.

## Main comparisons
- Q2: folded minus standard, on the same passages, for both measures.
- Q3: false positives on natural passages against rule-folded passages of the matched group (same sites).
- Q4: caught share on folded machine text with (a) a threshold from folded calibration passages, (b) letters restored first (P-016 ByT5), (c) a
  detector trained on standard and folded copies. A fix counts as working only if false positives on natural passages stay at or under 10%.

## Intervals
Bootstrap, 2,000 draws: calibration sites, test sites (human) and topics (machine) are re-drawn, so the threshold's uncertainty is included.
For trained detectors the mean over seeds is reported with the range.

## Known limits, fixed in advance
- The restorer was trained on Wikipedia, so the wiki group is reported separately for restoration.
- Genre differs between natural and web passages; form (digits, quotes, commas) separates the classes by itself.
- The manual check is not finished; passages it rejects will be removed and everything re-run.

## Changes after 2026-12-23

Written 2026-12-24, before any main result was looked at.
1. Fifteen natural passages are left out (`data/human/excluded.json`): the manual check rejected two (other language), and reading for the same
   defects found thirteen more (ten with lost letters, three from scanned books). What was read: the first passage of each of the 366 websites and
   the 45 passages of the whole set with most vowelless words. Four are test, six calibration, five training passages; natural passages are used
   neither for thresholds nor for training, so nothing is trained again. No machine passage was made on these topics.
2. Models did not always obey "write without the letters". Plain machine passages are reported together, as planned, and also for the
   subset with at most 1% of ə ı ş ç ğ ö ü among their letters.
3. The manual check also gives the share of passages one native speaker (the author) calls machine-written. This was not in the plan. It is one
   reader who knew the purpose of the study, so it is reported as a description, not as human performance in general.
4. Some machine passages are missing because the free daily quota ended: most "plain" ones of Claude Sonnet 5 and Gemini 3 Flash.
   Update, later on 2026-12-24: 178 more were made, all results were computed again. 26 of 2,905 are still missing: 24 plain ones of Claude (11 without a
   usable reply after repeated tries, 13 not completed because the quota ended), one Claude test and one gpt-oss-120b training passage without a usable reply.
5. Added after the interim results of seven detectors had been seen: the reader finished the last three rows of the check sheet and rejected one more
   test passage (2332, "letters lost"). It is left out because the plan says that rejected passages are removed. The passage in fact uses "$" for "ş",
   a way people really typed; other passages of this kind stay in. Results are also given with 2332 kept.
6. Exploratory, added after the results: how many of the machine texts missed by the surface baseline the other detectors catch.
7. The detectors were trained a second time on 2026-12-24 with the same data, settings and seeds, because the first weights had not been kept and new
   passages must be scored. Batches are now computed in parts of 4 texts (same batch size), so the runs are not identical. Decided before the
   missing passages were made: the second run is the one reported, whatever it shows, and the first (`results/main_first_run/`) is reported as a
   replication. They agree except in one place: with a threshold from folded text, mDeBERTa trained on standard text flags 10.7% of natural passages in
   the first run and 8.0% in the second (single trainings: 0.6 to 24.3%). Whether this repair passes the 10% rule for mDeBERTa is therefore not
   settled by our data, and the paper must say so. For the same reason the difference between natural and rule-folded passages for this detector is
   6.4 points [2.2, 11.1] in the first run and 3.5 [-0.4, 8.1] in the second.
8. Three gpt-oss-120b passages failed for another reason than the quota: one refusal and two replies without sentence punctuation. Two of
   them succeeded when asked again.
9. Exploratory, added after the results for the discussion: natural passages with and without habits that folding does not imitate (sh, ch, gh, or w
   at least twice), flagged at the threshold from folded text (`habits` in `src/paper_results.py`).
10. Noticed after the results and left in, because removing passages now would be a choice made with the results in view: natural test passages 1809
   and 825 (pages assembled automatically from search words) and 540 (starts with four English sentences). Three of 345, so at most 0.9 points.
11. A fourth repair, added on 2026-12-24 after all results had been seen, because the full reading of Alshammari and Elleithy (2024) suggested it:
   every text is folded before detection and the detector is trained on folded text alone. It needs no restorer. Written before the first training:
   the same two models, seeds, texts, settings and number of updates as the standard detectors (six epochs); every scored text is folded first, also
   standard passages, restored ones and typed ones with a few special letters left, so all spellings give the same score and there is one threshold.
   Measures: machine test passages caught, human passages flagged by group, plain machine passages. It counts as working under the same rule as the
   others (at most 10% of natural passages flagged) and is compared with restoration and with training on both spellings. All three seeds are
   reported whatever they show, and the paper marks the test as added later.
12. Post hoc, added on 2026-12-24 after a simulated review of the first full draft (`reviews/round1/decision.md`), with all results known; code
   `src/review_analyses.py`, output `results/review_analyses.json`, 2,000 draws:
   (a) a threshold (95th percentile) set on the 123 natural calibration passages (57 sites), which no other analysis uses;
   (b) natural against folded matched passages within the 18 test sites that have both, and for classified ads (`ADS` in `src/human_passages.py`) and
   other sites apart, with sites drawn jointly for the two groups;
   (c) intervals that also re-draw the trainings, the same at level 0.05/10 for ten comparisons, and both training runs together (human text only).
   Reported whatever they show. Result of (a): both standard detectors flag about 4% of natural passages in both runs; mDeBERTa keeps 94.6% (first run
   90.1%) of machine text, XLM-R 12.7%. The earlier sentence "a new threshold is not dependable" holds for thresholds from rule-folded text only.
13. Mixed spelling, added on 2026-12-24 after a reviewer asked for it. Written after the passages were built and 14 of them read, before any of them was
   scored (`src/mixed.py`). People: one 100-word passage per document with 1 to 5% special letters, same filters and rules as natural text, test-split sites
   only, at most 10 per site, 1 to 12% special letters in the passage itself: 314 passages from 142 sites. Reading showed two kinds: one writer who
   keeps some letters, and standard and letterless text side by side on one page. The rule for telling them apart is fixed now: passages without any ə
   (76) against the rest (238). Machine: the 1,499 test passages with only ə replaced by e, a rule-made stand-in for the first kind. Measures: share
   flagged and share caught at the standard threshold, for all ten detectors as typed, and for people's passages after folding and after folding plus
   restoration; the two detectors that fold every text as well. Intervals re-draw sites, topics and the threshold. Reported whatever it shows.
14. Mechanism of the zero-shot scores, added on 2026-12-24 after the review and written before it was run (`src/surprise.py`): observed surprise (mean -log p)
   and expected surprise (entropy) per token, for standard and folded test passages, with the Llama, Qwen3 and mGPT scoring models. The explanation in
   the paper predicts that folding raises observed surprise more than expected surprise, and more so for machine text.
   Results of 13 and 14 (2026-12-24). 13: `results/main.md`, section "Mixed spelling"; replacing only ə hides nearly as much from the zero-shot scores as
   full folding and lowers XLM-R (standard) to 53.8%. 14: observed minus expected surprise rises by 0.27 (human) and 0.42 (machine) with Llama, 0.20 and
   0.31 with Qwen3, 0.50 and 0.50 with mGPT. The first part of the prediction holds for all three models, the second for two of them.
15. Informal machine text, added on 2026-12-24 after a reviewer asked for it (S3) and the author agreed; written before any such text was generated or
   scored, with all other results known (`src/informal.py`).
   Question: do the main result and the repairs hold for machine-written advertisements and comments, not only for prose in the style of news?
   Texts: 80 everyday subjects written for this purpose (40 for classified ads; 40 for comments under news, products and videos, forum messages and
   posts), so that no text of a real person is sent to a provider. The same five models, default settings, through the author's own Kaggle quota.
   (a) *informal*: all 80 subjects, colloquial, with all letters of the alphabet; scored as written, folded by rule and restored (paired).
   (b) *informal, plain*: subjects 1-20 of each genre, with the request of the main study to leave the letters out; scored as written and restored.
   Prompts ask for at least 180 words, no telephone numbers, links, names, emoji or hashtags. Same cleaning, first 100 words, same rejection of
   contact details as for people's text; up to three tries. The rule that drops an opening line without a final punctuation mark is replaced (only a
   heading of under ten words is dropped), because informal text often has no punctuation. Spelling is not a reason to ask again: (a) counts only
   passages with at least 12% special letters, (b) only those with at most 1%, and the numbers left out are reported.
   Measures: share caught at the thresholds of the main study (5% level): standard, from folded text, from natural text; after restoration; detectors
   trained on both spellings and on folded text at the standard threshold; also by genre. AUROC against natural test passages of the same kind (ads
   against ads, posts against the others). All ten detectors, the two that fold every text, and the surface baseline. Intervals re-draw subjects,
   calibration sites and, for people, test sites (2,000 draws). Nothing is trained on these texts. Reported whatever it shows.
   Cost limit: $9 of one day's free quota. If the quota ends early, the missing passages are reported.
16. Larger scoring model, added on 2026-12-24 after a reviewer asked for it (S2) and the author agreed to the download; written before any score of these
   models on our texts was computed (`src/gemma.py`).
   Question: are the weak zero-shot results due to the small scoring models? On Kazakh, Binoculars caught 50.3% of machine text with Gemma-4-E2B and 1.3%
   with Qwen3-4B (at 1% false accusations).
   Models: google/gemma-4-E2B as observer and google/gemma-4-E2B-it as performer, the pair of the Kazakh study, in bfloat16 without quantization. The two do
   not fit into 8 GB together, so they run one after the other; the hidden states of the first are kept on disk.
   Scores: Binoculars with the pair, and Fast-DetectGPT with gemma-4-E2B alone, on all texts of the main study (same keys, calibration, thresholds at the 5%
   and 1% level, intervals, spellings).
   Start token: Gemma models are trained with one and are said to need it, while our other scores were computed without. Main result here: with the start
   token. Also reported: without. If the share of standard machine text caught differs by more than 5 points between the two, the same check is made for Llama.
   The two scores are reported beside the ten detectors and not counted among them, since they were chosen after the results. Reported whatever it shows.
   Results (2026-12-24, `results/gemma_summary.json`), machine text caught at the 5% level, standard / folded / restored: Binoculars with Gemma 70.7 / 2.8 / 68.1 with the
   start token, 6.1 / 0.1 / 6.3 without; Fast-DetectGPT with Gemma 22.8 / 6.7 / 19.6 and 1.7 / 0.1 / 1.9. The difference exceeds 5 points, so Llama was run with its start
   token too: 37.6 / 0.0 / 33.1, against 35.2 / 0.1 / 32.0 without. The weak zero-shot results in standard spelling are thus due to the scoring models; the loss by folding is not.
17. Binoculars with the Gemma-4-E2B pair and start token on the informal passages of item 15, added on 2026-12-24 after the results of 15 and 16 were known and before
   this score was computed on them. Reason: it is the best zero-shot score. Same measures as item 15.
   Results of 15 and 17 (2026-12-24, `results/informal.json`): all 600 passages were made; all 400 of part (a) count, and 158 of 200 of part (b) (GPT-5.4-nano 10 of 40).
   The detectors we trained catch 48.5 to 72.9% in standard spelling (main test set: 94.8 to 97.9%). The repairs return to these rates and not higher. Binoculars with
   Gemma: 85.5% standard, 15.5% folded, 81.5% restored. Details in `results/main.md`.
18. Re-analyses after the second simulated review, 2026-12-24 (`src/second_review.py`, `src/natural_genre.py`). All post hoc, no new scores: informal machine text at
   thresholds from natural text (as typed, and after restoration as a proxy for informal standard text by people) and at the 99th percentile; the same subjects and models with
   and without the letters; ties at the threshold; token counts; digraphs in machine text; Fakespot on wiki against matched passages; the interval for ten comparisons
   from 20,000 draws; rough genres of the natural test passages, coded once by the AI assistant. Results: `results/second_review.json`, `results/main.md`.
