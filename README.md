# AI-text detection in Azerbaijani with and without its special letters

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25612244.svg)](https://doi.org/10.5281/zenodo.25612244)

Code, scores and machine-written texts for the paper *AI-Text Detection in Azerbaijani With and Without Its Special Letters* (Nihat Garibli, Baku State University; manuscript, 2026).

Azerbaijani is often typed without ə ı ş ç ğ ö ü. The study measures what this does to detectors of machine-written text: how often they flag people, how much machine text they miss, and which repairs help.

## Contents

| Path | Contents |
|---|---|
| `data/scores/*.parquet` | Scores of every detector for every passage and spelling: `main` (ten detectors, the fold-all detectors, the surface baseline), `main_first_run` (first training run), `gemma`, `mixed`, `informal`, `surprise` (observed and expected surprise per token) |
| `data/machine/passages.parquet` | 2,879 machine passages of 100 words by five models, with the letters restored in a second column |
| `data/machine/informal.parquet` | 600 machine-written advertisements, comments and posts |
| `data/human/wikipedia.parquet` | The 400 human passages from the Azerbaijani Wikipedia |
| `data/human/records_web_matched.csv` | FineWeb2 record, address, crawl date and SHA-256 digest of 1,972 of the 1,977 web and matched passages, without scores; five profile or login pages are left out |
| `data/human/passages_anonymous.parquet`, `mixed_anonymous.parquet` | Group, split and site label of the human passages under the random numbers used in the scores |
| `notes/analysis_plan.md` | Analysis plan with the dated list of changes |
| `results/` | Summaries behind the tables of the paper |
| `src/` | All code, including the prompts (`src/generate_api.py`, `src/informal.py`) |
| `data/SOURCES.md` | Models, revisions and licences |

## What is not here, and why

- **Texts of web pages.** They belong to their authors. `src/rebuild_human.py` cuts the web and matched passages again from FineWeb2 and checks each against its digest.
- **A link between scores and people.** Many passages were written by private people in advertisements and forums. All human passages except those from Wikipedia therefore have random numbers and random site labels in the score files, and nothing connects these to the list of records. Natural and mixed passages are not listed at all. Researchers can ask the author for their records. Somebody who has the corpus and the detectors can still compute such scores; please do not publish them for identifiable writers.
- **Names of people in machine passages.** The topic of a passage was a sentence from a real page, and the models then made things up. Names of people of the last hundred years, private or public, are replaced by `[NAME]` in 435 passages (column `names_masked`), whether they came from the topic or from the model. Historical, religious and fictional names stay, and so do those in the names of streets, institutions and brands. The names were marked by an AI assistant with the help of a script, and some may have been missed. An office, a date or, for topics from Wikipedia, the article can still show who is meant. All scores were computed on the unchanged texts.

> **The machine passages are fabricated.** They contain false statements, also about real institutions and events, and about people who may be recognized without their names. Do not use them as a source of facts.

## Columns

Scores: `cls` (human, machine), `part` (calibration, test, plain, informal), `group` (web, matched, wiki, natural, mixed; for machine text the group of the topic, or the genre), `id` (passage, or topic of a machine passage), `host` (random site label; `ads_…` marks sites for classified advertisements), `model`, `style` (prompt), `spelling` (standard, folded, restored, typed; `schwa`: only ə replaced), then `score|<run>` and, except for natural and mixed passages, `tokens|<run>`. Higher scores mean more machine-like. The final number in the name of a trained detector is its seed.

`kind` of natural test passages: A advertisement, B forum message, comment or personal note, C story, joke, verse or saying, D news or politics, E religious text, F explanatory text. These codes were given once by an AI assistant and not checked by a second coder.

## Reproducing the results

Python 3.14 with `requirements.txt`. The analyses need no GPU and take a few minutes:

```sh
python src/unpack_data.py             # writes the files that the scripts below read
python src/analyze.py                 # results/main_summary.json
python src/report.py                  # results/main_tables.md
python src/review_analyses.py
python src/second_review.py
python src/gemma.py analyze
python src/mixed.py analyze
python src/informal.py analyze
```

In our test these gave every estimate of the paper exactly. The ends of the bootstrap intervals differ slightly, by less than 0.2 points in the median and by more for very small groups, because the random site labels put the sites in another order. The files in `results/` are those of the paper; the scripts overwrite them.

`src/paper_results.py` sets the tables of the manuscript. It also needs the texts of all human passages and does not run from this release alone.

New scores need a GPU with 8 GB:

- `src/run_main.sh`, `run_train.sh`, `run_gemma.sh`, `run_mixed.sh` and `run_informal.sh` hold the order of the steps. They score human passages only where a text is present.
- Restoration expects the ByT5 model in `checkpoints/byt5-wiki-15k`: `hf download nihatgaribli/byt5-small-azerbaijani-diacritics --local-dir checkpoints/byt5-wiki-15k` (1.2 GB). Its training code is at <https://github.com/nihatgaribli/ascii-folded-azerbaijani>.
- The human passages were selected by `src/human_filter.py`, `human_folded.py`, `human_passages.py` and `mixed.py`. One input of the selection, the pilot passages used to drop near copies, is not included, so a new run can choose slightly different passages.
- `src/pilot_*.py` and `probe_folding.py` belong to the pilot, whose data are not included.
- The hosted models were called through Kaggle's Model Proxy on 23 and 24 December 2026 and may no longer answer in the same way.

## Licences

- Code: MIT (`LICENSE`).
- Scores, summaries, record list and anonymous passage lists: CC BY 4.0.
- `data/human/wikipedia.parquet`: text from Wikipedia, CC BY-SA; the address of each article is in the file.
- Machine passages: **no open licence.** The author claims no rights in them, but the terms of the model providers limit their use, above all for training models. They are meant for checking our results and evaluating detectors. See `data/SOURCES.md` before any other use.

## Citation

See `CITATION.cff`. The version used in the paper is 1.0.0, <https://doi.org/10.5281/zenodo.25612245>.
