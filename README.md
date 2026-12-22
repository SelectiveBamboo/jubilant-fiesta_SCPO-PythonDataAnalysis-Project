# README for Python project

Sorry for the delay, I was waiting for the end of my sociology project, then got lost. I hope you will enjoy reading this as much as I did doing it.

**Research question.** Does the image of the user that the marketing of digital self-control tools (DSCTs: apps that block, limit or delay access to other apps/digital use) promotes differ from students' own perception?

This question comes from a research project in the sociology of digital technology course, on the "ideal digital user" that these tools promote and on students' actual practices. Much of the reading and fieldwork was done there first (literature, app inventory, five interviews), which is why this project is built the way it is: the marketing of 23 DSCT apps is compared with ten other subscription apps and with the five interviews.

Repository: https://github.com/SelectiveBamboo/jubilant-fiesta_SCPO-PythonDataAnalysis-Project

## What to read

- **`report.pdf`** presents the results: question, data, method, three findings, limitations and policy takeaway.
- **The notebooks** show how each result is obtained. Each step is commented, so that you can follow what is done and why. Some steps were built iteratively and bears still some legacy.
- **`video.mp4`** walks through the question, the data, the method and the key figures in three minutes.

## The steps, in reading order

| Notebook | What it does |
|---|---|
| `01-CollectData` | Collects store listings (Google Play, App Store), landing pages and FAQs of the 23 DSCT apps and of the 10 reference apps. It also stores statistics. |
| `02-CleaningData` | Technical cleaning of listings, web pages and interviews, with before/after tables. |
| `03-Vectorisation` | Sentences, duplicates, language, legal text, lemmas, and the two TF-IDF matrices. |
| `04-Embeddings` | Encodes every sentence with the multilingual model BAAI/bge-m3. |
| `05-Exploration` | Common vocabulary, distinctive terms per app, NMF themes, keyness, concordances and collocations. |
| `06-Comparison` | Places marketing and interview sentences on the same registers; ranks, placebo (robustness check) and silences. |
| `08-InterviewThemes` | NMF themes of the interviews (as exploratory solution). |

There is no notebook 07: without it being much relevant I decided to remove it last minute.

## Run it

Python 3.14. From the project root, for a Unix OS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
for nb in 01 02 03 04 05 06 08; do
  jupyter nbconvert --to notebook --execute --inplace notebooks/${nb}-*.ipynb
done
```

Running the notebooks in this order means from 01 to 04 building the data the others read. After that 05, 06 and 08 are independent of each other. They run from scratch as they are:

- **Raw pages** were collected once (December 2026) and are versioned in `data/raw/`, with a manifest of every request. Notebook 01 reads them from disk and only fetches a page that is missing, so the results do not change between runs.
- **Models** are downloaded automatically: the spaCy models by `requirements.txt`, and BAAI/bge-m3 (about 2.3 GB) on the first run of notebook 04, which is the slowest step on a CPU.
- **Embeddings and TF-IDF matrices** are not versioned; they are recomputed by notebooks 03 and 04, then cached.
- **Interviews** are versioned as pseudonymised copies (`data/raw/interviews_pseudo/`). The original transcripts are personal data and stay local; `src/pseudonymise.py` is not needed to run the notebooks but shows how that was done.

All parameters (thresholds, seeds, register seed words, theme names) are in `config/`. 

I decided to use decorators throughout (cache, polite pause, retries, request manifest, timer, figure saving) are in `src/utils_decorators.py`. They are pretty self-explanatory and just for the sake of beauty of code and readability.

## Outputs

- `outputs/figures/` and `outputs/tables/`: every figure and table produced by the notebooks. All the numbers in the report come from them.
- `outputs/reports/`: themes with their example sentences, written for reading.

## Git

I kept the number of commits low, committing at the end of each stage rather than at every change. Since I worked alone, other branches did not seem necessary, everything is on `main`.
The dependabot PR is no concern. 

## Licence

GPL-3.0, see `LICENSE`.