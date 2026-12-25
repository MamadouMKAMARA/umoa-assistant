# UMOA Regulatory Assistant

A local, open-source assistant that answers questions on West African banking regulation (UMOA: BCEAO, Banking Commission, UEMOA) and cites the exact article it relies on. It is designed to refuse rather than guess, but it can still be wrong or refuse when it should not.

I built it alone, as a portfolio project, with a coding assistant; the design choices and their reasons are in [docs/decisions.md](docs/decisions.md), which opens with the 10 that matter most. The project documentation is in French, the language of the regulation.

> **Work in progress, not yet reviewed in depth.** The answers were graded by an AI agent. I have read some of them, but not systematically. The regulation scores come from questions that were also used for tuning, so they say nothing about new questions. What comes next is in the [Roadmap](#roadmap).

## What it does today

| Part | What it does | Measured so far |
| --- | --- | --- |
| Regulation | Answers from 6 texts, cites the article, says if a text is repealed, refuses otherwise | 17 correct answers out of 28 with `qwen2.5:14b`, graded by an AI agent on tuning questions |
| Statistics | Turns a French question into a checked, read-only SQL query on 19 public BCEAO tables; refuses any word it does not understand | First pass on 34 new questions, without a language model: 12 exact, 5 wrong, 17 wrongly refused. Fixed since, not measured again |
| Routing | Written rules send the question to the texts, the figures or both | No valid measure: the control questions were used to fix the rules |
| Interface | One local page, `python -m src.app` | Not measured |

The architecture, with what is used, rejected after a test, or only planned: [docs/specification.md](docs/specification.md), section 5.

## The problem

Compliance officers in UMOA banks work from a layered body of texts: a uniform law, decisions of the UMOA Council of Ministers, then BCEAO instructions that detail each obligation, some of them repealed and replaced. A useful answer must name the article, say whether the text is still in force, and never invent a rule. A generic chatbot does none of this reliably.

The first corpus is anti-money-laundering and counter-terrorist-financing regulation (AML/CFT): 6 texts listed in [corpus/inventaire.csv](corpus/inventaire.csv), the uniform law, two decisions on thresholds and three instructions, one of which is repealed and kept on purpose to test version questions.

## Approach

Each step was added only if an evaluation showed it helped (rule set in [docs/decisions.md](docs/decisions.md), D-005).

1. **Extraction.** Text pages are read with PyMuPDF; scanned pages go through Tesseract OCR (French).
2. **Structure-aware chunking.** Texts are split by *disposition*: one chunk per article, per definition of the definitions article, per annex and for the preamble. Every chunk carries its metadata (text, article or defined term, pages, whether it can be cited), so an answer can cite `LBC-01, art. 2` rather than a page.
3. **Cleaning.** Page numbers and repeated letterheads are removed before chunking.
4. **Dense retrieval.** `bge-m3` embeddings, served locally by Ollama.
5. **Text registry read at query time.** Whether a text is in force or repealed comes from the inventory when the question is asked, not from a value frozen in the index.
6. **Answer envelope.** A local LLM (`qwen2.5:3b` through Ollama) writes the answer with `[n]` markers. Each marker is checked against the passages actually retrieved; an answer with no valid citation is refused. A JSON output format, optionally enforced by constrained decoding, is also available (`--format`), as is the choice of model (`--model`).

The default setup runs on a laptop (Apple M1, 8 GB); the 14B model runs on a GPU node. No external API is used to answer questions.

## Results so far

### Retrieval

Evaluation set: [eval/questions.csv](eval/questions.csv), 30 questions written from the texts, 28 of which have expected articles (the other 2 are out of scope and should be refused). Metrics: recall@10 is the share of expected articles found in the top 10; MRR (mean reciprocal rank) rewards finding the first right article near the top.

Before each of the first five runs below I wrote down a prediction, then compared: see the notes in each run folder. The last two retrieval runs, and the answer and latency runs, were launched without one.

| Run | Change | recall@10 | MRR | Decision |
| --- | --- | --- | --- | --- |
| [baseline-naive](experiments/baseline-naive/metrics.json) | fixed-size chunks | 0.786 | 0.603 | starting point |
| [dispositions](experiments/dispositions/metrics.json) | structure-aware chunking | 0.807 | 0.678 | accepted |
| [nettoyage](experiments/nettoyage/metrics.json) | page cleaning | 0.807 | 0.684 | accepted, current reference |
| [hybride](experiments/hybride/metrics.json) | dense + BM25, rank fusion | 0.839 | 0.677 | rejected |
| [reranker](experiments/reranker/metrics.json) | cross-encoder on the top 50 | 0.824 | 0.748 | rejected |
| [citable](experiments/citable/metrics.json) | preambles removed from the results | 0.807 | 0.684 | rejected, no change |
| [vocabulaire](experiments/vocabulaire/metrics.json) | everyday words mapped to legal terms | 0.854 | 0.734 | not adopted: gain not established |

The gain from `baseline-naive` to `nettoyage` is **not statistically established** on 28 questions: recall@10 +0.021, 95% interval [0.000, 0.054]; MRR +0.080, [-0.014, 0.176] (paired bootstrap, 10,000 resamples, plus an exact sign test; D-037 and D-043). A larger test set is the way to settle it.

Two runs that look better were rejected, because the acceptance rule was fixed before measuring:

- **Hybrid search** raised recall@10 but lowered MRR below the reference, and multi-text questions dropped (D-018).
- **The reranker** gave the best MRR, but recall@10 on *version* questions (which text is in force) fell from 0.90 to 0.70. Citing a repealed text is the worst error a regulatory assistant can make, so the reference stays (D-019). The next step is to keep non-citable passages, such as preambles, out of retrieval, then judge the reranker again.

### Answers

Four variants ran through the full chain on the same 30 questions, the same GPU (RTX 3090) and the same commit: the current prompt with `[n]` markers, a JSON prompt, constrained decoding (the engine only allows output that fits the JSON schema), and a larger open model.

| Variant | Wrongly refused, of 28 answerable | 95% interval | Valid citations | Exact citations | Repealed text cited without saying so |
| --- | --- | --- | --- | --- | --- |
| A. `qwen2.5:3b`, markers | 11 | 24% to 58% | 29/29 | 14/18 | 0 |
| B. `qwen2.5:3b`, JSON prompt | 3 | 4% to 27% | 46/49 | 22/39 | **3** |
| C. `qwen2.5:3b`, constrained decoding | 2 | 2% to 23% | 48/54 | 23/42 | **4** |
| D. `qwen2.5:14b`, markers | 2 | 2% to 23% | 42/43 | 22/32 | 0 |

*Valid*: the citation points to a passage that was really retrieved and can be cited. *Exact*: it points to an article the question expects. Neither means that the passage supports the sentence. All four variants refused both out-of-scope questions.

All three drops against A are statistically established (paired bootstrap and exact sign test, p = 0.008, 0.004 and 0.012). **But fewer refusals is not the same as better answers.** Reading the answers that B and C gained, 5 of 8 and 5 of 9 are wrong or beside the point: the small model copies a nearby passage, and twice gives a rule from a repealed text as if it were in force. The larger model gets those two questions right. This is a first reading done with the coding assistant, still to be confirmed question by question, not a measured score; an LLM judge checked against human labels is the planned way to measure it.

So a refusal count alone would have picked the wrong variant. Detail and limits: [experiments/reponse-3b-cluster/notes.md](experiments/reponse-3b-cluster/notes.md).

On the laptop, an earlier run of variant A wrongly refused 10 of 28, with a median generation time of 21 s ([reponse](experiments/reponse/notes.md)). Runs made on different hardware are not compared (D-020).

Each run folder holds its configuration, metrics and notes; the format is described in [experiments/README.md](experiments/README.md).

## Limits

- 30 questions and 6 texts: the scores above move by about 0.04 when a single question changes. They show direction, not precision.
- With the 3B model that fits the laptop, more than one answerable question in three is refused. The 14B model needs a GPU. Either way this is a demonstrator, not a tool for compliance work.
- Whether each cited passage supports the sentence is not measured. Correctness was only read by an AI agent. An answer is kept as soon as one of its sentences has a valid citation; the others are flagged, not removed.
- The refusal threshold on the retrieval score does not work: the two out-of-scope questions score higher than one answerable question, so no threshold separates them. They are refused by the model's own abstention.
- The 30 questions were used both to tune and to measure. A separate test set of 60 questions is planned ([D-024](docs/decisions.md)).
- The PDFs are not in this repository: they are downloaded by hand from the issuers' websites (see Reproduction).

## Roadmap

I chose to publish before an in-depth review. In order:

1. **Review the answers in depth.** Grade the 30 answers of the 14B model myself and publish how often I agree with the AI agent.
2. **Build the question-and-answer set.** From 30 questions, all used for tuning, to 90, with 60 new ones frozen before any measurement. They stay unpublished until step 4.
3. **Improve accuracy.** Too often, an article needed for the answer is missing from the 5 passages given to the model. Tuning uses the first 30 questions only.
4. **Measure once** on the 60 new questions, old version against new, and publish the result either way.
5. **Get an outside audit** from someone in law or compliance, on at least 20 questions.
6. **Measure the statistics and routing modules** on new questions.
7. **Redesign the interface** and record a short demo.

**Long term: ECOWAS texts.** The same topic can be covered by ECOWAS, UEMOA and BCEAO texts; the assistant will have to cite each one and say which applies. This starts only once accuracy is measured on the current texts.

Detail and exit criteria: [docs/roadmap.md](docs/roadmap.md), in French.

## Reproduction

Requirements: Python 3.13+, Tesseract 5 with the French model (`fra`), Ollama.

    python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
    ollama pull bge-m3 && ollama pull qwen2.5:3b

Download each PDF from the `url` column of `corpus/inventaire.csv` and save it in `corpus/raw/reglementation/` under the name given in the `fichier` column. Then, from the repository root with `.venv/bin/python`:

    python -m src.ingest.extract                                          # text and OCR, page by page
    python -m src.retrieval.index build --chunking dispositions --cleaning
    python -m src.eval.run --dense my-run --hypothesis "<your prediction>" --index-dir indexes/bge-m3-dispositions-nettoyage --rerun-of nettoyage
    python -m src.generation.answer "Un client verse 20 millions de FCFA en espèces dans une banque. La banque doit-elle déclarer cette opération à la CENTIF ?"

The statistics module needs no language model. It downloads the tables from the BCEAO website, then opens the local page:

    python -m src.stats.download && python -m src.stats.download --lot 2 && python -m src.stats.load
    python -m src.app --no-llm --open

The answer run is reproduced with `python -m src.eval.answers my-answer-run --calibrate --hypothesis "<your prediction>"`.

`--rerun-of nettoyage` warns if your configuration differs from the reference run. A run refuses to start without `--hypothesis`.

## Tests

    python -m pytest                                   # full suite: needs the corpus, Ollama and the reranker
    python scripts/check.py                            # what CI runs: linter, then tests without ollama and reranker

CI (GitHub Actions, CPU, Python 3.13) runs the unit tests. On my machine, without the corpus, 1,509 tests pass and 310 skip themselves because they read the BCEAO texts or their extracted pages; 11 tests are marked `ollama` or `reranker` and need a local Ollama server or the cross-encoder model. With the corpus in place, all 1,819 non-marked tests pass.

## License

No license has been chosen for this code yet: you can read it here, but please ask me before reusing it. It depends on PyMuPDF, which is not included in this repository: it is installed by `pip` and distributed under the AGPL-3.0 (or a commercial license). If you redistribute this project together with PyMuPDF, or offer it as a network service, you must comply with PyMuPDF's license or replace that dependency.

The regulatory texts belong to their issuers (BCEAO, UMOA Council of Ministers); they are not reproduced here, only referenced by their public URL. The statistics come from the BCEAO's public EDEN database; `corpus/stats/reserves.csv` lists the source values this project leaves out, with the reason for each. The interface uses the PT Sans, PT Sans Narrow and PT Serif fonts (ParaType).
