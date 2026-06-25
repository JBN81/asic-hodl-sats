# What Is What: mapping the original dissertation scripts to this repo

The original analysis lived in one flat folder:

```
/Volumes/TDAS_RAID 6/Bitcoin_Data/2022CompleteFiles/CompleteFiles22/Analysis/
```

It contained ~100 loose Python scripts at the top level (plus thousands more
inside virtual-environment subfolders), with many dated iterations, duplicates,
abandoned experiments, and `Not Working …` files — no README, no ordering, no
obvious "final" version. This document reconstructs the **actual pipeline** from
those scripts and shows where each piece now lives in this clean repo.

It serves two purposes: (1) it answers "what did I actually end up using?", and
(2) it documents that the clean repo is a faithful reconstruction, not a
generic template.

> **Legend** — *Canonical* = the script that best represents the final logic
> (what this repo is modelled on). *Iterations/dupes* = earlier or alternate
> versions of the same step.

---

## Stage 1 — Build the corpus  →  `src/newlang/build_dataframe.py`

| Original script(s) | Role |
|---|---|
| `UncleanedDFCreation.py` *(canonical)* | Load `BitcoinTalkOnlySept22.csv`, parse dates, slice. |
| `UnceleanedDFCreation.py` | Misspelled duplicate of the above. |
| `TextMappingRawBTCTalk.py` | Confirms the raw schema: `date, text, title, source`; filters `source == 'bitcoin talk forum'`; joins `title`+`text`; lowercases. |

## Stage 2 — Word mapping  →  `src/newlang/word_mapping.py`

| Original script(s) | Role |
|---|---|
| `TextMappingRawBTCTalk.py` *(canonical)* | The full variant→canonical dictionary (`altcoin`, `coldwallet`, `satoshi`←`sats`, …), applied with `multiprocessing.Pool`. Its mapping table is reproduced in `config/word_mappings.yaml`. |
| `OptimizedTextMappingYAKE.py`, `TextMappingRAKE.py` | Method-specific re-runs of the same mapping. |
| `AdditionalWordMappingforTimelineOct11.py`, `WordMapping1stAppearOct11.py` | Extra mapping used for the first-appearance timeline. |

## Stage 3 — Stopwords  →  `src/newlang/stopwords.py`

| Original script(s) | Role |
|---|---|
| `RegExRemovePunctCreateStoplistStep1Aug23.py` *(canonical)* | RegEx patterns that harvest forum artefacts (month names, `meritedby`, merit scores `(\d+)`, ranks: newbie/member/sr. member/hero member/legendary/founder, URLs) into the stoplist; parallelised over 10 cores. |
| `RegExRemovePunctCreateStoplistStep2Aug23.py`, `RegExRemovePunctCreateStopList.py` | Continuation / earlier version of stoplist construction. |
| `FinalStopwords.py`, `FinalStopwordsForSN.py`, `FinalStopwordsForSNstep1/2*.py`, `FinalStopwordsIDK.py`, `Sep7AdditionalStopCreation.py` | Iterations assembling the 375k-token list. |
| `Not Working FinalStopwordsForSNstep1/2_Sep6.py` | Abandoned attempts (kept, non-functional). |

## Stage 4 — Preprocess / remove stopwords  →  `src/newlang/preprocess.py`

| Original script(s) | Role |
|---|---|
| `NLTKStopRemoval.py` *(canonical)* | Removes NLTK stopwords to produce `processed_text` (uses Dask for the large file). |
| `RemoveStop.py`, `RemoveGenSimStop.py`, `StopRemovalSep6/7/13/14*.py`, `Stopwords_Removal_Aug26.py` | Dated iterations of stopword removal. |
| `TMCleaning.py`, `TMCleaningApr2.py`, `CleanDFforTM.py` | Text cleaning for the topic-modeling/main branch. |

## Stage 5 — Event windows  →  `src/newlang/events.py`

| Original script(s) | Role |
|---|---|
| `NewEventDataframeCreation.py` *(canonical)* | Defines the 20 event dates (`ten1event1` … `ten4event4`) and writes 6-month pre/post slices with `relativedelta`. Reproduced in `config/events.yaml`. |
| `EventDFCreationYAKE.py`, `TRDataframeCreation.py`, `RAKE_DFCreation.py` | Same windowing prepared for the YAKE / TextRank / RAKE branches. |

## Stage 6 — Keyword extraction  →  `src/newlang/keywords.py`

**Frequency**

| Original script(s) | Role |
|---|---|
| `Frequency_Keywords.py` *(canonical)* | Cleans URLs + `bitcoin` tokens, counts tokens, keeps top-25 per window across 10 cores. |
| `FrequencyCounts.py`, `FrequencyAnalysisSep20.py`, `Freq2.py` | Iterations. |

**TF-IDF**

| Original script(s) | Role |
|---|---|
| `BTCTalkTFIDF-LinearSep13.py` *(canonical)* | `TfidfVectorizer` fit on the whole corpus, each window summed and top-25 kept. |
| `BTCTalkTFIDF-Linear.py`, `BTCTalkTFIDF-Jul5.py`, `BTCTalkTFIDF-2…6.py`, `BTCTalkTFIDF-Step1/2.py`, `BTCTalkTFIDF-SubDF.py`, `BTCTalkTFIDF-Step2_SeriesOutputforPeople.py`, `TFIDF-PeopleEntries*.py` | Many dated iterations and output-formatting variants. |

**YAKE**

| Original script(s) | Role |
|---|---|
| `YAKEAnalysis.py` *(canonical)* | `yake.KeywordExtractor(n=1, dedupLim=0.9, top=25)`, `random.seed(412)`, parallelised over 10 cores. |
| `YAKE1.py`, `YAKEAnalysisonIndividualPosts*.py`, `YAKECleaningSep20.py`, `ReformatYAKE.py` | Iterations / per-post variants / reformatting. |

## Stage 7 — Dictionary & new-language scoring  →  `src/newlang/new_language.py`

| Original script(s) | Role |
|---|---|
| `HighlightDictionary.py` *(canonical)* | Builds the dictionary from `Compiled_Dictionaries.xlsm`, keeping terms that appear in **≥3** source columns — the 90 terms now in `data/dictionary/dictionary_new_language.csv`. The scoring (counting how many top-25 keywords are dictionary terms) is the manual highlighting step, now automated. |
| `Count_Unique_Tokens.py`, `Count_Unique_Tokens_DFOnly.py` | Unique-token counts per window (the "<0.03% of unique words" statistic). |

## Stage 8 — First appearance / emergence  →  `src/newlang/first_appearance.py`

| Original script(s) | Role |
|---|---|
| `FirstOccurTimeline.py` *(canonical)* | Reads `first_five_occurrences.csv`, buckets new words by calendar quarter, plots the bar chart (Figure 2). |
| `FirstOccurence.py`, `DictionaryTimeline.py` | Compute first occurrences / dictionary timeline. |

---

## Exploratory methods found in the folder but NOT in the final paper

These represent methods that were tried during the research but did not make it
into the paper's three-method design. They are documented here for completeness
(and could be re-added as optional extensions), but are intentionally **not**
part of this clean repo's core pipeline.

| Original script(s) | Method | Note |
|---|---|---|
| `RAKE_Keywords*.py`, `RAKE_Cleaning.py`, `RAKE_DFCreation.py`, `RAKE_Gemeni.py`, `RAKE_test.py`, `CleanDFforRake_Step2…5.py` | RAKE keyword extraction | Alternative keyword method; superseded by Frequency/TF-IDF/YAKE. |
| `TextRank_Keywords*.py`, `BTCTalkTextRank.py`, `TextRank_Keywords_GenSim.py`, `CleanedBTCTalkForTR.py` | TextRank (graph-based) | Explored, not reported. |
| `KeywordsBERT.py`, `KeywordsBERT_GPU.py` | KeyBERT / transformer embeddings | The GPU variant is the one place GPU acceleration was used. |
| `WordEmbeddingsKeywordMethod.py`, `WordEmbeddingsDebud.py` | Word-embedding keywords | Explored. |
| `TopicModeling.py` | LDA topic modeling | Explored. |
| `LIWC_DFs_Creation.py`, `LIWC_Results_Graphs*.py`, `AVG_Uncertainty_Scores.py` | LIWC linguistic analysis / uncertainty scoring | Separate analytic thread. |

---

## Practical notes for cleaning up the original folder

- **Keep**: one canonical script per stage (the ones marked *canonical* above) —
  but you no longer need them, since this repo reproduces all of them.
- **Archive**: the dated iterations (`*Sep13*`, `*Jul5*`, `-2…-6`) and the
  `Not Working …` / `NotUsed_…` files. They are history, not the pipeline.
- **The real inputs you may still want from that folder**:
  `Compiled_Dictionaries.xlsm` (source for the dictionary) and the raw
  `BitcoinComplete*.csv` / `BitcoinTalkOnly*.csv` (the corpus). Point
  `config/config.yaml → paths.raw_corpus` at the corpus to run on real data.
