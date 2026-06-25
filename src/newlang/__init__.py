"""
newlang -- New-Language / Diffusion-of-Innovation analysis pipeline
===================================================================

A clean, reproducible reconstruction of the computational pipeline behind
the paper:

    "ASIC, Hodl, Sats: New Language, Common Ground, and the Diffusion of
     Innovation"  (Nicholson, Alvarez, Newman, & Ramasubbu)

The package turns a large corpus of Bitcoin forum posts into the evidence
used in the paper: per-event keyword lists (Frequency, TF-IDF, YAKE) and a
measure of how much of that keyword set is *new language* drawn from a
hand-built dictionary.

Pipeline stages (each is one module + one runnable script in scripts/):

    1. build_dataframe   -- raw scrape  -> single clean corpus
    2. word_mapping      -- consolidate spelling/spacing variants
    3. stopwords         -- NLTK + custom (forum-artefact) stopword list
    4. preprocess        -- lowercase, strip punctuation/emoji/numbers,
                            remove stopwords -> `processed_text`
    5. events            -- slice 6-month pre/post windows around each event
    6. keywords          -- Frequency / TF-IDF / YAKE top-N per window
    7. new_language      -- score % of each keyword list that is new language
    8. first_appearance  -- when each new word first appears (Figure 2)

Everything is driven by config/config.yaml and uses random seed 412.
"""

__version__ = "1.0.0"
