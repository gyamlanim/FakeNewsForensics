# Fake News Forensics

A text-classification project and Shiny app that detects the *rhetorical style*
of misinformation, rather than attempting to fact-check claims directly.

**Authors:** Arnav Srivastava, Ria Khazanchi, Mahima Gyamlani

## Idea

Verifying whether a claim is true or false requires external fact-checking
that a standalone text classifier can't do. Instead, this project asks a
narrower, tractable question: does misinformation have a detectable writing
style — sensationalism, conspiracy framing, emotional manipulation, vague
sourcing — independent of whether the underlying claim is true?

Trained on the ISOT Fake News Dataset (Reuters articles vs. politically
motivated sites flagged by PolitiFact/Wikipedia), a Random Forest classifier
over TF-IDF text features plus explicit stylistic signals (ALL CAPS counts,
exclamation points, red-flag keyword categories) reaches 99.7% held-out
accuracy — while remaining honest in the write-up about what that number
does and doesn't mean (see `project.qmd`, Discussion section).

## What's in this repo

- **`project.qmd`** — full write-up: EDA, feature engineering, modeling
  (`tidymodels` + `ranger`), evaluation, and design-decision rationale.
  Rendered output: `project.html`.
- **`app.R`** — a Shiny app (styled with `bslib`) that scores a pasted or
  fetched news article, shows a red-flag rhetoric scoreboard, highlights the
  words that drove the prediction, and plots a per-paragraph sentiment arc.
- **`data/`** — `real.csv` / `fake.csv`, the ISOT dataset source files.
- **`news_model_scrubbed.rds`, `news_model_v2.rds`** — serialized
  `tidymodels` workflow objects (recipe + fitted model).
- **`threemodelcomparison.R`** — supporting model comparison script.

## Running the app locally

```r
# from the project root, in R/RStudio
install.packages(c("shiny","tidyverse","tidymodels","textrecipes","bslib",
                    "tokenizers","tidytext","httr2","rvest","vip"))

# live article fetching needs a NewsAPI.org key:
# cp .Renviron.example .Renviron, then fill in NEWS_API_KEY

shiny::runApp("app.R")
```

## AI Disclosure

AI tools (primarily Claude) were used as a support resource — understanding
specific R library APIs (`httr2`, `rvest`, `textrecipes`, `bslib`, `shiny`),
debugging guidance, and code organization. All major components (scrubbing
pipeline, feature engineering, modeling workflow, Shiny app) were implemented
by the authors. See `project.qmd` for the full disclosure.
