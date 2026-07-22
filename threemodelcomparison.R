# ==============================================================================
# Three-Model Comparison: Fake News Forensics
# ==============================================================================
# Trains and evaluates three models on the same ISOT split:
#   Model A: TF-IDF + headline metadata (the original baseline)
#   Model B: Scoreboard categories + headline metadata (theory-driven)
#   Model C: Everything combined (hybrid)
#
# Outputs:
#   - Side-by-side metrics table
#   - Variable importance plots
#   - The trained Model C saved as news_model_v2.rds for the Shiny app
# ==============================================================================

library(tidyverse)
library(tidymodels)
library(textrecipes)
library(vip)
library(patchwork)


# ------------------------------------------------------------------------------
# 1. SCOREBOARD CATEGORIES
# ------------------------------------------------------------------------------
categories <- list(
  sensationalism = c(
    "shocking","explosive","bombshell","breaking","urgent","exposed",
    "stunning","incredible","unbelievable","jaw-dropping","mind-blowing",
    "outrageous","scandal","scandalous","destroyed","devastating",
    "secret","secrets","revealed","exclusive","leaked","busted","caught"
  ),
  conspiracy = c(
    "hoax","rigged","stolen","cover-up","coverup","deep state","sheeple",
    "agenda","puppet","controlled","brainwashed","wake up","truth",
    "they don't want you","mainstream media won't","silenced","censored",
    "banned","conspiracy","plot","plotting","scheme","manipulated"
  ),
  emotional = c(
    "disgusting","terrifying","horrifying","heartbreaking","tragic",
    "outrage","outraged","furious","fury","crisis","catastrophe","disaster",
    "nightmare","destroyed","massacre","slaughter","horrific","appalling",
    "shameful","disgraceful","sickening"
  ),
  vague_sourcing = c(
    "sources say","reportedly","allegedly","according to sources",
    "some say","it is believed","unconfirmed","rumored","insiders say",
    "anonymous source","claims to","so-called","reports suggest",
    "people are saying","many believe","experts say"
  ),
  clickbait = c(
    "you won't believe","must see","must watch","share now","share this",
    "before it's too late","act now","viral","everyone is talking",
    "doctors hate","this one trick","what happens next","number 7 will shock",
    "you'll never guess","this changes everything"
  ),
  authority_undermining = c(
    "fake news","mainstream media","msm","lamestream","liberal media",
    "establishment","elites","globalists","traitor","corrupt politician",
    "deep state","crooked","drain the swamp","witch hunt","puppet master"
  )
)

count_category <- function(text_vec, terms) {
  lower <- str_to_lower(text_vec)
  rowSums(sapply(terms, function(t) str_count(lower, stringr::fixed(t))))
}


# ------------------------------------------------------------------------------
# 2. ENGINEER SCOREBOARD FEATURES
# ------------------------------------------------------------------------------
cat("Engineering scoreboard features...\n")

news_data_v2 <- news_data |>
  mutate(
    sensationalism_count        = count_category(full_text, categories$sensationalism),
    conspiracy_count            = count_category(full_text, categories$conspiracy),
    emotional_count             = count_category(full_text, categories$emotional),
    vague_sourcing_count        = count_category(full_text, categories$vague_sourcing),
    clickbait_count             = count_category(full_text, categories$clickbait),
    authority_undermining_count = count_category(full_text, categories$authority_undermining)
  )


# ------------------------------------------------------------------------------
# 3. TRAIN/TEST SPLIT (same seed as original for fair comparison)
# ------------------------------------------------------------------------------
set.seed(123)
news_split <- initial_split(news_data_v2, prop = 0.8, strata = label)
train_data <- training(news_split)
test_data  <- testing(news_split)


# ------------------------------------------------------------------------------
# 4. MODEL SPECIFICATION (shared across all three models)
# ------------------------------------------------------------------------------
rf_spec <- rand_forest(trees = 500) |>
  set_engine("ranger", importance = "impurity") |>
  set_mode("classification")


# ------------------------------------------------------------------------------
# 5. MODEL A: TF-IDF + Headline Metadata (original baseline)
# ------------------------------------------------------------------------------
cat("\n=== Training Model A (TF-IDF + headline metadata) ===\n")

recipe_A <- recipe(
  label ~ full_text + title_length + caps_in_title + excl_in_title,
  data = train_data
) |>
  step_tokenize(full_text) |>
  step_tokenfilter(full_text, max_tokens = 1000) |>
  step_tfidf(full_text) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

fit_A <- workflow() |>
  add_recipe(recipe_A) |>
  add_model(rf_spec) |>
  fit(data = train_data)


# ------------------------------------------------------------------------------
# 6. MODEL B: Scoreboard Categories + Headline Metadata (theory-driven)
# ------------------------------------------------------------------------------
cat("\n=== Training Model B (scoreboard categories + headline metadata) ===\n")

recipe_B <- recipe(
  label ~ title_length + caps_in_title + excl_in_title +
    sensationalism_count + conspiracy_count + emotional_count +
    vague_sourcing_count + clickbait_count + authority_undermining_count,
  data = train_data
) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

fit_B <- workflow() |>
  add_recipe(recipe_B) |>
  add_model(rf_spec) |>
  fit(data = train_data)


# ------------------------------------------------------------------------------
# 7. MODEL C: Hybrid (everything combined)
# ------------------------------------------------------------------------------
cat("\n=== Training Model C (hybrid: TF-IDF + scoreboard + headline) ===\n")

recipe_C <- recipe(
  label ~ full_text + title_length + caps_in_title + excl_in_title +
    sensationalism_count + conspiracy_count + emotional_count +
    vague_sourcing_count + clickbait_count + authority_undermining_count,
  data = train_data
) |>
  step_tokenize(full_text) |>
  step_tokenfilter(full_text, max_tokens = 1000) |>
  step_tfidf(full_text) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

fit_C <- workflow() |>
  add_recipe(recipe_C) |>
  add_model(rf_spec) |>
  fit(data = train_data)


# ------------------------------------------------------------------------------
# 8. EVALUATE ALL THREE MODELS ON THE TEST SET
# ------------------------------------------------------------------------------
cat("\n=== Evaluating all three models ===\n")

evaluate_model <- function(fit, test_data, model_name) {
  preds <- predict(fit, test_data) |>
    bind_cols(predict(fit, test_data, type = "prob")) |>
    bind_cols(test_data)
  
  metrics_df <- preds |>
    metrics(truth = label, estimate = .pred_class) |>
    select(.metric, .estimate) |>
    mutate(model = model_name)
  
  roc_auc_val <- preds |>
    roc_auc(truth = label, .pred_fake) |>
    pull(.estimate)
  
  bind_rows(
    metrics_df,
    tibble(.metric = "roc_auc", .estimate = roc_auc_val, model = model_name)
  )
}

results_A <- evaluate_model(fit_A, test_data, "A: TF-IDF + Metadata")
results_B <- evaluate_model(fit_B, test_data, "B: Scoreboard + Metadata")
results_C <- evaluate_model(fit_C, test_data, "C: Hybrid")

comparison_table <- bind_rows(results_A, results_B, results_C) |>
  pivot_wider(names_from = .metric, values_from = .estimate) |>
  mutate(across(where(is.numeric), \(x) round(x, 4)))

cat("\n=== Final Comparison Table ===\n")
print(comparison_table)


# ------------------------------------------------------------------------------
# 9. VARIABLE IMPORTANCE PLOTS
# ------------------------------------------------------------------------------
vip_A <- fit_A |> extract_fit_parsnip() |>
  vip(num_features = 10) +
  labs(title = "Model A: TF-IDF + Metadata") +
  theme_minimal()

vip_B <- fit_B |> extract_fit_parsnip() |>
  vip(num_features = 10) +
  labs(title = "Model B: Scoreboard + Metadata") +
  theme_minimal()

vip_C <- fit_C |> extract_fit_parsnip() |>
  vip(num_features = 15) +
  labs(title = "Model C: Hybrid") +
  theme_minimal()

print(vip_A / vip_B / vip_C)


# ------------------------------------------------------------------------------
# 10. CONFUSION MATRICES
# ------------------------------------------------------------------------------
cm_plot <- function(fit, test_data, title) {
  predict(fit, test_data) |>
    bind_cols(test_data) |>
    conf_mat(truth = label, estimate = .pred_class) |>
    autoplot(type = "heatmap") +
    labs(title = title)
}

print(
  cm_plot(fit_A, test_data, "Model A") |
    cm_plot(fit_B, test_data, "Model B") |
    cm_plot(fit_C, test_data, "Model C")
)


# ------------------------------------------------------------------------------
# 11. SAVE MODEL C FOR THE SHINY APP
# ------------------------------------------------------------------------------
saveRDS(fit_C, "news_model_v2.rds")
cat("\nModel C saved as 'news_model_v2.rds'.\n")
cat("Update app.R to use this file and to compute the six scoreboard\n")
cat("counts on user input before calling predict().\n")


# ------------------------------------------------------------------------------
# 12. INTERPRETATION SUMMARY
# ------------------------------------------------------------------------------
cat("\n", strrep("=", 70), "\n", sep = "")
cat("INTERPRETATION\n")
cat(strrep("=", 70), "\n", sep = "")

acc_A <- comparison_table$accuracy[1]
acc_B <- comparison_table$accuracy[2]
acc_C <- comparison_table$accuracy[3]

cat("Model A (baseline) accuracy:        ", acc_A, "\n")
cat("Model B (theory-driven) accuracy:   ", acc_B, "\n")
cat("Model C (hybrid) accuracy:          ", acc_C, "\n\n")

cat("Drop from A to C: ", round((acc_A - acc_C) * 100, 2), " pp\n")
cat("Gap between A and B: ", round((acc_A - acc_B) * 100, 2), " pp\n\n")

if (acc_C >= acc_A - 0.005) {
  cat("Model C matches A's accuracy while gaining interpretable features.\n")
  cat("RECOMMEND: Use Model C in the Shiny app.\n")
} else if (acc_B >= 0.85) {
  cat("Model B alone achieves strong accuracy with NO TF-IDF features.\n")
  cat("This is a powerful finding: theory-driven features capture most\n")
  cat("of the predictive signal. Use Model C in the app, but emphasize\n")
  cat("Model B in the writeup as evidence that hand-curated misinformation\n")
  cat("lexicons capture genuine patterns, not just dataset-specific quirks.\n")
} else {
  cat("Model B underperforms expectations. Stick with Model C, and\n")
  cat("note in the writeup that scoreboard features add interpretability\n")
  cat("but most predictive signal still comes from TF-IDF.\n")
}

