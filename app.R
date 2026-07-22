library(shiny)
library(tidyverse)
library(tidymodels)
library(textrecipes)
library(bslib)
library(tokenizers)
library(tidytext)
library(httr2)
library(rvest)

# Set NEWS_API_KEY in your environment (e.g. via .Renviron) before running the app.
# See .Renviron.example.

# 1. LOAD MODEL

# We load a pre-fitted workflow so predict() handles tokenization and TF-IDF internally  - there's no risk of applying different preprocessing at inference than what the model saw during training.
model <- readRDS("news_model_scrubbed.rds")

# We extract importance scores once at startup rather than per-prediction because they reflect the full training corpus and never change between articles. We filter to TF-IDF features only because vocabulary signals are what users can actually act on  - surfacing title_length as a "reason" the article was flagged is not useful to anyone.
importance_lookup <- tryCatch({
  imp <- model |> extract_fit_parsnip() |> pluck("fit", "variable.importance")
  tibble(feature = names(imp), importance = as.numeric(imp)) |>
    filter(str_starts(feature, "tfidf_full_text_")) |>
    mutate(word = str_remove(feature, "tfidf_full_text_")) |>
    arrange(desc(importance))
}, error = function(e) tibble(word = character(), importance = numeric()))
# We fall back to an empty tibble so the app still launches if the model file is missing its importance slot  - the word highlighting just silently disappears rather than taking the whole app down with it.

`%||%` <- function(a, b) if (is.null(a)) b else a
clamp  <- function(x, lo, hi) pmax(lo, pmin(hi, x))



# 2. HELPERS

# We keep this function and treat it as the most critical step in the pipeline, even though it has nothing to do with machine learning. The ISOT real corpus is 100% Reuters articles, so without scrubbing, the model just learns "does this mention Reuters?"  - publisher identification, not style detection. It would be useless on any real-world input. We apply the exact same regex at inference time as during training because even a small mismatch puts user input in a distribution the model has never seen.
clean_text <- function(text) {
  if (is.null(text) || is.na(text)) return("")
  text |>
    str_remove("^.*\\(Reuters\\) - ") |>
    str_remove_all("[Rr]euters") |>
    str_remove_all("WASHINGTON|LONDON|MOSCOW|BEIJING")
}

# We distinguish between failure types rather than showing a generic error because a 401 (paywall) and a 451 (legal/privacy block) both prevent access but for completely different reasons, and a user who knows which one hit them can actually do something about it. We chose ABC News and Al Jazeera as fallback suggestions specifically because they're free, open-access, and editorially complementary  - unlike the wire services we use for NewsAPI queries, which often sit behind institutional access walls themselves.
scrape_error <- function(reason, url = "") {
  domain <- tryCatch(
    str_extract(url, "(?<=://)[^/]+") |> str_remove("^www\\."),
    error = function(e) ""
  )
  site <- if (nchar(domain) > 0) paste0(str_to_upper(domain), " ") else ""
  suggest <- tags$span(
    " Try finding the same story on ",
    tags$a(href = "https://abcnews.go.com",    target = "_blank", style = "color:#1a1a2e; font-weight:600; text-decoration:underline;", "ABC News"),
    " or ",
    tags$a(href = "https://www.aljazeera.com", target = "_blank", style = "color:#1a1a2e; font-weight:600; text-decoration:underline;", "Al Jazeera"),
    ", or paste the article text manually."
  )
  msg <- switch(reason,
                "paywall"    = tagList(tags$strong(paste0(site, "is behind a paywall.")),        " This site requires a subscription.", suggest),
                "privacy"    = tagList(tags$strong(paste0(site, "blocks automated access.")),    " Restricted for privacy/legal reasons (HTTP 451).", suggest),
                "forbidden"  = tagList(tags$strong(paste0(site, "denied access.")),              " This site actively blocks scrapers.", suggest),
                "timeout"    = tagList(tags$strong(paste0(site, "didn't respond in time.")),     " The site is likely blocking scrapers at the network level.", suggest),
                "no_content" = tagList(tags$strong("Article text could not be extracted."),      " The page may use JavaScript rendering.", suggest),
                tagList(tags$strong("Could not fetch this article."), suggest)
  )
  list(success = FALSE, ui_error = msg)
}

# We send a full browser-like header because many news sites silently hang on anything that doesn't look like Chrome. The Referer: google.com is specifically useful because some outlets serve full article bodies only to traffic that appears to come from a search engine. We force HTTP/1.1 via req_options because several major CDNs break with curl's HTTP/2 streaming model  - this is what was causing the INTERNAL_ERROR crashes on Washington Post. We cascade through three body selectors (article p → CMS class names → all p) and filter anything under 60 characters to strip nav labels and captions that aren't article prose.
scrape_article <- function(url) {
  tryCatch({
    resp <- request(url) |>
      req_headers(
        `User-Agent`      = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        `Accept`          = "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        `Accept-Language` = "en-US,en;q=0.9",
        `Referer`         = "https://www.google.com/",
        `Connection`      = "keep-alive",
        `Upgrade-Insecure-Requests` = "1",
        `Cache-Control`   = "max-age=0"
      ) |>
      req_timeout(15) |>
      req_options(http_version = 2L, ssl_verifypeer = 0L, followlocation = 1L) |>
      req_error(is_error = \(r) FALSE) |>
      req_perform()
    
    status <- resp_status(resp)
    if (status == 401) return(scrape_error("paywall",    url))
    if (status == 403) return(scrape_error("forbidden",  url))
    if (status == 429) return(scrape_error("forbidden",  url))
    if (status == 451) return(scrape_error("privacy",    url))
    if (status != 200) return(scrape_error("default",    url))
    
    page <- resp_body_html(resp)
    
    # We prefer Open Graph tags over h1 because they contain the editorial headline without the site-name suffixes that the HTML title tag adds.
    title <- page |> html_element("meta[property='og:title']") |> html_attr("content")
    if (is.na(title) || nchar(trimws(title %||% "")) == 0) title <- page |> html_element("h1")    |> html_text2()
    if (is.na(title) || nchar(trimws(title %||% "")) == 0) title <- page |> html_element("title") |> html_text2()
    title <- str_squish(title %||% "")
    
    body_nodes <- page |> html_elements("article p")
    if (length(body_nodes) < 3)
      body_nodes <- page |> html_elements(".article-body p, .story-body p, .post-content p, .entry-content p, .article__body p, .article-content p, [data-module='ArticleBody'] p, .body-text p")
    if (length(body_nodes) < 3)
      body_nodes <- page |> html_elements("p")
    
    body_text <- body_nodes |> html_text2() |> str_squish() |> (\(x) x[nchar(x) > 60])() |> paste(collapse = "\n\n")
    
    if (nchar(body_text) < 150) return(scrape_error("no_content", url))
    list(success = TRUE, title = title, text = body_text)
    
  }, error = function(e) {
    msg <- conditionMessage(e)
    if (str_detect(msg, "(?i)timeout|timed out|INTERNAL_ERROR|HTTP/2|framing"))
      return(scrape_error("timeout", url))
    scrape_error("default", url)
  })
}

# We use three layers here because a fake article's headline is usually too noisy to query directly  - "SHOCKING: Deep State EXPOSED" contains no topical signal. Proper nouns are the most reliable layer so we try those first, weighting the title 3x since it's the densest source of subject matter. We fall through to domain keyword mapping when no names survive the noise filter, and to raw frequency as a last resort for content so abstract that even domain matching fails.
extract_topic_keywords <- function(title, text) {
  noise <- c("breaking","shocking","exposed","revealed","secret","bombshell","exclusive",
             "urgent","stunning","incredible","mainstream","media","liberal","corrupt",
             "establishment","elites","globalist","agenda","truth","wake","silenced",
             "censored","banned","propaganda","narrative","cover","deep","state","fake",
             "news","hoax","rigged","stolen","radical","traitor","witch","hunt","swamp",
             "america","american","people","country","government","political","report",
             "reports","reported","according","sources","insiders","allegedly","reportedly",
             "says","said","claims","believe","everyone","nobody","something","nothing","everything")
  
  combined <- paste(title, title, title, str_sub(text, 1, 800))
  
  nouns <- str_extract_all(combined, "\\b[A-Z][a-z]{3,}\\b")[[1]]
  nouns <- nouns[!str_to_lower(nouns) %in% noise]
  nouns <- nouns[!nouns %in% c("This","That","They","Their","These","Those","When","What",
                               "Where","While","With","From","Have","Just","Been","Will",
                               "Breaking","Shocking","Share","America","American")]
  if (length(nouns) >= 2) {
    freq <- table(nouns) |> sort(decreasing = TRUE)
    return(paste(names(freq)[1:min(3, length(freq))], collapse = " "))
  }
  
  domains <- list(
    politics    = c("election","vote","president","congress","senate","democrat","republican","policy","legislation","campaign","ballot","voter"),
    health      = c("vaccine","virus","covid","cancer","drug","hospital","doctor","treatment","disease","pandemic","health","medicine","fda"),
    economy     = c("inflation","economy","market","stock","dollar","bank","tax","trade","recession","unemployment","budget","federal","reserve"),
    military    = c("military","war","troops","attack","weapon","nuclear","missile","soldier","bomb","invasion","nato","ukraine","russia","china"),
    immigration = c("border","immigration","migrant","asylum","deportation","wall","illegal","citizen","visa","refugee"),
    climate     = c("climate","environment","carbon","emissions","energy","solar","green","pollution","temperature","warming")
  )
  tl <- str_to_lower(combined)
  hits <- map_dfr(names(domains), function(d) {
    m <- domains[[d]][str_detect(tl, paste0("\\b", domains[[d]], "\\b"))]
    tibble(domain = d, n = length(m), kw = paste(m[1:min(3,length(m))], collapse = " "))
  }) |> filter(n > 0) |> arrange(desc(n))
  if (nrow(hits) > 0) return(hits$kw[1])
  
  stopwords <- c("the","a","an","and","or","but","in","on","at","to","for","of","as","by",
                 "this","that","with","from","are","was","were","been","be","have","has",
                 "had","will","would","their","they","them","who","what","when","where",
                 "how","its","our","your","not","all","more","also","about","just")
  words <- combined |> str_to_lower() |> str_remove_all("[^a-z\\s]") |> str_split("\\s+") |> unlist()
  words <- words[!words %in% c(stopwords, noise) & nchar(words) >= 5]
  q <- table(words) |> sort(decreasing = TRUE) |> head(3) |> names() |> paste(collapse = " ")
  if (nchar(trimws(q)) < 5) return("current news")
  q
}

# We only trigger this above the 50% threshold because showing "here's what credible outlets say" for articles the model considers probably legitimate implies doubt about content that doesn't warrant it. We use a curated source list rather than open search to keep the counter-reporting panel from returning ideologically adjacent content that might reinforce rather than correct the misinformation.
fetch_credible_articles <- function(query, max_results = 5) {
  api_key <- Sys.getenv("NEWS_API_KEY")
  if (api_key == "") return(tibble(title="API key not configured", source="Setup Required", description="", url="#", published_at=Sys.Date()))
  
  sources <- c("reuters","associated-press","bbc-news","the-washington-post","the-wall-street-journal","bloomberg","axios","the-hill","politico","npr")
  req <- request("https://newsapi.org/v2/everything") |>
    req_url_query(q=query, sources=paste(sources,collapse=","), sortBy="relevancy", language="en", pageSize=max_results, apiKey=api_key) |>
    req_error(is_error = \(r) FALSE)
  resp <- tryCatch(req_perform(req), error = function(e) NULL)
  if (is.null(resp) || resp_status(resp) != 200)
    return(tibble(title="API request failed", source="NewsAPI", description="", url="#", published_at=Sys.Date()))
  
  data <- resp_body_json(resp)
  if (data$status != "ok" || data$totalResults == 0) {
    # We fall back to top headlines from just Reuters, AP, and BBC when the specific query returns nothing  - the panel stays populated with something credible rather than going blank.
    req2 <- request("https://newsapi.org/v2/top-headlines") |>
      req_url_query(sources=paste(c("reuters","associated-press","bbc-news"),collapse=","), pageSize=max_results, apiKey=api_key) |>
      req_error(is_error = \(r) FALSE)
    resp2 <- tryCatch(req_perform(req2), error = function(e) NULL)
    if (!is.null(resp2) && resp_status(resp2) == 200) {
      d2 <- resp_body_json(resp2)
      if (d2$status == "ok" && d2$totalResults > 0)
        return(map_dfr(d2$articles, \(a) tibble(title=a$title%||%"No title", source=a$source$name%||%"Unknown", description=a$description%||%"", url=a$url%||%"#", published_at=as.Date(str_sub(a$publishedAt%||%as.character(Sys.Date()),1,10)))))
    }
    return(tibble(title="No matching articles found", source="NewsAPI", description=paste("Searched for:",query), url="#", published_at=Sys.Date()))
  }
  map_dfr(data$articles, \(a) tibble(title=a$title%||%"No title", source=a$source$name%||%"Unknown", description=a$description%||%"", url=a$url%||%"#", published_at=as.Date(str_sub(a$publishedAt%||%as.character(Sys.Date()),1,10))))
}


# LINGUISTIC DIAGNOSTICS We keep these separate from the model features intentionally  - they're teaching aids that help users understand why an article reads suspiciously, not inputs to the prediction (except the scoreboard counts, which are both).


# We implemented this manually rather than using a package because we need the intermediate values (word count, sentence count) for the stats panel anyway, and we clamp to [0, 100] to handle edge cases the formula doesn't account for. The reason misinformation tends to score high (60–80) is that it deliberately targets broad audiences with short, simple sentences  - easy readability is a tell worth surfacing even though it's not what makes the content alarming.
flesch_kincaid <- function(text) {
  sents <- tokenize_sentences(text)[[1]]
  words <- tokenize_words(text)[[1]]
  syls  <- sum(sapply(words, \(w) max(1, nchar(gsub("[^aeiou]","",tolower(w))))))
  ns <- max(1,length(sents)); nw <- max(1,length(words))
  list(score=round(clamp(206.835-1.015*(nw/ns)-84.6*(syls/nw),0,100),1), n_words=nw, n_sentences=ns, avg_words_per_sentence=round(nw/ns,1))
}

# We score at the paragraph level rather than the document level because an article that opens neutrally and spirals into catastrophism would look "slightly negative" under document averaging  - the arc shape is what we're trying to surface. We use a bar chart rather than a line because paragraphs are discrete units and a line implies smooth interpolation between what are actually unequally-weighted text segments. We kept the word lists simple and transparent so users can see exactly why a paragraph scored the way it did, rather than deferring to a lexicon package they can't inspect.
sentiment_arc <- function(text) {
  paras <- str_split(text,"\n{1,}")[[1]]
  paras <- paras[nchar(trimws(paras))>30]
  if (!length(paras)) return(NULL)
  pos <- c("good","great","success","win","best","positive","hope","improve","benefit","growth","peace","support","safe","strong")
  neg <- c("crisis","attack","fail","worst","danger","threat","war","corrupt","lie","fraud","illegal","violent","fear","shame","hoax")
  scores <- sapply(paras, \(p) { w <- str_to_lower(str_extract_all(p,"\\b\\w+\\b")[[1]]); sum(w%in%pos)-sum(w%in%neg) })
  data.frame(paragraph=seq_along(scores), score=scores, label=ifelse(scores>0,"Positive",ifelse(scores<0,"Negative","Neutral")))
}

# We surface hedge phrase counts as a signal rather than a verdict because in legitimate journalism they indicate appropriate epistemic caution, while in misinformation they're a deniability mechanism. The count means something different depending on what the rest of the analysis shows.
count_hedges <- function(text) {
  pats <- c("sources say","reportedly","allegedly","according to sources","some say","it is believed","unconfirmed","rumored","insiders say","anonymous","claims to","so-called")
  sum(sapply(pats, \(p) str_count(str_to_lower(text), stringr::fixed(p))))
}

# We use a regex heuristic rather than a full POS tagger because the metric is explicitly labeled as an approximation and a tagger would be a heavy dependency for a rough signal. The false positive rate is acceptable given what we're using it for.
count_passive <- function(text) length(str_extract_all(text,"\\b(is|are|was|were|be|been|being)\\s+\\w+ed\\b")[[1]])

# We built this function specifically to bridge the global model and the specific article  - the importance lookup tells us what the model cares about in general, and this intersection tells the user which of their words triggered it. That distinction matters for making the tool feel like an explanation rather than a black-box verdict.
article_top_words <- function(text, n=10) {
  if (!nrow(importance_lookup)) return(NULL)
  stops <- c(tidytext::stop_words$word,"image","images","don","didn","doesn","won","isn","wasn","aren","weren","hasn","hadn","haven","wouldn","shouldn","couldn","ll","ve","re","ain","mr","mrs","ms","said","says","one","two","also","just","like","get","got","going","go")
  aw <- tokenize_words(text)[[1]] |> str_to_lower() |> unique()
  importance_lookup |> filter(word%in%aw, !word%in%stops, nchar(word)>=4, !str_detect(word,"^[0-9]+$")) |> slice_head(n=n)
}

# We designed the scoreboard to serve two roles at once. As model features, the six category counts are part of the feature vector passed to predict(), so the scoreboard directly influences the gauge rather than being a separate heuristic bolted on after the fact. As a user-facing explanation, it gives people something specific to examine: "Conspiracy Framing: 4, Sensationalism: 6" is more actionable than "78% fake." The six categories come from the misinformation rhetoric literature  - they're not arbitrary word lists.
red_flag_scoreboard <- function(text) {
  cats <- list(
    "Sensationalism"        = c("shocking","explosive","bombshell","breaking","urgent","exposed","stunning","incredible","unbelievable","jaw-dropping","mind-blowing","outrageous","scandal","scandalous","destroyed","devastating","secret","secrets","revealed","exclusive","leaked","busted","caught"),
    "Conspiracy Framing"    = c("hoax","rigged","stolen","cover-up","coverup","deep state","sheeple","agenda","puppet","controlled","brainwashed","wake up","truth","they don't want you","mainstream media won't","silenced","censored","banned","conspiracy","plot","plotting","scheme","manipulated"),
    "Emotional Manipulation"= c("disgusting","terrifying","horrifying","heartbreaking","tragic","outrage","outraged","furious","fury","crisis","catastrophe","disaster","nightmare","destroyed","massacre","slaughter","horrific","appalling","shameful","disgraceful","sickening"),
    "Vague Sourcing"        = c("sources say","reportedly","allegedly","according to sources","some say","it is believed","unconfirmed","rumored","insiders say","anonymous source","claims to","so-called","reports suggest","people are saying","many believe","experts say"),
    "Clickbait / Urgency"   = c("you won't believe","must see","must watch","share now","share this","before it's too late","act now","viral","everyone is talking","doctors hate","this one trick","what happens next","number 7 will shock","you'll never guess","this changes everything","unbelievable"),
    "Authority Undermining" = c("fake news","mainstream media","msm","lamestream","liberal media","establishment","elites","globalists","traitor","corrupt politician","deep state","crooked","drain the swamp","witch hunt","puppet master")
  )
  lt <- str_to_lower(text)
  do.call(rbind, lapply(names(cats), function(cat) {
    hits <- character(); total <- 0
    for (t in cats[[cat]]) { n <- str_count(lt, stringr::fixed(t)); if (n>0){hits<-c(hits,t); total<-total+n} }
    data.frame(category=cat, count=total, words_found=paste(hits,collapse=", "), stringsAsFactors=FALSE)
  }))
}

# We sort phrases longest-first before iterating because "deep state" needs to be matched before "deep" and "state" are wrapped individually  - otherwise the second pass finds "<mark>deep</mark> state" and the word-boundary pattern fails.
highlight_text <- function(text, words_to_flag) {
  esc <- htmltools::htmlEscape(text)
  if (!length(words_to_flag)) return(esc)
  words_to_flag <- words_to_flag[order(-nchar(words_to_flag))]
  for (w in words_to_flag) {
    sw <- str_replace_all(w,"([\\\\.^$|()\\[\\]{}*+?])","\\\\\\1")
    esc <- str_replace_all(esc, stringr::regex(paste0("\\b",sw,"\\b"), ignore_case=TRUE),
                           \(m) paste0('<mark style="background:#ff4d4d33;color:#cc0000;border-radius:3px;padding:1px 3px;font-weight:600;">',m,'</mark>'))
  }
  esc
}

# We render the gauge as inline SVG rather than a JS charting library so it loads instantly with no extra dependencies. The large-arc-flag stays 0 because the arc never exceeds 180°  - switching it to 1 above 50% draws the arc backwards around the circle, which cost us a debugging session.
build_gauge_svg <- function(fake_pct) {
  angle <- 180-(fake_pct/100)*180; rad <- angle*pi/180
  cx<-150; cy<-140; r<-100
  x_end<-cx+r*cos(rad); y_end<-cy-r*sin(rad)
  color <- if(fake_pct<30)"#28a745" else if(fake_pct<70)"#f0a500" else "#e94560"
  HTML(sprintf('
<svg viewBox="0 0 300 220" style="width:100%%;max-width:340px;display:block;margin:0 auto;">
  <defs><linearGradient id="gaugeBg" x1="0%%" x2="100%%">
    <stop offset="0%%" stop-color="#28a745"/><stop offset="50%%" stop-color="#f0a500"/><stop offset="100%%" stop-color="#e94560"/>
  </linearGradient></defs>
  <path d="M 50 140 A 100 100 0 0 1 250 140" fill="none" stroke="url(#gaugeBg)" stroke-width="16" stroke-linecap="round" opacity="0.25"/>
  <path d="M 50 140 A 100 100 0 0 1 %.2f %.2f" fill="none" stroke="%s" stroke-width="16" stroke-linecap="round"/>
  <line x1="%d" y1="%d" x2="%.2f" y2="%.2f" stroke="#1a1a2e" stroke-width="3" stroke-linecap="round"/>
  <circle cx="%d" cy="%d" r="7" fill="#1a1a2e"/>
  <text x="50" y="165" font-size="11" fill="#28a745" font-weight="600">CREDIBLE</text>
  <text x="220" y="165" font-size="11" fill="#e94560" font-weight="600">FAKE</text>
  <text x="150" y="205" text-anchor="middle" font-size="32" font-weight="700" fill="%s">%.1f%%</text>
</svg>', x_end,y_end,color, cx,cy,x_end,y_end, cx,cy, color,fake_pct))
}



# 3. UI
ui <- page_sidebar(
  title = "TruthLens — Fake News Forensics",
  theme = bs_theme(version=5, bootswatch="flatly", primary="#1a1a2e", secondary="#e94560"),
  
  tags$head(tags$style(HTML("
    body{font-family:'Georgia',serif;background:#f8f7f4;}
    .card{border:none;box-shadow:0 2px 12px rgba(0,0,0,0.08);border-radius:12px;}
    .card-header{background:#1a1a2e;color:white;font-weight:600;border-radius:12px 12px 0 0 !important;}
    .verdict-box{text-align:center;padding:20px;border-radius:10px;}
    .metric-pill{display:inline-block;padding:6px 14px;border-radius:20px;font-size:13px;font-weight:600;margin:4px;}
    mark{font-style:normal;}
    .stat-number{font-size:2rem;font-weight:700;line-height:1;}
    .stat-label{font-size:0.75rem;color:#666;text-transform:uppercase;letter-spacing:1px;}
    .empty-state{text-align:center;padding:80px 20px;color:#999;}
    .prob-bar-container{display:flex;height:36px;border-radius:8px;overflow:hidden;box-shadow:inset 0 1px 3px rgba(0,0,0,0.1);margin:12px 0;}
    .prob-bar-real{background:linear-gradient(90deg,#28a745,#4ec76b);display:flex;align-items:center;justify-content:center;color:white;font-weight:700;transition:width 0.8s ease;font-size:13px;}
    .prob-bar-fake{background:linear-gradient(90deg,#ff7878,#e94560);display:flex;align-items:center;justify-content:center;color:white;font-weight:700;transition:width 0.8s ease;font-size:13px;}
    .url-fetch-box{background:#f0f4ff;border-radius:8px;padding:12px;margin-bottom:12px;border:1px solid #d0d8f0;}
    .fetch-label{font-size:12px;font-weight:600;color:#1a1a2e;margin-bottom:8px;}
    .fetch-error-box{background:#fff8f0;border-left:3px solid #f0a500;border-radius:6px;padding:10px 12px;margin-top:8px;font-size:12px;color:#555;line-height:1.6;}
    .shiny-busy-overlay{position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(255,255,255,0.7);z-index:9999;display:flex;align-items:center;justify-content:center;}
    .spinner{width:60px;height:60px;border:5px solid #f3f3f3;border-top:5px solid #e94560;border-radius:50%;animation:spin 1s linear infinite;}
    @keyframes spin{0%{transform:rotate(0deg);}100%{transform:rotate(360deg);}}
    .shiny-output-error-validation{color:#e94560;font-weight:600;padding:12px;background:#fff0f0;border-radius:8px;}
  "))),
  
  conditionalPanel(
    condition = "$('html').hasClass('shiny-busy')",
    div(class="shiny-busy-overlay",
        div(style="text-align:center;", div(class="spinner"),
            p(style="margin-top:16px;color:#1a1a2e;font-weight:600;","Analyzing article...")))
  ),
  
  sidebar = sidebar(
    width = 340,
    title = "Paste or Fetch Article",
    
    # We put the URL fetch box above the text inputs because most users arrive with a link rather than raw text, and errors appear in-context below the button so it's obvious which action failed.
    div(class="url-fetch-box",
        p(class="fetch-label", "🔗 Fetch from URL (auto-fills below)"),
        textInput("url_input", NULL, placeholder="https://example.com/article..."),
        actionButton("fetch_btn", "⬇ Fetch Article", class="btn-secondary w-100",
                     style="background:#444;color:white;border:none;font-size:13px;padding:7px;"),
        uiOutput("fetch_status")
    ),
    hr(style="margin:4px 0 12px;"),
    textInput("title_input", "Headline:", placeholder="Enter or auto-filled headline..."),
    textAreaInput("text_input", "Article Body:", placeholder="Paste text or auto-filled from URL...", rows=12),
    actionButton("predict_btn", "🔍 Analyze Article", class="btn-primary w-100 mt-2",
                 style="background:#1a1a2e;border:none;font-size:15px;padding:10px;"),
    hr(),
    helpText("Trained on the ISOT dataset. Detects stylistic patterns, not facts.",
             "Results on articles under 200 words are less reliable.")
  ),
  
  uiOutput("main_output")
)



# 4. SERVER
server <- function(input, output, session) {
  
  # We use observeEvent here rather than reactive because updating the two text inputs is a side effect, and we validate the URL format before making the network request to avoid a round-trip on obviously bad input.
  observeEvent(input$fetch_btn, {
    url <- trimws(input$url_input %||% "")
    if (!nchar(url)) { output$fetch_status <- renderUI(p(style="color:#e94560;font-size:12px;margin-top:6px;","⚠ Please enter a URL first.")); return() }
    if (!str_detect(url,"^https?://")) { output$fetch_status <- renderUI(p(style="color:#e94560;font-size:12px;margin-top:6px;","⚠ URL must start with http:// or https://")); return() }
    output$fetch_status <- renderUI(p(style="color:#888;font-size:12px;margin-top:6px;font-style:italic;","⏳ Fetching article…"))
    result <- scrape_article(url)
    if (!result$success) { output$fetch_status <- renderUI(div(class="fetch-error-box", result$ui_error)); return() }
    updateTextInput(session, "title_input", value=result$title)
    updateTextAreaInput(session, "text_input", value=result$text)
    output$fetch_status <- renderUI(p(style="color:#28a745;font-size:12px;margin-top:6px;font-weight:600;",
                                      paste0("✓ Fetched! (~", formatC(nchar(result$text), format="d", big.mark=","), " chars). Click Analyze to continue.")))
  })
  
  # We use eventReactive so the model only runs on deliberate button clicks rather than reacting to every keystroke. The 200-character minimum isn't arbitrary  - shorter inputs produce TF-IDF representations with almost no signal and the model's confidence intervals become too wide to be useful.
  results <- eventReactive(input$predict_btn, {
    validate(
      need(nchar(trimws(input$title_input %||% "")) > 0, "Please enter a headline before analyzing."),
      need(nchar(trimws(input$text_input  %||% "")) >= 200, "Please paste at least 200 characters of article text.")
    )
    
    clean <- clean_text(input$text_input)
    title <- input$title_input
    rf    <- red_flag_scoreboard(paste(title, clean))
    gc    <- function(cat) rf$count[rf$category == cat]
    
    # We match column names exactly to the training schema because a mismatch silently drops features and produces wrong probabilities without any error.
    new_case <- tibble(
      title=title, full_text=clean, title_length=nchar(title),
      caps_in_title=str_count(title,"[A-Z]{2,}"), excl_in_title=str_count(title,"!"),
      sensationalism_count=gc("Sensationalism"), conspiracy_count=gc("Conspiracy Framing"),
      emotional_count=gc("Emotional Manipulation"), vague_sourcing_count=gc("Vague Sourcing"),
      clickbait_count=gc("Clickbait / Urgency"), authority_undermining_count=gc("Authority Undermining")
    )
    
    prob    <- predict(model, new_case, type="prob")
    fk      <- flesch_kincaid(clean)
    arc     <- sentiment_arc(clean)
    flagged <- rf$words_found |> paste(collapse=", ") |> str_split(",\\s*") |> unlist() |> str_trim() |> (\(x)x[nchar(x)>0])() |> unique()
    tq      <- extract_topic_keywords(title, clean)
    ra      <- if (prob$.pred_fake > 0.5) fetch_credible_articles(tq) else
      tibble(title=character(),source=character(),description=character(),url=character(),published_at=as.Date(character()))
    
    list(fake_pct=round(prob$.pred_fake*100,1), real_pct=round(prob$.pred_real*100,1),
         metrics=new_case, fk=fk, arc=arc, hedges=count_hedges(clean), passive=count_passive(clean),
         flagged_words=flagged, top_words=article_top_words(clean), red_flags=rf,
         raw_text=input$text_input, raw_title=title, topic_query=tq, related_articles=ra)
  })
  
  # We use renderUI rather than a static layout because the dashboard changes based on results. We use tags$div with class="card" for the conditional panels (rows 3 and 5) rather than bslib's card() because card() returns NULL unpredictably inside conditional if() expressions in tagList, silently dropping everything that follows it. We also compute has_arts before entering tagList because checking ra$title[1] on a zero-row tibble inside a nested reactive context fails silently rather than throwing an error we can catch.
  output$main_output <- renderUI({
    
    if (is.null(input$predict_btn) || input$predict_btn == 0) {
      return(div(class="empty-state",
                 tags$h2(style="color:#1a1a2e;","TruthLens"),
                 tags$p(style="font-size:18px;margin-top:12px;","Paste a headline and article body, then click Analyze."),
                 tags$p(style="font-size:15px;color:#666;margin-top:8px;","Or paste a URL above to auto-fill from any public news article."),
                 tags$p(style="font-size:14px;color:#aaa;margin-top:24px;","You'll get a credibility gauge, sentiment arc, highlighted suspicious words, and more.")
      ))
    }
    
    res      <- results()
    fake_pct <- res$fake_pct
    real_pct <- res$real_pct
    
    vc <- if(fake_pct<30)"#28a745" else if(fake_pct<70)"#f0a500" else "#e94560"
    vl <- if(fake_pct<30)"Likely Credible" else if(fake_pct<70)"Mixed Signals" else "High Risk"
    vt <- if(fake_pct<30)"This article shows linguistic markers consistent with factual reporting." else
      if(fake_pct<70)"Mixed signals. The article contains both credible markers and stylistic triggers." else
        "Strong sensationalist markers. This writing style resembles misinformation patterns in our training data."
    
    # We color readability in reverse  - high scores get a warning color because easy-to-read is the suspicious direction for misinformation, not a positive.
    fk_label <- if(res$fk$score>=70)"Easy" else if(res$fk$score>=50)"Standard" else "Complex"
    fk_color <- if(res$fk$score>=70)"#e94560" else if(res$fk$score>=50)"#f0a500" else "#28a745"
    
    ra       <- res$related_articles
    bad      <- c("No matching articles found","No results found","API key not configured","API request failed")
    has_arts <- nrow(ra) > 0 && !is.na(ra$title[1]) && !(ra$title[1] %in% bad)
    
    tagList(
      
      layout_column_wrap(width=1/2,
                         card(
                           card_header("Verification Result"),
                           div(class="verdict-box",
                               build_gauge_svg(fake_pct),
                               div(style=paste0("color:",vc,";font-size:1.1rem;font-weight:700;margin:8px 0 12px;"), vl),
                               div(class="prob-bar-container",
                                   div(class="prob-bar-real", style=paste0("width:",real_pct,"%;"), if(real_pct>12) paste0("REAL ",real_pct,"%") else ""),
                                   div(class="prob-bar-fake", style=paste0("width:",fake_pct,"%;"), if(fake_pct>12) paste0("FAKE ",fake_pct,"%") else "")
                               ),
                               p(style="color:#555;font-size:14px;margin:8px 0 0;", vt)
                           )
                         ),
                         card(
                           card_header("Red Flag Scoreboard"),
                           div(style="padding:14px;",
                               p(style="font-size:12px;color:#888;margin-bottom:12px;","Categories of misinformation tells found in your article."),
                               {
                                 rf <- res$red_flags; tf <- sum(rf$count)
                                 if (tf == 0) {
                                   div(style="text-align:center;padding:30px 10px;color:#28a745;",
                                       tags$h4("✓ No red flags detected"),
                                       p(style="color:#888;font-size:13px;","This article doesn't trigger any of the common misinformation patterns we check for."))
                                 } else {
                                   tagList(
                                     div(style="display:flex;justify-content:space-between;align-items:baseline;padding:8px 4px 14px;border-bottom:2px solid #1a1a2e;margin-bottom:10px;",
                                         span(style="font-size:13px;color:#666;text-transform:uppercase;letter-spacing:1px;","Total Flags Triggered"),
                                         span(style="font-size:1.8rem;font-weight:700;color:#e94560;", tf)),
                                     lapply(seq_len(nrow(rf)), function(i) {
                                       row <- rf[i,]
                                       bc  <- if(row$count==0)"#e0e0e0" else if(row$count<=2)"#f0a500" else "#e94560"
                                       bw  <- min(100, row$count*20)
                                       div(style="padding:10px 4px;border-bottom:1px solid #f0f0f0;",
                                           div(style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;",
                                               span(style="font-weight:600;font-size:14px;color:#1a1a2e;", row$category),
                                               span(style=paste0("font-weight:700;color:",bc,";font-size:15px;"), row$count)),
                                           div(style="background:#f0f0f0;height:6px;border-radius:3px;overflow:hidden;",
                                               div(style=paste0("width:",bw,"%;height:6px;background:",bc,";transition:width 0.6s ease;"))),
                                           if (nchar(row$words_found)>0)
                                             div(style="font-size:11px;color:#888;margin-top:6px;font-style:italic;", paste0("Found: ",row$words_found))
                                       )
                                     })
                                   )
                                 }
                               }
                           )
                         )
      ),
      
      card(
        card_header("Linguistic Stats"),
        div(style="display:grid;grid-template-columns:repeat(6,1fr);gap:16px;padding:16px;",
            div(style="text-align:center;", div(class="stat-number",style="color:#1a1a2e;",res$fk$n_words),               div(class="stat-label","Words")),
            div(style="text-align:center;", div(class="stat-number",style="color:#1a1a2e;",res$fk$avg_words_per_sentence), div(class="stat-label","Words / Sent")),
            div(style="text-align:center;", div(class="stat-number",style=paste0("color:",fk_color,";"),res$fk$score),    div(class="stat-label",paste0("Readability (",fk_label,")"))),
            div(style="text-align:center;", div(class="stat-number",style="color:#1a1a2e;",res$hedges),                   div(class="stat-label","Hedges")),
            div(style="text-align:center;", div(class="stat-number",style="color:#1a1a2e;",res$passive),                  div(class="stat-label","Passive")),
            div(style="text-align:center;", div(class="stat-number",style="color:#1a1a2e;",res$metrics$caps_in_title),    div(class="stat-label","ALL CAPS"))
        ),
        if (length(res$flagged_words) > 0)
          div(style="padding:8px 16px 16px;border-top:1px solid #eee;",
              p(style="font-size:13px;font-weight:600;color:#e94560;margin-bottom:6px;","⚠ Sensationalist Words Detected:"),
              div(lapply(res$flagged_words, \(w) span(class="metric-pill",style="background:#fff0f0;color:#e94560;border:1px solid #ffcccc;",w))))
      ),
      
      if (!is.null(res$arc) && nrow(res$arc) > 0) {
        card(
          card_header("Emotional Sentiment Arc"),
          renderPlot({
            res$arc |> ggplot(aes(x=paragraph,y=score,fill=label)) +
              geom_col(width=0.7) + geom_hline(yintercept=0,linetype="dashed",color="#999") +
              scale_fill_manual(values=c("Positive"="#28a745","Negative"="#e94560","Neutral"="#aaa")) +
              scale_x_continuous(breaks=seq_len(nrow(res$arc))) +
              theme_minimal(base_size=13) + labs(x="Paragraph",y="Sentiment Score",fill=NULL) +
              theme(panel.grid.minor=element_blank(),legend.position="top")
          }, height=220)
        )
      },
      
      tags$div(class="card", style="margin-bottom:1rem;",
               tags$div(class="card-header","Article — Misinformation Pattern Words Highlighted"),
               tags$div(class="card-body", style="padding:14px;font-size:14px;line-height:1.7;",
                        tags$p(style="font-size:12px;color:#888;margin-bottom:12px;","Red highlights show words/phrases from the six scoreboard categories."),
                        tags$div(style="max-height:500px;overflow-y:auto;padding:10px;background:#fafafa;border-radius:6px;",
                                 HTML(paste0(
                                   "<p><strong style='color:#1a1a2e;font-size:16px;'>", highlight_text(res$raw_title, res$flagged_words), "</strong></p>",
                                   "<hr style='margin:10px 0;'>",
                                   highlight_text(res$raw_text, res$flagged_words)
                                 ))
                        )
               )
      ),
      
      if (fake_pct > 50) {
        tags$div(class="card", style="margin-bottom:1rem;",
                 tags$div(class="card-header","Credible Sources on This Topic"),
                 tags$div(class="card-body", style="padding:14px;",
                          tags$p(style="font-size:12px;color:#888;margin-bottom:16px;",
                                 paste0("This article scored ",fake_pct,"% fake. Here's how credible outlets cover the same topic.")),
                          if (has_arts) {
                            tagList(lapply(seq_len(min(nrow(ra),5)), function(i) {
                              art <- ra[i,]
                              tags$div(style="margin-bottom:14px;padding:12px;background:#f9f9f9;border-left:3px solid #28a745;border-radius:4px;",
                                       tags$a(href=art$url, target="_blank",
                                              style="font-weight:600;color:#1a1a2e;font-size:14px;text-decoration:underline;cursor:pointer;",
                                              art$title, tags$span(style="font-size:11px;color:#28a745;margin-left:6px;","↗ Read")),
                                       tags$div(style="font-size:11px;color:#666;margin-top:5px;font-weight:600;",
                                                paste(art$source,"•",format(art$published_at,"%b %d, %Y"))),
                                       if (!is.na(art$description) && nchar(art$description)>0)
                                         tags$p(style="font-size:12px;color:#555;margin-top:6px;margin-bottom:0;line-height:1.5;",
                                                str_sub(art$description,1,180), if(nchar(art$description)>180)"..." else "")
                              )
                            }))
                          } else {
                            tags$div(style="padding:16px;background:#fff9e6;border-radius:6px;border-left:3px solid #f0a500;",
                                     tags$p(style="margin:0;font-size:13px;color:#666;",
                                            tags$strong("No recent matches found.")," Search for this topic on: ",
                                            tags$a(href=paste0("https://abcnews.go.com/search?searchtext=",URLencode(res$topic_query)),    target="_blank",style="color:#1a1a2e;font-weight:600;text-decoration:underline;","ABC News ↗")," • ",
                                            tags$a(href=paste0("https://www.aljazeera.com/search/",URLencode(res$topic_query)),            target="_blank",style="color:#1a1a2e;font-weight:600;text-decoration:underline;","Al Jazeera ↗")," • ",
                                            tags$a(href=paste0("https://apnews.com/search?q=",URLencode(res$topic_query)),                 target="_blank",style="color:#1a1a2e;font-weight:600;text-decoration:underline;","AP News ↗")," • ",
                                            tags$a(href=paste0("https://www.reuters.com/site-search/?query=",URLencode(res$topic_query)), target="_blank",style="color:#1a1a2e;font-weight:600;text-decoration:underline;","Reuters ↗")
                                     )
                            )
                          }
                 )
        )
      },
      
      card(
        card_header("Headline Metadata Markers"),
        renderPlot({
          data.frame(
            Marker = c("Title Length (chars)","Exclamation Points","ALL CAPS Bursts"),
            Value  = c(res$metrics$title_length, res$metrics$excl_in_title, res$metrics$caps_in_title)
          ) |>
            ggplot(aes(x=reorder(Marker,Value),y=Value,fill=Marker)) +
            geom_col(width=0.55,show.legend=FALSE) + geom_text(aes(label=Value),hjust=-0.3,size=5,fontface="bold") +
            coord_flip() + scale_fill_manual(values=c("#1a1a2e","#e94560","#f0a500")) +
            scale_y_continuous(expand=expansion(mult=c(0,0.15))) +
            theme_minimal(base_size=13) + labs(x=NULL,y="Raw Count") + theme(panel.grid.minor=element_blank())
        }, height=200)
      ),
      
      card(
        card_header("About This Analysis"),
        div(style="padding:12px;font-size:13px;color:#555;line-height:1.8;",
            tags$ul(
              tags$li(strong("Model:")," Hybrid Random Forest trained on the ISOT dataset. Combines TF-IDF, headline metadata, and six scoreboard category counts. 99.73% accuracy on held-out test data."),
              tags$li(strong("Gauge:")," Predicted probability the article is fake. The scoreboard counts are actual model features, so higher counts directly push the gauge upward — scoreboard and gauge are coupled, not independent."),
              tags$li(strong("Red Flag Scoreboard:")," Rule-based counts across six rhetorical categories. These feed into the model AND explain the prediction simultaneously."),
              tags$li(strong("URL Fetch:")," Works on most open-access sites. Paywalled or bot-protected outlets return a specific error with suggestions for free alternatives."),
              tags$li(strong("Readability (Flesch-Kincaid):")," Higher = easier to read. Misinformation tends to score high because it targets broad audiences with simple sentences, even when the claims are extreme."),
              tags$li(strong("Sentiment Arc:")," Paragraph-level scoring. Escalating negativity toward the end is a known misinformation pattern that document-level averaging would flatten."),
              tags$li(strong("Highlights:")," Words from your article that belong to the six scoreboard categories, sorted longest-first to prevent shorter substrings from breaking multi-word phrase matching.")
            )
        )
      )
    )
  })
}



# 5. RUN
shinyApp(ui = ui, server = server)
