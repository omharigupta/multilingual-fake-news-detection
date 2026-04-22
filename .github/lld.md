# Low Level Design

## Modules

language/detector.py
retrieval/news_api.py
retrieval/scraper.py
similarity/embedder.py
stance/xnli_model.py
classification/zero_shot.py
scoring/credibility.py
pipeline/orchestrator.py

## Core Flow

process(text):
    language = detect_language(text)
    articles = search_news(text)
    filtered = filter_sources(articles)
    docs = extract_content(filtered)
    similarity = compute_similarity(text, docs)
    stance = compute_stance(text, docs)
    classification = classify(text)
    score = compute_credibility(similarity, stance, classification)
    return result