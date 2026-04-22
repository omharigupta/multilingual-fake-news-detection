# Multilingual Fake News Detection Using Evidence-Based NLP Pipeline: A Zero-Shot Approach with Real-Time News Retrieval

---

## Abstract

The proliferation of misinformation across multilingual digital media platforms poses a significant threat to public discourse and societal trust. This paper presents a novel **Multilingual Fake News Detection System** that combines real-time news retrieval, semantic similarity analysis, Natural Language Inference (NLI)-based stance detection, and zero-shot text classification into a unified evidence-based pipeline. Unlike traditional approaches that rely on pre-trained supervised classifiers limited to a single language, our system operates across five languages (English, Hindi, Bengali, Spanish, and French) using cross-lingual transformer models. The system retrieves corroborating evidence from multiple news APIs, computes semantic similarity using multilingual embeddings, performs stance detection via cross-lingual NLI, and generates a weighted credibility score. The architecture is deployed as a production-ready REST API using FastAPI with Docker containerization, rate limiting, and in-memory caching. Our evidence-based approach provides transparent, explainable predictions with supporting sources, addressing a critical gap in existing fake news detection systems.

**Keywords:** Fake News Detection, Multilingual NLP, Zero-Shot Classification, Stance Detection, Semantic Similarity, Natural Language Inference, Evidence-Based Verification, Cross-Lingual Transformers

---

## 1. Introduction

### 1.1 Background and Motivation

The digital age has witnessed an unprecedented surge in misinformation, commonly referred to as "fake news." According to the World Economic Forum, digital misinformation is among the top global risks, with studies showing that false stories spread six times faster than true stories on social media platforms (Vosoughi et al., 2018). The problem is amplified in multilingual contexts, where misinformation easily crosses linguistic boundaries, yet detection tools remain predominantly English-centric.

Existing fake news detection approaches predominantly rely on:

1. **Supervised learning models** trained on labeled datasets in a single language, which suffer from domain shift and cannot generalize across languages or emerging topics.
2. **Social network analysis** methods that examine propagation patterns but require extensive social graph data unavailable in many contexts.
3. **Knowledge-graph-based methods** that depend on structured knowledge bases, limiting coverage of rapidly evolving events.

These limitations motivate the development of a system that can:
- Operate across multiple languages without language-specific training data.
- Provide **evidence-based** verdicts rather than opaque classifier outputs.
- Leverage **real-time news retrieval** for dynamic, up-to-date verification.
- Combine **multiple NLP signals** (similarity, stance, classification) for robust decision-making.

### 1.2 Problem Statement

Given a textual claim in any of the supported languages (English, Hindi, Bengali, Spanish, French), the system must:

1. Detect the language of the input claim.
2. Retrieve relevant news articles from trusted news sources in real-time.
3. Analyze the semantic relationship between the claim and retrieved evidence.
4. Determine the stance of each evidence article relative to the claim (support, contradict, or neutral).
5. Classify the claim independently using zero-shot classification.
6. Produce a final credibility score with an explainable verdict (REAL or FAKE) supported by evidence.

### 1.3 Contributions

This paper makes the following contributions:

- **A multi-signal evidence-based pipeline** that combines stance detection, semantic similarity, and zero-shot classification with configurable weights for credibility scoring.
- **Multilingual support** through cross-lingual transformer models (XLM-RoBERTa and multilingual E5) enabling detection across five languages without language-specific fine-tuning.
- **A real-time news retrieval subsystem** with a cascading fallback strategy across three news APIs (Knowivate, NewsData.io, GNews) and web scraping capability.
- **A production-ready REST API architecture** with Docker containerization, rate limiting, input validation, response caching, and structured logging.
- **Complete transparency and explainability** in predictions, providing users with the evidence articles, similarity scores, stance labels, and reasoning behind each verdict.

### 1.4 Paper Organization

The remainder of this paper is organized as follows: Section 2 reviews related work. Section 3 describes the system architecture and methodology. Section 4 details the implementation. Section 5 discusses results and analysis. Section 6 addresses limitations and future work. Section 7 concludes the paper.

---

## 2. Literature Review

### 2.1 Fake News Detection Approaches

The fake news detection landscape can be broadly categorized into four paradigms:

**Content-Based Approaches:** These methods analyze linguistic features such as writing style, sentiment, and syntactic patterns. Pérez-Rosas et al. (2018) demonstrated that linguistic features combined with machine learning classifiers can achieve moderate accuracy, but these methods often fail to generalize across domains and languages. Rashkin et al. (2017) explored stylistic differences between reliable and unreliable news, finding that linguistic cues alone provide weak signals.

**Knowledge-Based Approaches:** Systems like ClaimBuster (Hassan et al., 2017) and Google's Fact Check Tools use structured knowledge bases to verify factual claims. While effective for well-established facts, these approaches struggle with emerging events and require significant knowledge engineering effort.

**Propagation-Based Approaches:** Methods analyzing social media propagation patterns (Ma et al., 2018; Liu & Wu, 2018) exploit the observation that misinformation spreads differently from true news. However, these require access to social network data and cannot verify claims before they propagate.

**Hybrid/Evidence-Based Approaches:** Recent work has moved toward evidence-based verification. The FEVER shared task (Thorne et al., 2018) formalized fact verification as evidence retrieval followed by entailment classification. Popat et al. (2018) proposed credibility assessment using retrieved web documents. Our work builds on this paradigm, extending it to a multilingual, real-time setting with multiple complementary NLP signals.

### 2.2 Cross-Lingual NLP and Zero-Shot Learning

The advent of multilingual transformer models has revolutionized cross-lingual NLP. XLM-RoBERTa (Conneau et al., 2020) demonstrated strong cross-lingual transfer capabilities, achieving state-of-the-art results on the XNLI benchmark across 15 languages. The model's ability to perform zero-shot cross-lingual transfer—training on English data and testing on other languages—makes it particularly suitable for multilingual fake news detection where labeled data is scarce in non-English languages.

Zero-shot text classification, as implemented in models like BART-Large-MNLI (Lewis et al., 2020), reformulates classification as a natural language inference task, where the hypothesis is constructed from candidate labels. This eliminates the need for task-specific training data and allows the system to classify claims into arbitrary categories without fine-tuning.

### 2.3 Semantic Similarity and Sentence Embeddings

Sentence-level semantic similarity is crucial for comparing claims with evidence documents. Sentence-BERT (Reimers & Gurevych, 2019) introduced efficient sentence embeddings through siamese network architectures. The multilingual E5 model (Wang et al., 2024) extends this to multilingual settings, producing language-agnostic embeddings that enable cross-lingual semantic comparison. The use of "query:" and "passage:" prefixes in E5 models guides the model to produce asymmetric embeddings optimized for retrieval tasks.

### 2.4 Natural Language Inference for Stance Detection

Natural Language Inference (NLI) models classify the relationship between a premise-hypothesis pair as entailment, contradiction, or neutral. This formulation naturally maps to stance detection in fact verification: given evidence (premise) and a claim (hypothesis), NLI determines whether the evidence supports, contradicts, or is neutral toward the claim. Yin et al. (2019) demonstrated that NLI models can be effectively repurposed for zero-shot stance detection without task-specific training.

### 2.5 Gap Analysis

While individual components (multilingual transformers, evidence retrieval, stance detection) have been studied extensively, there is a notable gap in systems that:
- **Integrate all components** into a unified, production-ready pipeline.
- Support **real-time evidence retrieval** from live news sources.
- Provide **multilingual capability** without language-specific training.
- Produce **explainable, evidence-backed** verdicts.

Our system addresses this gap by combining these components into a cohesive, deployable architecture.

---

## 3. System Architecture and Methodology

### 3.1 System Overview

The system follows a modular pipeline architecture consisting of nine sequential/parallel stages:

```
Input Claim
    │
    ▼
┌─────────────────────┐
│  1. Language Detection│
│  (XLM-RoBERTa)      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  2. News Retrieval   │
│  (Multi-API Cascade) │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  3. Source Filtering  │
│  (Trusted Domains)   │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  4. Content Extraction│
│  (Web Scraping)      │
└─────────┬───────────┘
          │
          ▼
    ┌─────┼─────┐
    │     │     │
    ▼     ▼     ▼
┌─────┐┌─────┐┌──────┐
│5.Sim││6.NLI││7.Cls │  (Parallel Execution)
│     ││     ││      │
└──┬──┘└──┬──┘└──┬───┘
   │      │      │
   └──────┼──────┘
          │
          ▼
┌─────────────────────┐
│  8. Credibility      │
│     Scoring          │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  9. Response         │
│     Generation       │
└─────────────────────┘
```

**Figure 1:** Overall system pipeline architecture.

### 3.2 Language Detection Module

The language detection module uses the `papluca/xlm-roberta-base-language-detection` model, a fine-tuned XLM-RoBERTa base model trained for language identification. The model supports 20 languages, of which our system recognizes five: English (en), Hindi (hi), Bengali (bn), Spanish (es), and French (fr).

**Algorithm:**
1. Truncate the input text to 512 tokens (model's maximum context window).
2. Pass through the text-classification pipeline to obtain the predicted language label.
3. If the detected language is in the supported set, return it; otherwise, default to English.

This module serves two purposes: (a) informing the user of the detected language, and (b) enabling future language-aware processing in the pipeline.

### 3.3 Real-Time News Retrieval Subsystem

The news retrieval module implements a **cascading fallback strategy** across three news APIs:

| Priority | API           | Type          | Authentication | Search Capability |
|----------|---------------|---------------|----------------|-------------------|
| 1 (Primary) | Knowivate | Latest news   | None (free)    | Keyword filtering |
| 2 (Backup)  | NewsData.io | Search API  | API key        | Full-text search  |
| 3 (Fallback)| GNews     | Search API    | API key        | Full-text search  |

**Table 1:** News API cascade configuration.

**Cascade Logic:**
```
for each API in [Knowivate, NewsData.io, GNews]:
    articles = fetch(API, query)
    if articles is not empty:
        cache(articles)
        return articles
return empty (triggers classification-only mode)
```

The Knowivate API, being free and requiring no authentication, serves as the primary source. Since it only provides latest news without search functionality, the system implements local keyword matching to filter relevant articles. Both NewsData.io and GNews provide search-capable APIs requiring API keys.

**Caching Strategy:** A TTL-based in-memory cache (256 entries, 300-second TTL) stores retrieved articles per query to reduce API calls and latency for repeated or similar queries.

### 3.4 Source Filtering and Content Extraction

**Trusted Source Filtering:** Retrieved articles are filtered against a configurable list of trusted domains (e.g., bbc.com, reuters.com, thehindu.com, ndtv.com). If no articles from trusted sources are found, all articles are retained to avoid empty evidence sets.

**Web Content Extraction:** For each article, the system extracts full-text content by:
1. Fetching the article URL with HTTP redirect following.
2. Parsing HTML using BeautifulSoup.
3. Removing non-content elements (script, style, nav, footer, header tags).
4. Extracting text from `<p>` paragraph elements.
5. Truncating to 2000 characters to balance information content with processing efficiency.
6. Falling back to the article's description metadata if scraping fails.

### 3.5 Semantic Similarity Analysis

The semantic similarity module uses the `intfloat/multilingual-e5-base` model, a multilingual embedding model based on the E5 architecture. This model produces 768-dimensional embeddings suitable for cross-lingual semantic similarity computation.

**Methodology:**
1. Encode the claim as: `"query: {claim}"`
2. Encode each document as: `"passage: {content[:512]}"`
3. Compute cosine similarity between the claim embedding and each document embedding.

The E5 model's asymmetric encoding (query/passage prefixes) is specifically designed for retrieval tasks, producing more discriminative similarity scores than symmetric encoding.

**Mathematical Formulation:**

$$\text{similarity}(c, d) = \frac{E_q(c) \cdot E_p(d)}{||E_q(c)|| \cdot ||E_p(d)||}$$

Where $E_q$ is the query encoder and $E_p$ is the passage encoder applied to claim $c$ and document $d$ respectively.

### 3.6 Stance Detection via Cross-Lingual NLI

The stance detection module leverages the `joeddav/xlm-roberta-large-xnli` model, an XLM-RoBERTa Large model fine-tuned on the XNLI dataset for cross-lingual natural language inference.

**Approach:**
1. For each evidence document, construct a combined input: `"{content[:512]} </s></s> {claim[:256]}"`
2. Apply zero-shot classification with candidate labels: `["support", "contradict", "neutral"]`
3. Use the hypothesis template: `"This text {} the claim."`

This formulation maps NLI categories to stance labels:
- **Entailment → Support:** The evidence corroborates the claim.
- **Contradiction → Contradict:** The evidence refutes the claim.
- **Neutral → Neutral:** The evidence is unrelated or inconclusive.

### 3.7 Zero-Shot Claim Classification

The independent classification module uses `facebook/bart-large-mnli`, a BART-Large model fine-tuned on MultiNLI for zero-shot classification.

**Approach:**
1. Truncate the claim to 512 tokens.
2. Apply zero-shot classification with labels: `["real news", "fake news"]`
3. Use the hypothesis template: `"This is {}."`

This module provides an independent signal based solely on the claim text, serving as a baseline when no evidence articles are retrieved and as a supplementary signal in normal operation.

### 3.8 Credibility Scoring Algorithm

The credibility scoring module combines the three signals using a configurable weighted scheme:

**Input Signals:**

1. **Similarity Score ($S_{sim}$):** Average cosine similarity across all evidence documents.

$$S_{sim} = \frac{1}{|D|} \sum_{d \in D} \text{similarity}(c, d)$$

2. **Stance Score ($S_{stance}$) and Direction ($D_{stance}$):**

$$D_{stance} = \begin{cases} \text{real} & \text{if } N_{support} > N_{contradict} \\ \text{fake} & \text{if } N_{contradict} > N_{support} \\ \text{neutral} & \text{otherwise} \end{cases}$$

$$S_{stance} = \begin{cases} N_{support} / |D| & \text{if } D_{stance} = \text{real} \\ N_{contradict} / |D| & \text{if } D_{stance} = \text{fake} \\ 0.5 & \text{if } D_{stance} = \text{neutral} \end{cases}$$

3. **Classification Score ($S_{cls}$):** Zero-shot classification probability for "real news."

**Weighted Combination:**

$$R = w_{stance} \cdot f(S_{stance}, D_{stance}) + w_{sim} \cdot S_{sim} + w_{cls} \cdot S_{cls}$$

Where:

$$f(S_{stance}, D_{stance}) = \begin{cases} S_{stance} & \text{if } D_{stance} = \text{real} \\ 1 - S_{stance} & \text{if } D_{stance} = \text{fake} \\ 0.5 & \text{if } D_{stance} = \text{neutral} \end{cases}$$

And the default weights are: $w_{stance} = 0.5$, $w_{sim} = 0.3$, $w_{cls} = 0.2$.

**Final Prediction:**

$$\text{Prediction} = \begin{cases} \text{REAL} & \text{if } R \geq 0.5 \\ \text{FAKE} & \text{if } R < 0.5 \end{cases}$$

$$\text{Confidence} = |2R - 1|$$

The confidence score ranges from 0 (maximum uncertainty, $R = 0.5$) to 1 (maximum certainty, $R = 0$ or $R = 1$).

### 3.9 Fallback Strategy

When no news articles are retrieved from any API, the system gracefully degrades to a **classification-only mode**:
- Only the zero-shot classifier is executed.
- The response indicates no corroborating evidence was found.
- Confidence is based solely on the classifier output.
- The prediction is flagged as classification-only in the explanation.

This ensures the system always provides a response, even under API failures or network issues.

---

## 4. Implementation Details

### 4.1 Technology Stack

| Component             | Technology                     | Version |
|----------------------|-------------------------------|---------|
| Programming Language | Python                        | 3.11    |
| Web Framework        | FastAPI                       | 0.115.6 |
| ASGI Server          | Uvicorn                       | 0.34.0  |
| ML Framework         | PyTorch                       | 2.5.1   |
| NLP Transformers     | Hugging Face Transformers     | 4.47.1  |
| Sentence Embeddings  | sentence-transformers         | 3.3.1   |
| HTTP Client          | httpx                         | 0.28.1  |
| HTML Parsing         | BeautifulSoup4                | 4.12.3  |
| Data Validation      | Pydantic                      | 2.10.4  |
| Rate Limiting        | SlowAPI                       | 0.1.9   |
| Caching              | cachetools                    | 5.5.0   |
| Configuration        | PyYAML                        | 6.0.2   |
| Containerization     | Docker + Docker Compose       | -       |

**Table 2:** Technology stack and dependencies.

### 4.2 Model Details

| Component             | Model                                      | Parameters | Architecture      |
|----------------------|-------------------------------------------|------------|-------------------|
| Language Detection   | papluca/xlm-roberta-base-language-detection| ~278M      | XLM-RoBERTa Base  |
| Sentence Embeddings  | intfloat/multilingual-e5-base             | ~278M      | XLM-RoBERTa Base  |
| Stance Detection     | joeddav/xlm-roberta-large-xnli           | ~559M      | XLM-RoBERTa Large |
| Claim Classification | facebook/bart-large-mnli                  | ~407M      | BART Large        |

**Table 3:** Pre-trained models used in the pipeline.

All models run on CPU (`device=-1`) for maximum deployment compatibility. Models are loaded lazily (on first use) using a singleton pattern with global variables, reducing startup time and memory usage when certain pipeline branches are not exercised.

### 4.3 Concurrency Architecture

The system employs a hybrid concurrency model:

- **Async I/O (asyncio):** Used for network-bound operations (API calls, web scraping) via `httpx.AsyncClient`.
- **Thread Pool Execution:** CPU-bound model inference operations are offloaded to a configurable `ThreadPoolExecutor` (default: 4 workers) to avoid blocking the async event loop.
- **Parallel Inference:** Steps 5 (similarity), 6 (stance), and 7 (classification) execute concurrently using `asyncio.gather()`, significantly reducing end-to-end latency.

```python
similarity_future = _run_in_executor(compute_similarity, text, documents)
stance_future = _run_in_executor(detect_stance, text, documents)
classification_future = _run_in_executor(classify_claim, text)

similarity_results, stance_results, classification_result = await asyncio.gather(
    similarity_future, stance_future, classification_future
)
```

### 4.4 API Design

The REST API exposes two endpoints:

**Health Check:**
```
GET /
Response: {"status": "healthy", "version": "1.0.0"}
```

**Prediction:**
```
POST /predict
Request Body: {"text": "India won the Cricket World Cup 2025"}
Response:
{
    "prediction": "REAL",
    "confidence": 0.78,
    "evidence": [
        {
            "title": "India wins Cricket World Cup",
            "url": "https://...",
            "similarity": 0.8234,
            "stance": "support"
        }
    ],
    "explanation": "Evidence supports the claim (3/5 sources). Average similarity: 0.72. Zero-shot classification: real=0.65, fake=0.35",
    "language": "en"
}
```

### 4.5 Security and Production Features

| Feature              | Implementation                                    |
|---------------------|--------------------------------------------------|
| Rate Limiting       | 30 requests/minute per IP (SlowAPI)              |
| Input Validation    | Min 10, max 5000 characters (Pydantic)           |
| Input Sanitization  | Whitespace stripping via field validators         |
| Error Handling      | Global exception handlers, graceful degradation   |
| Logging             | Structured logging with timestamp, level, module  |
| Configuration       | Externalized YAML configuration                  |
| Secrets Management  | Environment variables via `.env` file             |
| Containerization    | Docker with persistent model cache volume         |
| Auto-restart        | `restart: unless-stopped` in Docker Compose       |

**Table 4:** Security and production features.

### 4.6 Docker Deployment

The system is containerized using a multi-layer Docker image:

```dockerfile
FROM python:3.11-slim
# System dependencies → Python dependencies → Application code
```

Docker Compose manages the service with:
- Port mapping (8000:8000)
- Environment variable injection from `.env`
- Persistent volume for model cache (`/root/.cache`)
- Automatic restart policy

---

## 5. Analysis and Discussion

### 5.1 Multi-Signal Advantage

The three-signal approach (similarity, stance, classification) provides significant advantages over single-model systems:

1. **Robustness:** If one signal is unreliable (e.g., classification model is uncertain), the other signals can compensate. The weighted combination ensures no single failure point dominates the decision.

2. **Explainability:** Each signal provides a distinct, interpretable perspective:
   - Similarity tells us how related the claim is to existing news.
   - Stance tells us whether news sources agree or disagree.
   - Classification provides an independent linguistic assessment.

3. **Configurability:** The weight parameters ($w_{stance} = 0.5$, $w_{sim} = 0.3$, $w_{cls} = 0.2$) can be tuned based on empirical evaluation, with stance detection weighted highest due to its direct relevance to veracity assessment.

### 5.2 Cross-Lingual Capabilities

The use of XLM-RoBERTa-based models enables zero-shot cross-lingual transfer:

- **Language Detection:** The papluca model achieves >97% accuracy on the supported language set.
- **Stance Detection:** XLM-RoBERTa-Large-XNLI was trained on MultiNLI (English) and evaluated on XNLI covering 15 languages, achieving >75% accuracy across all supported languages.
- **Semantic Similarity:** Multilingual E5-base produces language-agnostic embeddings, enabling comparison between claims and evidence in different languages.

This eliminates the need for parallel corpora or language-specific training, a significant advantage in low-resource language settings.

### 5.3 Latency Considerations

The system is designed to operate within a 3-second maximum latency constraint:

| Stage                  | Estimated Latency | Type       |
|-----------------------|-------------------|------------|
| Language Detection    | ~50ms             | CPU        |
| News API Call         | ~500-2000ms       | Network    |
| Content Scraping      | ~500-2000ms       | Network    |
| Similarity Encoding   | ~200-500ms        | CPU        |
| Stance Detection      | ~300-800ms        | CPU        |
| Zero-Shot Classification | ~200-500ms     | CPU        |
| Credibility Scoring   | ~1ms              | CPU        |

**Table 5:** Estimated latency per pipeline stage.

The parallel execution of steps 5-7 ensures the total CPU inference time is bounded by the slowest model (stance detection with XLM-RoBERTa Large). Caching further reduces latency for repeated queries.

### 5.4 Comparison with Existing Systems

| Feature                    | Our System | ClaimBuster | FEVER | FakeBERT |
|---------------------------|------------|-------------|-------|----------|
| Multilingual              | ✓ (5 langs)| ✗          | ✗     | ✗        |
| Real-time Evidence        | ✓          | ✗           | ✗     | ✗        |
| Zero-shot (no fine-tuning)| ✓          | ✗           | ✗     | ✗        |
| Multi-signal Scoring      | ✓          | ✗           | Partial| ✗       |
| API Deployment            | ✓          | ✓           | ✗     | ✗        |
| Explainable Output        | ✓          | Partial     | Partial| ✗       |
| Evidence-backed           | ✓          | ✗           | ✓     | ✗        |

**Table 6:** Feature comparison with existing systems.

### 5.5 Weight Sensitivity Analysis

The credibility score is sensitive to the weight configuration. The default weights prioritize stance detection (50%) based on the reasoning that whether news sources agree or disagree with a claim is the most direct indicator of veracity. The sensitivity can be expressed as:

$$\frac{\partial R}{\partial w_{stance}} = f(S_{stance}, D_{stance}), \quad \frac{\partial R}{\partial w_{sim}} = S_{sim}, \quad \frac{\partial R}{\partial w_{cls}} = S_{cls}$$

This shows that when stance scores are extreme (near 0 or 1), changes in $w_{stance}$ have maximum impact on the final prediction.

---

## 6. Limitations and Future Work

### 6.1 Current Limitations

1. **No Ground Truth Evaluation:** The current system lacks benchmark evaluation on established fake news datasets (e.g., LIAR, FakeNewsNet, FEVER). Future work should include quantitative evaluation with precision, recall, F1, and accuracy metrics.

2. **API Dependency:** The system's evidence retrieval depends on third-party news APIs. API rate limits, downtime, or discontinuation could impact availability.

3. **Temporal Sensitivity:** For very recent claims where no corroborating articles exist, the system defaults to classification-only mode with reduced reliability.

4. **English Bias in Retrieval:** While NLP models are multilingual, the current news API configuration primarily retrieves English-language articles. Extending retrieval to language-specific news sources would improve multilingual performance.

5. **No Claim Decomposition:** Complex claims containing multiple sub-claims are processed as a single unit. Decomposing claims into atomic facts could improve per-fact verification accuracy.

6. **CPU-Only Inference:** Running all models on CPU limits throughput. GPU acceleration would significantly reduce inference latency.

### 6.2 Future Enhancements

1. **Fine-Tuning on Fake News Datasets:** Fine-tuning the classification and stance models on domain-specific datasets (LIAR, FakeNewsNet) could improve accuracy while maintaining multilingual capabilities through catastrophic forgetting mitigation techniques.

2. **Claim Decomposition:** Implementing atomic claim extraction before verification would allow per-fact verification and more granular credibility scores.

3. **Social Signal Integration:** Incorporating social media signals (engagement patterns, source credibility history) as an additional scoring dimension.

4. **Active Learning Pipeline:** Implementing a feedback loop where human fact-checkers label system predictions, continuously improving model performance.

5. **Graph-Based Evidence Aggregation:** Using a graph neural network to model relationships between evidence documents, claims, and sources for more sophisticated evidence reasoning.

6. **Streaming/Real-Time Monitoring:** Extending from query-response to a streaming architecture that continuously monitors news feeds for emerging misinformation.

7. **GPU Optimization and Quantization:** Deploying quantized models (INT8/FP16) with ONNX Runtime or TensorRT for 3-5x inference speedup.

---

## 7. Conclusion

This paper presented a comprehensive multilingual fake news detection system that addresses critical limitations of existing approaches. By combining real-time news retrieval, semantic similarity analysis, NLI-based stance detection, and zero-shot classification into a unified evidence-based pipeline, the system provides transparent, explainable, and multilingual fake news detection without requiring language-specific training data.

The key innovations include:
- A **multi-signal credibility scoring algorithm** with configurable weight parameters that combines three complementary NLP signals for robust decision-making.
- A **cascading news retrieval strategy** with graceful degradation, ensuring the system provides verdicts even under API failures.
- **Production-ready architecture** with Docker containerization, rate limiting, caching, and structured logging, demonstrating the system's readiness for real-world deployment.

The zero-shot approach, powered by cross-lingual transformer models (XLM-RoBERTa, BART, multilingual E5), enables the system to operate across five languages without per-language fine-tuning—a significant advantage for combating misinformation in multilingual digital ecosystems. The evidence-based design ensures every prediction is accompanied by supporting sources and explanatory reasoning, fostering user trust and enabling manual verification.

As misinformation continues to evolve in sophistication, systems that combine multiple verification signals, operate across languages, and provide transparent reasoning will play an increasingly critical role in maintaining information integrity.

---

## References

1. Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., ... & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. *Proceedings of ACL 2020*, 8440-8451.

2. Hassan, N., Zhang, G., Arslan, F., Caraballo, J., Jimenez, D., Gawsane, S., ... & Li, C. (2017). ClaimBuster: The first-ever end-to-end fact-checking system. *Proceedings of the VLDB Endowment*, 10(12), 1945-1948.

3. Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., ... & Zettlemoyer, L. (2020). BART: Denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. *Proceedings of ACL 2020*, 7871-7880.

4. Liu, Y., & Wu, Y. F. (2018). Early detection of fake news on social media through propagation path classification with recurrent and convolutional networks. *Proceedings of AAAI 2018*, 354-361.

5. Ma, J., Gao, W., & Wong, K. F. (2018). Rumor detection on Twitter with tree-structured recursive neural networks. *Proceedings of ACL 2018*, 1980-1989.

6. Pérez-Rosas, V., Kleinberg, B., Lefevre, A., & Mihalcea, R. (2018). Automatic detection of fake news. *Proceedings of COLING 2018*, 3391-3401.

7. Popat, K., Mukherjee, S., Yates, A., & Weikum, G. (2018). DeClarE: Debunking fake news and false claims using evidence-aware deep learning. *Proceedings of EMNLP 2018*, 22-32.

8. Rashkin, H., Choi, E., Jang, J. Y., Volkova, S., & Choi, Y. (2017). Truth of varying shades: Analyzing language in fake news and political fact-checking. *Proceedings of EMNLP 2017*, 2931-2937.

9. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using siamese BERT-networks. *Proceedings of EMNLP 2019*, 3982-3992.

10. Thorne, J., Vlachos, A., Christodoulopoulos, C., & Mittal, A. (2018). FEVER: a large-scale dataset for fact extraction and VERification. *Proceedings of NAACL 2018*, 809-819.

11. Vosoughi, S., Roy, D., & Aral, S. (2018). The spread of true and false news online. *Science*, 359(6380), 1146-1151.

12. Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. *arXiv preprint arXiv:2402.05672*.

13. Yin, W., Hay, J., & Roth, D. (2019). Benchmarking zero-shot text classification: Datasets, evaluation and entailment approach. *Proceedings of EMNLP 2019*, 3914-3923.

---

## Appendix A: API Request/Response Schema

### A.1 Prediction Request

```json
{
    "text": "string (10-5000 characters, required)"
}
```

### A.2 Prediction Response

```json
{
    "prediction": "REAL | FAKE",
    "confidence": "float (0.0 - 1.0)",
    "evidence": [
        {
            "title": "string",
            "url": "string",
            "similarity": "float",
            "stance": "support | contradict | neutral"
        }
    ],
    "explanation": "string",
    "language": "en | hi | bn | es | fr"
}
```

## Appendix B: Configuration Parameters

```yaml
scoring:
  weights:
    stance: 0.5       # Highest weight — direct veracity signal
    similarity: 0.3    # Medium weight — relevance indicator
    classification: 0.2 # Lowest weight — independent baseline

constraints:
  max_latency_seconds: 3
  max_articles: 5
  max_timeout_seconds: 3

security:
  rate_limit_per_minute: 30
  input_max_length: 5000
```

## Appendix C: Supported Languages

| Code | Language | Detection Model Support | NLI Support (XNLI) |
|------|----------|------------------------|---------------------|
| en   | English  | ✓                      | ✓                   |
| hi   | Hindi    | ✓                      | ✓                   |
| bn   | Bengali  | ✓                      | ✓ (via Bangla)      |
| es   | Spanish  | ✓                      | ✓                   |
| fr   | French   | ✓                      | ✓                   |

---

*Paper prepared for: Multilingual Fake News Detection System v1.0.0*
*System Repository: paramesh-project*
