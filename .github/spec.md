# Multilingual Fake News Detection System (Pretrained Only)

## Objective
Build a real-time fake news detection system using:
- Pretrained open-source models
- Evidence-based verification
- Multilingual support (5–6 languages)

## Supported Languages
- English (en)
- Hindi (hi)
- Bengali (bn)
- Spanish (es)
- French (fr)

## Features
- Language detection
- News search (Indian-focused APIs)
- Source filtering
- Content extraction
- Semantic similarity matching
- Stance detection (support / contradict / neutral)
- Zero-shot classification
- Credibility scoring
- Explainable output

## Input
{
  "text": "news content"
}

## Output
{
  "prediction": "REAL | FAKE",
  "confidence": 0.0-1.0,
  "evidence": [],
  "explanation": ""
}

## Constraints
- No model training
- Use only pretrained open-source models
- Latency < 3 seconds
- Max 5 articles per request
- Local deployment