# Architecture Decisions

## 1. Pretrained Models Only
Reason:
- No training cost
- Faster implementation
- Reproducibility

## 2. Multilingual-first Design
Using multilingual transformer models avoids translation errors.

## 3. Evidence-based Verification
Combining ML predictions with real-world news improves reliability.

## 4. Use NLI for Stance Detection
Pretrained Natural Language Inference models provide:
- support
- contradiction
- neutral

## 5. Limit Articles to 5
Improves latency and reduces noise.

## 6. Hybrid Scoring
Final decision combines:
- similarity score
- stance score
- classification score