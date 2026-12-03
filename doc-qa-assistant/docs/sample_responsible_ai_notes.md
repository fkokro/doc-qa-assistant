# Responsible AI – Working Notes (sample document)

This is a starter document so the app works immediately. Replace or add your own PDFs, text or
Markdown files in the docs/ folder, then re-run `python -m rag.ingest`.

## Fairness
Fairness means an AI system should not produce systematically worse outcomes for particular groups
of people. Teams check fairness by slicing evaluation metrics by group (for example by region, age
band or customer segment) and looking for large gaps. Common mitigations include rebalancing training
data, adjusting decision thresholds per group, and removing proxy features that leak protected
attributes.

## Transparency and explainability
Users and reviewers should be able to understand why a system produced an output. For a retrieval
system this means showing which source passages were used. For predictive models it can mean feature
importance, SHAP values, or simple surrogate models.

## Hallucination and grounding
Large language models can generate fluent text that is not true. Grounding the model in retrieved
documents and instructing it to answer only from that context reduces hallucination. A trustworthy
system should say "I don't know" when the documents do not contain the answer, rather than guessing,
because a confident wrong answer is more harmful than an honest refusal.

## Privacy and security
Do not send sensitive personal data to external model APIs without approval. Strip or mask personal
identifiers before indexing documents, keep API keys out of source code (use environment variables),
and log prompts and responses so issues can be audited.

## Monitoring
After deployment, track answer quality over time: retrieval hit rate, groundedness scores, refusal
rate, latency and cost per query. Re-run the evaluation set whenever documents, prompts or models
change, the same way a data scientist back-tests a forecasting model after retraining.
