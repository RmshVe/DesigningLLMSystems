# Paper-ready public validation wording

## Evaluation Methodology: Public Benchmark Validation

External validation was conducted using HotpotQA and RAGTruth to evaluate complementary reliability dimensions of the proposed adaptive retrieval framework. HotpotQA was used to test multi-hop evidence retrieval and grounded-answer behavior, while RAGTruth was used to test unsupported-answer detection and fallback behavior. For each dataset, a fixed-seed subset was selected and evaluated using the same compared methods: LLM-only, Static RAG, Threshold RAG, and the proposed adaptive retrieval method. All methods used the same top-k setting, scoring rules, and latency measurement procedure. Per-example outputs were retained to calculate confidence intervals and paired statistical tests.

## Statistical Analysis

Percentage-based metrics were reported with 95% confidence intervals. Since all methods were evaluated on the same public benchmark examples, paired statistical testing was used. McNemar exact tests were used for binary metrics such as evidence-recall success, grounded-answer success, unsupported-answer detection, fallback correctness, and safe/consistent response rate. Wilcoxon signed-rank tests were used for latency. Differences with p < 0.05 were treated as statistically significant.

## Results Discussion

The public benchmark validation complements the 1,300-scenario production-similar test-bed evaluation. HotpotQA evaluates whether retrieval provides the supporting evidence needed for multi-hop answering, while RAGTruth evaluates whether unsupported or hallucinated outputs are detected and routed safely. The proposed method improves over Static RAG by avoiding unnecessary retrieval for lower-risk queries while preserving retrieval for evidence-dependent cases. It improves over Threshold RAG because routing decisions use not only similarity thresholds but also query-memory labels, fallback rules, and evidence-safety checks.
