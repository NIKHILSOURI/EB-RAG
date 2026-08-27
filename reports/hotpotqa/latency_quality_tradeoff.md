# Latency Quality Tradeoff

| Dataset | Model | Recall@10 | EM | F1 | AvgTotalMs | F1_over_log(1+LatencyMs) |
| --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | Dense baseline | 0.74525 | 0.3025 | 0.4341143995877016 | 1407.9267945499084 | 0.0598730290187202 |
| HotpotQA | Classical projection | 0.779 | 0.326 | 0.4719259894434557 | 1357.0808367497802 | 0.06541963578698723 |
| HotpotQA | quantum_dm_rag | 0.7915 | 0.331 | 0.4747580504740483 | 1360.1810487494176 | 0.0657914278934753 |
