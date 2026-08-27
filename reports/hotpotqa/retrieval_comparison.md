# Retrieval Comparison

| Model | Dataset | Recall@10 | MRR@10 | nDCG@10 | Precision@10 | HitRate@10 | CandidatePoolN | FinalTopK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | HotpotQA | 0.74525 | 0.8352845238095234 | 0.6916159571955278 | 0.14904999999999693 | 0.962 | 50 | 10 |
| Classical projection | HotpotQA | 0.779 | 0.8571573412698409 | 0.7273426266248723 | 0.15579999999999677 | 0.964 | 100 | 10 |
| quantum_dm_rag | HotpotQA | 0.7915 | 0.8652071428571422 | 0.7381746770074122 | 0.15829999999999672 | 0.974 | 100 | 10 |
