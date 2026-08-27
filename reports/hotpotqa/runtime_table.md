# Runtime Table

| Model | Dataset | AvgRetrievalMs | AvgRerankMs | AvgGenerationMs | TotalWallMs | NumQueries | EmbeddingModel | GeneratorModel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | HotpotQA | 14.740411049846443 | 0.0 | 1393.186383500062 | 2815853.589099817 | 2000 | sentence-transformers/all-MiniLM-L6-v2 | llama3.2:3b |
| Classical projection | HotpotQA | 16.915170299711463 | 1.6470269500059658 | 1340.1656664500688 | 2714161.67349956 | 2000 | sentence-transformers/all-MiniLM-L6-v2 | llama3.2:3b |
| quantum_dm_rag | HotpotQA | 23.184913899611274 | 8.02839969998604 | 1336.9961348498064 | 2720362.097498848 | 2000 | sentence-transformers/all-MiniLM-L6-v2 | llama3.2:3b |
