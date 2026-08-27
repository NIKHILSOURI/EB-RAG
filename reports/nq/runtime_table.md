# Runtime Table

| Model | Dataset | AvgRetrievalMs | AvgRerankMs | AvgGenerationMs | TotalWallMs | NumQueries | EmbeddingModel | GeneratorModel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | Natural Questions | 10.196824099992227 | 0.0 | 1864.1937053498839 | 3748781.0588997486 | 2000 | sentence-transformers/all-MiniLM-L6-v2 | llama3.2:3b |
| Classical projection | Natural Questions | 13.092037850401539 | 1.3485036002239212 | 1523.7239640000687 | 3073632.003700945 | 2000 | sentence-transformers/all-MiniLM-L6-v2 | llama3.2:3b |
| quantum_dm_rag | Natural Questions | 18.21634350016393 | 7.144594550161855 | 1812.4676187997527 | 3661367.9245998375 | 2000 | sentence-transformers/all-MiniLM-L6-v2 | llama3.2:3b |
