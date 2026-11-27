# Experimental Findings and Conclusion

The experiment evaluated four chunk sizes (128, 256, 512, and 1024 tokens) using 10 questions with known answer pages. Local embeddings were generated using Ollama's `nomic-embed-text:latest` model. Cosine similarity was used to retrieve the top three most relevant chunks.

All four configurations achieved a 100% Top-3 hit rate (10 out of 10 questions).

The 128-token configuration generated 32 chunks, while the 256-token configuration generated 20 chunks. The 512-token and 1024-token configurations each generated 10 chunks.

Although all configurations achieved the same retrieval hit rate, 256 tokens is selected as the practical default for this dataset. It provides a balance between retrieval granularity and the amount of context retained in each chunk, while generating fewer chunks than the 128-token configuration.

## Limitation

This experiment uses a small 10-page document and 10 evaluation questions. The results should not be generalized to larger or more complex documents without additional testing.
