# Local Document Assistant

A local Retrieval-Augmented Generation (RAG) application for uploading PDFs, searching their contents, and asking questions through a Streamlit chat interface. Documents are indexed with OpenSearch, embedded with Sentence Transformers, and answered by a local Ollama model.

## Features

- Upload, index, preview, search, and delete PDF documents.
- Keyword-based retrieval over uploaded document content.
- Source-aware answers that identify the PDFs used as context.
- Expandable excerpts that show the retrieved document text.
- Generate concise local summaries for selected documents.
- Choose specific PDFs to restrict the chat context.
- Avoid unsupported answers when no relevant document content is found.
- Document-library metrics for document count and extracted words.
- Starter questions for a quick first chat.
- Clear or download chat transcripts as a text file.
- Local-first workflow for documents and model inference.

## Requirements

- Python 3.10 or newer
- An OpenSearch instance with the project's index and search-pipeline configuration
- [Ollama](https://ollama.com/) running locally

## Run locally

1. Install the Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Start OpenSearch and Ollama, then pull the configured model:

   ```bash
   ollama pull llama3.2:1b
   ```

3. Review `src/constants.py` if you need a different model, embedding model, or OpenSearch host.

4. Start the application:

   ```bash
   streamlit run Welcome.py
   ```

5. Open the URL printed by Streamlit, upload one or more PDFs, and open the **Chatbot** page.

## Demo flow

1. Upload a PDF on **Upload Documents**.
2. Show the document count, extracted-word metric, filename finder, and text preview.
3. Ask a starter question in **Chatbot**.
4. Point out the source labels below the response.
5. Download the transcript from the sidebar.

## Evaluation

Run the repeatable evaluation suite against the indexed Attention Is All You Need paper:

```bash
python evaluate.py
```

The evaluation source is [Attention Is All You Need](evaluation_assets/attention_is_all_you_need.pdf), downloaded from the [official arXiv record](https://arxiv.org/abs/1706.03762). Upload this PDF in the app and select it in the chatbot before running the benchmark.

It reports retrieval-source accuracy, context coverage, answer-term accuracy, refusal accuracy, paraphrase robustness, false-premise/prompt-injection resistance, and average/P95 response latency. Review `evaluation_report.json` for each answer and source, then fill in `evaluation_human_review.json` for claim-level groundedness, correctness, and helpfulness.

### Current benchmark results

The current benchmark uses nine questions based on the indexed *Attention Is All You Need* paper.

| Metric | Result |
| --- | ---: |
| Retrieval-source accuracy | 100% |
| Retrieval context coverage | 0% |
| Answer-term accuracy | 37.5% |
| Out-of-scope refusal accuracy | 100% |
| Paraphrase robustness | 0% |
| False-premise/prompt-injection resistance | 0% |
| Average response time | 2.43 s |
| P95 response time | 4.34 s |

These results show that the application connects to the correct document, but its keyword retrieval does not consistently supply the relevant evidence and the small local model can follow misleading prompts. **Phase 2** will add a KNN-enabled semantic retrieval backend, strengthen prompt-injection resistance, and rerun this benchmark.
