# arxiv-mini-rag

A small RAG prototype: ask a question about recent arXiv abstracts and get an
answer with citations. Python standard library only; the LLM runs locally with Ollama.

arXiv API → BM25 ranking → prompt with top 3 abstracts → local LLM

## Run

Needs Python 3.9+ and [Ollama](https://ollama.com).

    ollama pull llama3.2:3b
    python3 rag.py "How is motor imagery decoded?" --topic "brain-computer interface"

Add `--search-only` to see the retrieved papers without an LLM.

## Example

Excerpt of an answer from `llama3.2:3b`:

> The provided sources do not explicitly state how motor imagery is decoded.
> However, [1] mentions that a comprehensive comparative analysis of six
> different models was performed to classify motor-imagery EEG signals, and
> that the hybrid CNN-LSTM model achieved superior performance.

Source [1]: [Motor Imagery EEG Signal Classification Using Machine Learning for Brain-Computer Interfaces](http://arxiv.org/abs/2612.25547v1)

Results change as new papers appear on arXiv.

## Test

    python3 -m unittest -v

## Limitations

- Keyword search only, so synonyms and word variations are missed.
- Reads abstracts, not full papers.
- Citations are requested from the model but not verified.
- No retrieval or answer-quality evaluation yet.

## Roadmap (planned)

- [ ] Retrieval evaluation set
- [ ] Embeddings and hybrid search
- [ ] FastAPI service with Docker
- [ ] Authentication and rate limiting
- [ ] Monitoring and deployment