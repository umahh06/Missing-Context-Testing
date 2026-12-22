# Scenario 21 – Test Missing Context in RAG

This project demonstrates how to prevent an LLM call when a RAG retriever
returns no usable context.

## Project structure

```text
scenario21_missing_context/
├── rag_app.py
├── requirements.txt
├── README.md
└── tests/
    └── test_rag.py
```

## 1. Create and activate a virtual environment (Windows CMD)

```cmd
python -m venv venv
venv\Scripts\activate
```

## 2. Install dependencies

```cmd
pip install -r requirements.txt
```

The tests use `unittest.mock.MagicMock`; they do not require a running Ollama
server or ChromaDB instance.

## 3. Run the tests

From the project root folder:

```cmd
python -m pytest -v
```

The tests cover:

1. Empty retrieval returns the fallback and does not call the LLM.
2. Whitespace-only retrieved text returns the fallback and does not call the LLM.
3. Valid context causes the LLM to be called.
4. An empty LLM response is handled with a fallback.
5. An empty question is rejected.

## 4. Optional: connect to Ollama

Install and run Ollama separately, then download a chat model:

```cmd
ollama pull llama3.2
```

`create_llm()` in `rag_app.py` creates the Ollama chat model. In a real
application, pass your actual retriever and `create_llm()` to
`answer_question()`:

```python
from rag_app import answer_question, create_llm

# retriever should be your configured ChromaDB/LangChain retriever.
llm = create_llm()
answer = answer_question("What is Python?", retriever, llm)
print(answer)
```

The unit tests intentionally mock the retriever and LLM so they are fast,
repeatable, and independent of external services.
