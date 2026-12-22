"""RAG application logic for Scenario 21: Test Missing Context."""

from langchain_ollama import ChatOllama


FALLBACK_MESSAGE = (
    "Sorry, I could not find relevant information "
    "in the available documents."
)


def answer_question(question, retriever, llm):
    """Retrieve context and call the LLM only when context is available."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # Retrieve relevant documents from the vector database.
    documents = retriever.invoke(question)

    # Combine document text into one context string.
    context = "\n".join(
        doc.page_content
        for doc in documents
        if getattr(doc, "page_content", None)
    ).strip()

    # Do not call the LLM when retrieval provides no usable context.
    if not context:
        return FALLBACK_MESSAGE

    prompt = f"""Answer the question using only the context below.
If the answer is not present in the context, say that the information
is unavailable in the provided documents.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)
    answer = getattr(response, "content", "")

    # Also protect against an empty LLM response.
    if not isinstance(answer, str) or not answer.strip():
        return FALLBACK_MESSAGE

    return answer.strip()


def create_llm(model_name="llama3.2"):
    """Create a real Ollama chat model (not needed for mocked unit tests)."""
    return ChatOllama(model=model_name, temperature=0)
