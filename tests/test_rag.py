"""Pytest tests for Scenario 21: Test Missing Context."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag_app import FALLBACK_MESSAGE, answer_question


def test_missing_context_returns_fallback_and_does_not_call_llm():
    retriever = MagicMock()
    retriever.invoke.return_value = []

    llm = MagicMock()

    result = answer_question(
        "What are the rules of cricket?",
        retriever,
        llm,
    )

    assert result == FALLBACK_MESSAGE
    retriever.invoke.assert_called_once_with(
        "What are the rules of cricket?"
    )
    llm.invoke.assert_not_called()


def test_whitespace_only_context_returns_fallback_and_does_not_call_llm():
    retriever = MagicMock()
    retriever.invoke.return_value = [
        SimpleNamespace(page_content="     \n   ")
    ]

    llm = MagicMock()

    result = answer_question("What is Python?", retriever, llm)

    assert result == FALLBACK_MESSAGE
    llm.invoke.assert_not_called()


def test_llm_is_called_when_context_is_available():
    retriever = MagicMock()
    retriever.invoke.return_value = [
        SimpleNamespace(page_content="Python is a programming language.")
    ]

    llm = MagicMock()
    llm.invoke.return_value = SimpleNamespace(
        content="Python is a programming language."
    )

    result = answer_question("What is Python?", retriever, llm)

    assert result == "Python is a programming language."
    llm.invoke.assert_called_once()


def test_empty_llm_response_returns_fallback():
    retriever = MagicMock()
    retriever.invoke.return_value = [
        SimpleNamespace(page_content="Python is a programming language.")
    ]

    llm = MagicMock()
    llm.invoke.return_value = SimpleNamespace(content="   ")

    result = answer_question("What is Python?", retriever, llm)

    assert result == FALLBACK_MESSAGE
    llm.invoke.assert_called_once()


def test_empty_question_raises_value_error():
    retriever = MagicMock()
    llm = MagicMock()

    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_question("   ", retriever, llm)

    retriever.invoke.assert_not_called()
    llm.invoke.assert_not_called()
