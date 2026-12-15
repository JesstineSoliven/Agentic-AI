"""Chat model selection: local Ollama by default, OpenAI when USE_OPENAI=true."""

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from . import config


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    if config.USE_OPENAI:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=config.OPENAI_MODEL)   # reads OPENAI_API_KEY from the environment
    from langchain_ollama import ChatOllama
    return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0)
