# Lexica prompt fallback prototype

[Prompt.py](Prompt.py) contains replacement helpers for an existing Lexica prompt workflow. The helpers cover Ollama generation and rescoring with a fallback when the model call fails.

The usage notes at the bottom of the file show which calls to replace in the host app. Start with [PromptWritter-model](https://github.com/ViratDhama01/PromptWritter-model) for a standalone Streamlit example.
