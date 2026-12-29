"""
Settings shared by every CDC method (baselines/wikistar, baselines/diff_llm,
kgc): one value for all of them, so that they stay comparable. Method-specific
hyperparameters are elsewhere (kgc/config.py).
"""

# ---- LLM requests (common/llm.py ChatLLM) ----
THINKING = "off"     # "off": every request asks the model not to think
                     #   ("chat_template_kwargs": {"enable_thinking": false}, vLLM / SGLang chat templates
                     #   of Qwen3-style models);
                     # "on": the same field set to true;
                     # "server": no field sent, the server's default (APIs that reject the field)
