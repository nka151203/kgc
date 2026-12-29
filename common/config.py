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

# ---- labels per section (every method) ----
MULTI_LABEL = False  # False: one label per section, as the HKGC gold has (every changed section holds one
                     #   changed paragraph with one error_type), so the methods are scored on the
                     #   dataset's own task. Each method keeps its first label: WikiSTAR / diff_llm the
                     #   first the model wrote (prompts unchanged), KGC the label most findings give.
                     # True (--multi-label): every label the method gives (WikiSTAR's original setting);
                     #   outputs in a separate folder (<model>/multi_label/, KGC: <run>_multi/).
