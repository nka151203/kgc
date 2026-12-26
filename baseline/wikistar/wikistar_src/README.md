# Vendored WikiSTAR source

Files copied **unmodified** from the WikiSTAR repository
(tomhope-lab, MIT License, see `LICENSE` in this folder), paper:
*WikiSTAR: A System for Shedding Light on the Hidden History of Scientific
Wikipedia Articles* (2026), https://arxiv.org/abs/2607.12441

| File here | Original path in WikiSTAR | sha256 |
|---|---|---|
| `create_prompt.py` | `wiki_pipeline/prompts/create_prompt.py` | `ebfffbeed73c822851a01ada9021fc5c32d118066231d14af2857b5a7cf6ca58` |
| `parsers.py` | `wiki_pipeline/inference/parsers.py` | `aff2d1527d67db121e3a01d27ba15a8e12945fe4e01d3dfea103e896318543d0` |
| `taxonomy_original/taxonomy.csv` | `wiki_pipeline/prompts/taxonomy/taxonomy.csv` | `607f76fd08b4e925f921b9b3476c0533356b7efd2b6023f0bda38d75a587a29b` |
| `taxonomy_original/taxonomy_first_time.csv` | `wiki_pipeline/prompts/taxonomy/taxonomy_first_time.csv` | `b98a7523cbd25054f2f6953081bc5521c7a362b75da38aae4b5483b585e2e322` |

`__init__.py` is empty and was added only so the folder can be imported.

How they are used by `../run.py`:

- `create_prompt.py`: both prompt templates (`create_prompt`,
  `create_prompt_for_first_time_section`) are called as-is. Only the taxonomy
  passed to them differs: `../taxonomy/` holds the HKGC labels in the same CSV
  format.
- `parsers.py`: `parse_prompt` parses the model responses as-is.
- `taxonomy_original/`: the original scientific-edit taxonomy, kept for
  reference only (not used in the HKGC run).

Do not edit these files: the baseline's fairness rests on them staying
identical to the originals. Check with `sha256sum *.py taxonomy_original/*`.
