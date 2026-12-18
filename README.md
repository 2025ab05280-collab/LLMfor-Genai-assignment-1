# Regulatory Compliance LLM

An assignment project exploring continual pretraining (CPT) and QLoRA instruction fine-tuning of Qwen2.5-0.5B on financial-regulation text. This repository contains a small Streamlit interface for experimenting with a saved CPT checkpoint and LoRA adapter.

**Research demo:** generated answers and citations can be wrong. Verify every claim against the relevant primary source; do not use this as a compliance authority.

## Revised dataset and rerun status

The [revised notebook](notebooks/Assignment_1A_revised_unexecuted.ipynb) and [preparation code](revised/) are provided for a new run on the 594-pair machine-screened subset. This notebook has **not been executed** on that subset. The existing metrics below describe the original 1,332-pair run only. The revised subset requires source review: 120 of 594 responses begin with the same two-word prefix, and sampled answers include source-like wording and citation questions. Its corpus, JSONL, review worksheet and dependencies are provided in the reviewed package in the shared Drive folder; the public repository does not include those data files. Extract the package into the notebook's configured Drive path before running. A CUDA GPU and sufficient persistent storage are required.

## Training and evaluation

The [executed training notebook](notebooks/Assignment_1A_clean_run.ipynb) contains the fresh training and evaluation outputs. It reuses a prepared corpus and instruction dataset; extraction, cleaning, packing and instruction-data creation are recorded in the [historical source notebook](notebooks/Assignment_1A_source.ipynb). The source notebook also contains earlier runs, duplicate cells and unfinished inference placeholders; use the fresh notebook for the results reported below. The [Colab copy](https://colab.research.google.com/drive/1HEVdXUDA7SqJjuG-7Vo8oOolyScfBQp2) and its required files require Drive access.

The fresh CPT run completed 619 optimizer steps. The requested 5% warmup was skipped by the installed Transformers version, as shown in the notebook output. Held-out domain perplexity fell from 13.622 to 8.654. Adapter B training completed 201 steps; on 50 held-out pairs, ROUGE-L F1 increased from 0.120 to 0.170 and number recall from 0.042 to 0.187. These limited metrics do not establish factual correctness. The model produced incorrect regulatory claims in qualitative tests, and one of three general-knowledge prompts showed degradation.

The live demonstration used the recovered CPT checkpoint at step 618 together with an adapter from an earlier run because the fresh final checkpoint and adapter had not synced. Its results can therefore differ from the notebook's final evaluation.

## Run the app locally

Use Python 3.11 or 3.12 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The model weights and datasets are not included. Obtain a compatible CPT checkpoint and adapter from your authorized Drive storage and place them in this structure:

```text
model/
  checkpoints/cpt_final/   # model.safetensors, config, tokenizer files
  adapters/adapter_b/      # adapter_model.safetensors, adapter config, tokenizer files
```

Alternatively, set `ASSIGNMENT_MODEL_DIR` to the directory containing `checkpoints/` and `adapters/`. The adapter should be paired with the CPT checkpoint used for its training. The app reports an error if the files are absent.

```bash
streamlit run app.py
```

Loading on CPU may take time and responses can be slow. CUDA or Apple Silicon MPS is used when available. The hosted Colab demo is temporary and stops when its runtime disconnects.

## Repository contents

- `app.py` — Streamlit chat interface and model loading.
- `requirements.txt` — Python dependencies.
- `notebooks/` — executed fresh run and historical preprocessing/source notebook, including outputs. The fresh repository copy omits temporary chat-launch and diagnostic cells.
- The corpus, datasets, checkpoints and other generated artifacts remain in Drive; they are not committed here.
