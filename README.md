# LangExtract + Ollama — Local Extraction UI

A single `docker compose up --build` gives you:

| Container | Role |
|---|---|
| **ollama** | Local LLM server |
| **model-puller** | One-shot init: pulls `qwen3` then exits |
| **streamlit** | Web UI on port **8501** |

## Quick start

```bash
docker compose up --build
```

First run downloads the `qwen3` model (~4.7 GB), so give it a few minutes.  
Once you see `You can now view your Streamlit app`, open:

```
http://localhost:8501
```

Upload a `.txt` file → tweak the prompt → hit **Extract**.

## GPU support

Uncomment the `deploy` block in `docker-compose.yml` under the `ollama` service to enable NVIDIA GPU pass-through.

## Changing the model

Set a different model in the sidebar, or edit the `model-puller` command in `docker-compose.yml` to pre-pull a different one (e.g. `gemma2:2b`, `llama3.2`, `mistral`).

## Output

Extraction results are available as:

- **Table** — in the Streamlit UI
- **JSON** — downloadable
- **HTML visualization** — LangExtract's interactive annotation viewer
