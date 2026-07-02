# Grainger Applied ML Assignment

## What It Does

This project audits **Exact (`E`)** relevance labels from the [Amazon ESCI Shopping Queries Dataset](https://github.com/amazon-science/esci-data) for three queries:

- `aa batteries 100 pack`
- `kodak photo paper 8.5 x 11 glossy`
- `dewalt 8v max cordless screwdriver kit, gyroscopic`

For every query/product pair labeled `E`, a local Gemma model (served through Ollama) checks whether the product genuinely satisfies the _exact_ wording of the query. When it doesn't, the model rewrites the query so it truly matches the product. The output is a table of `query_id`, `product_id`, whether the original `E` label held up, and a corrected query when it didn't.

## Setup

### 1. Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for the virtual environment — if you don't have it yet:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
  (macOS/Linux; on macOS you can also `brew install uv`, on Windows use `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`). Restart your terminal, then confirm with `uv --version`. Full options are in the [official install docs](https://docs.astral.sh/uv/getting-started/installation/).
- [Ollama](https://ollama.com) installed

### 2. Create and activate the virtual environment

```bash
uv venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
uv pip install -r requirements.txt
```

`requirements.txt` pins `pandas==3.0.3` and `pydantic==2.13.4`, plus the `ollama` client package.

> **Why `uv pip` and not plain `pip`?** `uv venv` does not install `pip` into the environment by default. Since `.venv/bin` has no `pip` executable, running a bare `pip install` after activating the environment silently falls through to whatever `pip` is next on your `PATH` (often your global/system Python) and installs there instead of into `.venv`. `uv pip install` talks directly to the `.venv` environment, so it always lands in the right place.

### 4. Pull and verify the Gemma model

Make sure the Ollama app/service is running, then:

```bash
ollama pull gemma4:12b
ollama run gemma4:12b   # optional smoke test - chat with it directly, Ctrl+D to exit
```

This is the exact model tag the notebook calls through `ollama.chat(model="gemma4:12b", ...)`.

## Run

Open [Grainger_Assignment.ipynb](Grainger_Assignment.ipynb) in VS Code (or Jupyter), select the `.venv` environment as the kernel, and **Run All**.

- If VS Code prompts you to install `ipykernel` into `.venv`, accept it — it's required to run notebooks but isn't listed in `requirements.txt`.
- The dataset-building cells in Step 1 are commented out and reference paths from the raw ESCI parquet files on my machine; they're kept for provenance only. The repo already includes the filtered [grainger_example.csv](grainger_example.csv), so Step 1 can stay commented and execution can start from Step 2.

Optional headless equivalent (requires `pip install jupyter` first):

```bash
jupyter nbconvert --to notebook --execute --inplace Grainger_Assignment.ipynb
```

## Approach Summary

1. **Filter** — merge the ESCI `examples` and `products` tables, keep rows for the three target queries labeled `E`, and export to `grainger_example.csv`.
2. **Judge** — for each row, prompt `gemma4:12b` with a role-primed system prompt (few-shot positive/negative examples, XML-delimited sections) and a Pydantic schema (`EvaluationResult`) that forces a structured `{meets_spec, query_rewrite}` JSON response.
3. **Aggregate** — collect `query_id`, `product_id`, `is_accurate`, and `query_rewrite` for every row into one DataFrame.

## Where Results Live

The processed output is held in the `output_df` DataFrame inside the notebook's kernel session; the last cell only prints `output_df.head(10)` — nothing is written to disk by default. To keep results after the kernel shuts down, add this right after `output_df = run(df_examples_products_filtered)`:

```python
output_df.to_csv("results.csv", index=False)
```

## AI Usage

The design and decisions in this solution are my own. Specifically:

**What I owned:**

- Designed the overall logic and architecture, and selected the method and model used to reach the goal.
- Experimented across approaches and models to compare performance and chose the final design based on results.
- Wrote the initial rough drafts, developed and debugged against a single
  row before scaling to the full dataset.
- Made the data-handling decisions — e.g. using pandas to produce a filtered CSV rather than carrying the original files, to save memory.

**Where I used AI:**

- Converting my rough draft into modular functions I could apply across the dataset.
- Implementing refinements I specified — e.g. I decided to add try/except handling so a single failure wouldn't halt the run, and had it applied
  across the function.
- Generating the requirements.txt and README, and formatting and techninal review of DOCUMENTATION.md, whose corrections I verified.
