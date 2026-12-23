# RTI Citizen Assistant — Hybrid RAG

Developed for Nidigallu Sandeep's RTI project. The application is an educational document assistant, not a government service or legal adviser.

## MacBook setup (Python 3.12)

1. Extract the ZIP, open the **RTI_Citizen_Assistant** folder in VS Code and open its terminal.
2. Run these commands, one by one:

```bash
uv python install 3.12
uv python pin 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Use these commands from the project root (the folder containing app.py). Do not place source files inside .venv. If uv is already installed, you do not need to reinstall it. Use the activated environment and the commands above, not uv run, because the dependency list lives in requirements.txt.

3. Create your secret file:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
nano .streamlit/secrets.toml
```

Replace the placeholder with a **NEW** Groq key from https://console.groq.com/keys. Revoke any previously exposed key. Use Ctrl+O, Enter, Ctrl+X to save. Never commit or share this file. The default model is openai/gpt-oss-120b; confirm availability for your account at https://console.groq.com/docs/models. A Groq key is not a Google API key.

4. Get the source documents:

```bash
python download_data.py
ls data
```

The ZIP includes source links and a downloader, not the original PDFs. The government server may block automated downloads. If so use the links in data/README.md in your browser, save the files in data/, or copy your trainer's searchable PDFs there. The indexing script reads all PDFs in that directory. Check source dates and amendments.

5. Build local Qdrant:

```bash
python build.py
```

First run downloads the dense and sparse models (internet and free disk space required). When indexing completes, the RTI_qdrant_hybrid directory is created. No Qdrant server or Docker required. If changing PDFs, stop Streamlit first and run python build.py --rebuild (this replaces the old collection). Do not rebuild while Streamlit is accessing the local database.

6. Start the app:

```bash
streamlit run app.py
```

Open http://localhost:8501. Example: "What is the RTI application fee?" or "What is the time limit for RTI response?" The model can answer only from your indexed PDFs, and may make mistakes. Verify cited pages. Each question is retrieved independently; previous chat messages are displayed but not used as context.

## Architecture

PDF files → pypdf page extraction → 1000-character chunks, 200 overlap → MiniLM dense embeddings + BM25 sparse embeddings → local Qdrant collection → hybrid top-5 retrieval → grounded prompt → Groq LLM → answer + actual retrieved page excerpts.

| File | Purpose |
|---|---|
| app.py | Streamlit chat UI |
| rag.py | LLM, retrieval and chain |
| build.py | PDF preprocessing and hybrid indexing |
| settings.py | Shared model and collection configuration |
| download_data.py | Official PDF downloader with validation |
| requirements.txt | Python dependencies |
| .streamlit/secrets.toml.example | Secret template, no credentials |
| .streamlit/config.toml | Theme |
| data/README.md | Official source links |

## Troubleshooting

- File not found app.py: run ls and pwd. Open the extracted project folder.
- Missing module: activate .venv and run uv pip install -r requirements.txt.
- API authentication: verify a new key and restart Streamlit.
- Model not found: change GROQ_MODEL to an available Groq model.
- PDF has no text: use a searchable PDF or OCR.
- Qdrant path locked: stop other Streamlit or build.py processes.
- PDF download fails: manually download official documents.
- Hugging Face download fails: verify internet connection and retry.
- If you changed a secret or the index, restart Streamlit to clear cached resources.

## Deployment note
Local Qdrant persistence is intended for single-process use. To deploy on Streamlit Community Cloud, add Groq secrets in its settings, include source PDFs if authorized and generate or provide the index before launching the app. Cloud ephemeral storage may need rebuilding. For multi-instance production deployment use a persistent Qdrant server rather than local Qdrant.

## Verification
The ZIP was checked for Python syntax and archive integrity. Full installation, model downloads, live Groq calls, and retrieval quality require testing on your MacBook. No personal API key or generated Qdrant database is bundled.
