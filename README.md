# DocuMind

DocuMind is a document-grounded question-answering app with a Streamlit UI, a
FastAPI backend, Sentence Transformers embeddings, FAISS, and Ollama.

## Run with Docker Compose

Requirements: Docker Engine or Docker Desktop with the Compose plugin, and
internet access for the initial model downloads.

1. Copy `.env.example` to `.env`.
2. From the project directory, run:

   ```sh
   docker compose up --build -d
   ```

3. Open [http://localhost:8501](http://localhost:8501).

On the first start, Compose pulls the configured Ollama model. The embedding
model is downloaded from Hugging Face when it is first needed. These downloads
can take a while; subsequent starts reuse the persisted model caches.
The application uses CPU embeddings, and the Docker image installs the
CPU-only PyTorch wheel rather than downloading CUDA runtime packages. The
first build may take longer on a slow connection; pip is configured to retry
large package downloads.

Compose stores uploaded files, processed chunks, and the FAISS index in the
`documind-data` volume. Ollama and Hugging Face model files are stored in their
own named volumes and survive container restarts and `docker compose down`.

Useful commands:

```sh
docker compose ps
docker compose logs -f
docker compose down
```

`docker compose down -v` also deletes the persisted documents, index, and model
caches; use it only when you intend to remove that data.

## Configuration

Set values in `.env` before starting Compose:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DOCUMIND_BIND_ADDRESS` | `127.0.0.1` | Host interface for the web UI port |
| `DOCUMIND_PORT` | `8501` | Host port for the web UI |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Ollama model to pull and use |

The API and Ollama ports are internal to the Compose network and are not
published to the host.

## Deployment and data safety

The default UI binding is local-only. For remote use, put the app behind a
TLS-enabled reverse proxy and authentication, then configure the host binding
and firewall accordingly. The app does not currently provide user
authentication, so do not expose it directly to the public internet.

Back up the `documind-data` volume regularly; it contains the uploaded
documents and searchable index. The Ollama model needs sufficient memory to
run, and the first-time model downloads require available disk space and
outbound internet access.
