# Qwen3-VL local OpenAI-compatible endpoint fix

## Diagnosis

The original configuration called:

```text
http://127.0.0.1:8000/v1/chat/completions
```

The confirmed local llama.cpp server advertises the model on port `8080`, so
this repacked source changes the default `configs/pipeline.local-qwen.yaml` to:

```text
http://127.0.0.1:8080/v1/chat/completions
```

`Connection refused` at the old URL meant the operating system found no process
listening on `127.0.0.1:8000`. That failure happened before HTTP payload
validation and before the server checked the model name.

The original pipeline is only an HTTP client. It does not start or load Qwen.

The bundled MMMU-Pro client defaults to port `8080`, which is also the default
port of `llama-server`. vLLM normally exposes its OpenAI-compatible server on
port `8000`.

## 1. Find the actual listener

```bash
ss -ltnp | grep -E ':(8000|8080)\b' || true

curl --fail --show-error http://127.0.0.1:8000/v1/models | python -m json.tool
curl --fail --show-error http://127.0.0.1:8080/v1/models | python -m json.tool
```

Use the URL that returns JSON.

## 2A. llama.cpp / GGUF / Q8_0

A typical server command is:

```bash
llama-server \
  -hf Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF:Q8_0 \
  --host 127.0.0.1 \
  --port 8080 \
  --alias Qwen3-VL-30B-A3B-Instruct
```

For local files, use the model and multimodal-projector files supplied by the
same GGUF release:

```bash
llama-server \
  -m /path/to/Qwen3VL-30B-A3B-Instruct-Q8_0.gguf \
  --mmproj /path/to/the-matching-mmproj.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --alias Qwen3-VL-30B-A3B-Instruct
```

Then use `configs/pipeline.local-qwen.llamacpp.yaml`.

## 2B. vLLM / Hugging Face weights

```bash
vllm serve "Qwen/Qwen3-VL-30B-A3B-Instruct" \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name Qwen3-VL-30B-A3B-Instruct
```

Then use `configs/pipeline.local-qwen.vllm.yaml`.

The `--served-model-name` alias is optional when the YAML uses the server's
exact advertised ID, normally `Qwen/Qwen3-VL-30B-A3B-Instruct`.

## 3. Probe the endpoint before the full pipeline

From the project root:

```bash
python scripts/probe_qwen_openai_endpoint.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model auto \
  --image /path/to/a/test.png \
  --disable-thinking
```

For vLLM, change the port to `8000`.

The probe first calls `GET /v1/models`, selects the server-advertised model ID,
and then sends one multimodal `POST /v1/chat/completions` request.

## 4. Apply the client patch

From the project root:

```bash
patch -p0 < /path/to/openai_qwen_vlm_fix.patch
```

If the patch file is beside the replacement file, direct replacement is also
valid:

```bash
cp /path/to/qwen_api_fix/aicup_pipeline/vlm.py aicup_pipeline/vlm.py
```

The patched client adds:

- one-time `GET /v1/models` health check;
- automatic single-model ID resolution;
- clear connection and HTTP error messages;
- connection/read timeout separation;
- bounded request retries;
- optional `enable_thinking=false`;
- a proper system message requesting JSON-only output.

## 5. Run only the failed stage first

```bash
python -m aicup_pipeline.cli run \
  --config configs/pipeline.local-qwen.llamacpp.yaml \
  --stages 03_quality_gate
```

Use the vLLM config filename for a vLLM server. Cached dependency stages will
be reused when their fingerprints match.

## Notes

- `api_key: EMPTY` is normal for a local server with no configured API key.
- A model-ID mismatch is a separate problem from connection refusal. Always
  inspect `GET /v1/models` and use its exact `data[].id`, or configure an alias.
- If the server starts and then exits, inspect the server terminal for GPU/RAM,
  model-file, or multimodal-projector errors.
- The original 180-second timeout may be too short for a large Q8_0 model on a
  workstation. The supplied configs use 900 seconds for diagnosis.
- The shell prompt shows both a virtualenv and a Conda environment. That is not
  the cause of `ECONNREFUSED`, but running the model server and pipeline client
  in separate, clean environments reduces dependency conflicts.
