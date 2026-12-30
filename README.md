# Gemini Proxy

A high-performance, ultra-lightweight reverse proxy for the Google Gemini API, written in **Rust** using `Axum`, `Tokio`, and `Reqwest`.

Designed for resource-constrained environments (such as ancient 2-core CPUs with limited RAM), this proxy handles rate-limiting, model aliasing, and automatic thinking-level configuration on the fly while maintaining a tiny memory footprint (~5–15 MB RAM) and zero GIL overhead.

---

## Features

1. **Model Aliasing**:
   - `gemini-3.7-flash` $\rightarrow$ Aliased to `gemini-3.5-flash-lite` with `HIGH` thinking level because it's deprecated and free to use for Gemini 3.5 flash lite because it isn't an alias you can use for orchestrator in antigravity, but Gemini 3.7 flash can be used.
   - `gemini-3.5-flash-lite-medium` $\rightarrow$ Aliased to `gemini-3.5-flash-lite` with `MEDIUM` thinking level.
   - `gemini-3.5-flash-lite-low` $\rightarrow$ Aliased to `gemini-3.5-flash-lite` with `LOW` thinking level.
2. **Automatic Thinking Level Injection**:
   - Injects `generationConfig.thinkingConfig.thinkingLevel` into incoming `POST` requests (`:generateContent` / `:streamGenerateContent`).
   - Automatically removes conflicting `thinkingBudget` or `thinking_budget` fields (as Gemini rejects payloads containing both).
3. **Sliding-Window Input Token Rate Limiter (TPM)**:
   - Enforces a sliding 60-second window rate limit (`TPM_INPUT_LIMIT`) per model to prevent hitting upstream limits.
4. **Streaming Support**:
   - Zero-buffering byte streaming for real-time model responses (`:streamGenerateContent`).
5. **API Key Pass-Through**:
   - The proxy itself does not require an API key to run. It transparently forwards client-provided API keys (`x-goog-api-key` header or `?key=` query parameter) upstream to Google's API.

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `UPSTREAM_URL` | `https://generativelanguage.googleapis.com` | Base URL of the upstream Google Gemini API. |
| `TARGET_MODEL` | `gemini-3.5-flash-lite` | Default model when none is specified. |
| `THINKING_LEVEL` | `HIGH` | Default thinking level (`HIGH`, `MEDIUM`, `LOW`, etc.). |
| `TPM_INPUT_LIMIT` | `250000` | Maximum input tokens per minute per model sliding window. |
| `TPM_ENABLED` | `true` | Enable or disable the token rate limiter (`true`/`false`). |
| `MODEL_THINKING_OVERRIDES` | `{}` | JSON string mapping custom models to thinking levels. |
| `PORT` | `8067` | Port on which the proxy server listens. |
| `RUST_LOG` | `info` | Tracing log level (`info`, `debug`, `warn`, `error`). |

---

## Getting Started

### Prerequisites
- Rust (Edition 2024)
- Docker & Docker Compose

### Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/smitewashere/gemini-proxy.git
   cd gemini-proxy
   ```

2. **Build and launch the inference service**:
   ```bash
   docker compose up --build -d
   ```

<small>The project and its instructions have been built and tested for Linux. If using a Microslop Winshit operating system, please don't bother us with any issues you may face; they will be ignored and deleted.
