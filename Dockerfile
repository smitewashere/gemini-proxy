FROM rust:slim AS builder
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 appuser
COPY --from=builder /app/target/release/gemini-proxy /app/gemini-proxy
RUN chown -R appuser:appuser /app

USER appuser
ENV PORT=8067
EXPOSE 8067

CMD ["/app/gemini-proxy"]
