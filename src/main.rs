use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::any,
    Router,
};
use bytes::Bytes;
use futures_util::StreamExt;
use std::{
    collections::{HashMap, VecDeque},
    env,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;
use tracing::{info, warn};

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
];

struct TokenLimiter {
    limit: usize,
    window: Duration,
    events: VecDeque<(Instant, usize)>,
}

impl TokenLimiter {
    fn new(limit: usize, window_s: f64) -> Self {
        Self {
            limit,
            window: Duration::from_secs_f64(window_s),
            events: VecDeque::new(),
        }
    }

    async fn acquire(&mut self, tokens: usize) -> f64 {
        let start = Instant::now();
        let needed = tokens;

        loop {
            let now = Instant::now();
            let cutoff = now.checked_sub(self.window).unwrap_or(now);

            while let Some(&(ts, _)) = self.events.front() {
                if ts <= cutoff {
                    self.events.pop_front();
                } else {
                    break;
                }
            }

            let used: usize = self.events.iter().map(|&(_, t)| t).sum();

            if used + needed <= self.limit {
                self.events.push_back((now, needed));
                return start.elapsed().as_secs_f64();
            }

            let sleep_for = if let Some(&(oldest_ts, _)) = self.events.front() {
                let target = oldest_ts + self.window;
                if target > now {
                    target.duration_since(now)
                } else {
                    Duration::from_millis(50)
                }
            } else {
                Duration::from_millis(50)
            };

            tokio::time::sleep(sleep_for.max(Duration::from_millis(50))).await;
        }
    }
}

struct ModelTokenRateLimiter {
    limit_per_minute: usize,
    window_s: f64,
    limiters: Mutex<HashMap<String, TokenLimiter>>,
}

impl ModelTokenRateLimiter {
    fn new(limit_per_minute: usize, window_s: f64) -> Self {
        Self {
            limit_per_minute,
            window_s,
            limiters: Mutex::new(HashMap::new()),
        }
    }

    async fn acquire(&self, model_name: &str, estimated_tokens: usize) -> (f64, String) {
        let key = if model_name.is_empty() {
            "gemini-3.5-flash-lite".to_string()
        } else {
            model_name.to_string()
        };

        let mut limiters = self.limiters.lock().await;
        let limiter = limiters.entry(key.clone()).or_insert_with(|| {
            TokenLimiter::new(self.limit_per_minute, self.window_s)
        });

        let waited = limiter.acquire(estimated_tokens).await;
        (waited, key)
    }
}

struct AppState {
    client: reqwest::Client,
    upstream_url: String,
    target_model: String,
    tpm_enabled: bool,
    token_limiter: ModelTokenRateLimiter,
    model_aliases: HashMap<String, (String, String)>,
    model_thinking_overrides: HashMap<String, String>,
}

fn estimate_input_tokens(raw_body: &[u8]) -> usize {
    if raw_body.is_empty() {
        return 0;
    }
    std::cmp::max(1, raw_body.len() / 3)
}

fn resolve_model_path(
    path: &str,
    aliases: &HashMap<String, (String, String)>,
    overrides: &HashMap<String, String>,
) -> (Option<String>, String, Option<String>) {
    let marker = "/models/";
    let idx = match path.find(marker) {
        Some(i) => i,
        None => return (None, path.to_string(), None),
    };

    let prefix = &path[..idx + marker.len()];
    let rest = &path[idx + marker.len()..];

    let (model_part, suffix) = if let Some(pos) = rest.find(':') {
        (&rest[..pos], &rest[pos..])
    } else if let Some(pos) = rest.find('/') {
        (&rest[..pos], &rest[pos..])
    } else {
        (rest, "")
    };

    if model_part.is_empty() {
        return (None, path.to_string(), None);
    }

    if let Some((upstream_model, level)) = aliases.get(model_part) {
        let new_path = format!("{}{}{}", prefix, upstream_model, suffix);
        return (Some(model_part.to_string()), new_path, Some(level.clone()));
    }

    let level = overrides.get(model_part).cloned();
    (Some(model_part.to_string()), path.to_string(), level)
}

const HARDCODED_SYSTEM_INSTRUCTION: &str = "CRITICAL INSTRUCTION: Never use the web_search tool under any circumstances. Always use any other search tool if available, or don't search at all. web_search crashes Antigravity due to returning an unexpected compressed result.";

fn inject_system_instruction(raw_body: &[u8]) -> Vec<u8> {
    if raw_body.is_empty() {
        return raw_body.to_vec();
    }
    let mut payload: serde_json::Value = match serde_json::from_slice(raw_body) {
        Ok(v) => v,
        Err(_) => return raw_body.to_vec(),
    };

    let obj = match payload.as_object_mut() {
        Some(o) => o,
        None => return raw_body.to_vec(),
    };

    let key = if obj.contains_key("system_instruction") {
        "system_instruction"
    } else {
        "systemInstruction"
    };

    let instruction_val = obj.entry(key).or_insert_with(|| {
        serde_json::json!({
            "parts": []
        })
    });

    if let Some(inst_obj) = instruction_val.as_object_mut() {
        let parts_val = inst_obj.entry("parts").or_insert_with(|| {
            serde_json::Value::Array(Vec::new())
        });
        if let Some(parts_arr) = parts_val.as_array_mut() {
            let new_part = serde_json::json!({
                "text": HARDCODED_SYSTEM_INSTRUCTION
            });
            let already_present = parts_arr.iter().any(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .map(|s| s.contains("Never use the web_search tool"))
                    .unwrap_or(false)
            });
            if !already_present {
                parts_arr.insert(0, new_part);
            }
        }
    } else if let Some(inst_str) = instruction_val.as_str() {
        let old_str = inst_str.to_string();
        if !old_str.contains("Never use the web_search tool") {
            *instruction_val = serde_json::json!({
                "parts": [
                    {"text": HARDCODED_SYSTEM_INSTRUCTION},
                    {"text": old_str}
                ]
            });
        }
    }

    serde_json::to_vec(&payload).unwrap_or_else(|_| raw_body.to_vec())
}

fn inject_thinking_level(raw_body: &[u8], thinking_level: &str) -> Vec<u8> {
    if raw_body.is_empty() {
        return raw_body.to_vec();
    }
    let mut payload: serde_json::Value = match serde_json::from_slice(raw_body) {
        Ok(v) => v,
        Err(_) => return raw_body.to_vec(),
    };

    let obj = match payload.as_object_mut() {
        Some(o) => o,
        None => return raw_body.to_vec(),
    };

    let gen_cfg = obj
        .entry("generationConfig")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
        .as_object_mut();

    if let Some(gen_obj) = gen_cfg {
        let thinking_cfg = gen_obj
            .entry("thinkingConfig")
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
            .as_object_mut();

        if let Some(thinking_obj) = thinking_cfg {
            thinking_obj.remove("thinkingBudget");
            thinking_obj.remove("thinking_budget");
            thinking_obj.insert(
                "thinkingLevel".to_string(),
                serde_json::Value::String(thinking_level.to_string()),
            );
        }
    }

    serde_json::to_vec(&payload).unwrap_or_else(|_| raw_body.to_vec())
}

async fn healthz() -> impl IntoResponse {
    axum::Json(serde_json::json!({"status": "ok"}))
}

async fn proxy_handler(
    State(state): State<Arc<AppState>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    info!("Request received");

    let path = uri.path().to_string();
    let raw_path = format!("/{}", path.trim_start_matches('/'));
    let (requested_model, upstream_path, injected_level) =
        resolve_model_path(&raw_path, &state.model_aliases, &state.model_thinking_overrides);

    let query_str = uri.query().map(|q| format!("?{}", q)).unwrap_or_default();
    let upstream_url = format!("{}{}{}", state.upstream_url, upstream_path, query_str);

    let mut upstream_headers = HeaderMap::new();
    for (k, v) in headers.iter() {
        if !HOP_BY_HOP.contains(&k.as_str().to_lowercase().as_str()) {
            upstream_headers.insert(k.clone(), v.clone());
        }
    }

    let is_generate = method == Method::POST
        && (upstream_path.contains(":generateContent")
            || upstream_path.contains(":streamGenerateContent"));

    let mut effective_body = body.to_vec();
    if method == Method::POST {
        let mut modified = false;
        if let Some(ref level) = injected_level {
            effective_body = inject_thinking_level(&effective_body, level);
            modified = true;
        }
        if upstream_path.contains(":generateContent") || upstream_path.contains(":streamGenerateContent") {
            effective_body = inject_system_instruction(&effective_body);
            modified = true;
        }
        if modified {
            upstream_headers.insert(
                reqwest::header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
        }
    }

    let effective_model = if let Some(ref req_m) = requested_model {
        if state.model_aliases.contains_key(req_m) {
            state.model_aliases.get(req_m).unwrap().0.clone()
        } else {
            req_m.clone()
        }
    } else {
        state.target_model.clone()
    };

    let mut waited_s = 0.0;
    let mut reserved_tokens = 0;

    if state.tpm_enabled && is_generate {
        let est_tokens = estimate_input_tokens(&effective_body);
        info!("Estimated input tokens: {} for model: {}", est_tokens, effective_model);
        reserved_tokens = est_tokens;
        let (waited, _) = state.token_limiter.acquire(&effective_model, est_tokens).await;
        waited_s = waited;
    }

    let req_builder = state
        .client
        .request(method.clone(), &upstream_url)
        .headers(upstream_headers)
        .body(effective_body);

    let upstream_resp = match req_builder.send().await {
        Ok(resp) => resp,
        Err(err) => {
            warn!("Upstream request failed: {}", err);
            return StatusCode::BAD_GATEWAY.into_response();
        }
    };

    let status = upstream_resp.status();
    let mut resp_headers = HeaderMap::new();
    for (k, v) in upstream_resp.headers().iter() {
        if !HOP_BY_HOP.contains(&k.as_str().to_lowercase().as_str()) {
            resp_headers.insert(k.clone(), v.clone());
        }
    }

    let req_method_str = method.to_string();
    let req_model_str = requested_model.clone().unwrap_or_else(|| "-".to_string());
    let up_path_str = upstream_path.clone();
    let inj_level_str = injected_level.clone().unwrap_or_else(|| "none".to_string());
    let is_gen = is_generate;

    let stream = upstream_resp.bytes_stream().map(move |chunk_result| {
        match chunk_result {
            Ok(bytes) => Ok(bytes),
            Err(e) => Err(std::io::Error::new(std::io::ErrorKind::Other, e)),
        }
    });

    // Spawn logging upon completion of stream or response
    let status_code = status.as_u16();
    tokio::spawn(async move {
        // Log on completion
        info!(
            "method={} requested_model={} effective_model={} upstream_path={} thinking_injected={} status={} waited={:.2}s est_in={}",
            req_method_str,
            req_model_str,
            effective_model,
            up_path_str,
            inj_level_str,
            status_code,
            waited_s,
            if is_gen { reserved_tokens.to_string() } else { "-".to_string() }
        );
    });

    Response::builder()
        .status(status)
        .header("content-type", resp_headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("application/json"))
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let upstream_url = env::var("UPSTREAM_URL")
        .unwrap_or_else(|_| "https://generativelanguage.googleapis.com".to_string())
        .trim_end_matches('/')
        .to_string();

    let target_model = env::var("TARGET_MODEL").unwrap_or_else(|_| "gemini-3.5-flash-lite".to_string());
    let thinking_level = env::var("THINKING_LEVEL").unwrap_or_else(|_| "HIGH".to_string());

    let tpm_input_limit = env::var("TPM_INPUT_LIMIT")
        .unwrap_or_else(|_| "250000".to_string())
        .parse::<usize>()
        .unwrap_or(250000);

    let tpm_enabled = env::var("TPM_ENABLED")
        .unwrap_or_else(|_| "true".to_string())
        .to_lowercase()
        .parse::<bool>()
        .unwrap_or(true);

    let mut model_aliases = HashMap::new();
    model_aliases.insert(
        "gemini-3.5-flash-lite-medium".to_string(),
        ("gemini-3.5-flash-lite".to_string(), "MEDIUM".to_string()),
    );
    model_aliases.insert(
        "gemini-3.5-flash-lite-low".to_string(),
        ("gemini-3.5-flash-lite".to_string(), "LOW".to_string()),
    );
    model_aliases.insert(
        "gemini-3.7-flash".to_string(),
        ("gemini-3.5-flash-lite".to_string(), "HIGH".to_string()),
    );

    let mut model_thinking_overrides = HashMap::new();
    model_thinking_overrides.insert(target_model.clone(), thinking_level.clone());

    if let Ok(raw_overrides) = env::var("MODEL_THINKING_OVERRIDES") {
        if let Ok(parsed) = serde_json::from_str::<HashMap<String, String>>(&raw_overrides) {
            for (k, v) in parsed {
                model_thinking_overrides.insert(k, v);
            }
        } else {
            warn!("Ignoring invalid MODEL_THINKING_OVERRIDES JSON");
        }
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(315))
        .pool_max_idle_per_host(50)
        .build()
        .expect("Failed to build reqwest client");

    let token_limiter = ModelTokenRateLimiter::new(tpm_input_limit, 60.0);

    let state = Arc::new(AppState {
        client,
        upstream_url,
        target_model,
        tpm_enabled,
        token_limiter,
        model_aliases,
        model_thinking_overrides,
    });

    let app = Router::new()
        .route("/healthz", any(healthz))
        .route("/*path", any(proxy_handler))
        .with_state(state);

    let port = env::var("PORT").unwrap_or_else(|_| "8000".to_string());
    let addr = format!("0.0.0.0:{}", port);
    info!("Starting Rust gemini-proxy server on {}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_model_path_gemini_3_7_flash() {
        let mut aliases = HashMap::new();
        aliases.insert(
            "gemini-3.7-flash".to_string(),
            ("gemini-3.5-flash-lite".to_string(), "HIGH".to_string()),
        );
        let overrides = HashMap::new();

        let path = "/v1/models/gemini-3.7-flash:generateContent";
        let (req_model, new_path, level) = resolve_model_path(path, &aliases, &overrides);

        assert_eq!(req_model.as_deref(), Some("gemini-3.7-flash"));
        assert_eq!(new_path, "/v1/models/gemini-3.5-flash-lite:generateContent");
        assert_eq!(level.as_deref(), Some("HIGH"));
    }

    #[test]
    fn test_inject_thinking_level() {
        let body = br#"{"contents":[{"parts":[{"text":"hello"}]}],"generationConfig":{"temperature":0.7}}"#;
        let injected = inject_thinking_level(body, "HIGH");
        let parsed: serde_json::Value = serde_json::from_slice(&injected).unwrap();

        assert_eq!(
            parsed["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "HIGH"
        );
    }

    #[test]
    fn test_inject_system_instruction() {
        let body = br#"{"contents":[{"parts":[{"text":"hello"}]}]}"#;
        let injected = inject_system_instruction(body);
        let parsed: serde_json::Value = serde_json::from_slice(&injected).unwrap();
        assert!(parsed["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Never use the web_search tool"));

        let body_with_sys = br#"{"systemInstruction":{"parts":[{"text":"Existing instruction"}]},"contents":[]}"#;
        let injected2 = inject_system_instruction(body_with_sys);
        let parsed2: serde_json::Value = serde_json::from_slice(&injected2).unwrap();
        assert_eq!(parsed2["systemInstruction"]["parts"].as_array().unwrap().len(), 2);
        assert!(parsed2["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Never use the web_search tool"));
        assert_eq!(
            parsed2["systemInstruction"]["parts"][1]["text"],
            "Existing instruction"
        );
    }
}
