//! One connection: the keep-alive loop, routing, authentication and accounting.

use std::cell::Cell;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gravel_metrics::{Api, CONTENT_TYPE, HistoryView, Outcome, RequestLine, TokenKind};
use serde_json::{Value, json};

use crate::anthropic;
use crate::backend::Usage;
use crate::error::{ApiError, Dialect, ErrorKind};
use crate::generation;
use crate::http::{Conn, Head, ReadError, ReadLimits, ResponseHead, linger_close};
use crate::openai;
use crate::origin;
use crate::search;
use crate::server::Shared;
use crate::web::{self, Asset};

/// What a path and method lead to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route<'a> {
    /// `POST /v1/chat/completions`.
    ChatCompletions,
    /// `POST /v1/completions`.
    Completions,
    /// `GET /v1/models`.
    Models,
    /// `GET /v1/models/{id}`.
    Model(&'a str),
    /// `POST /v1/messages`.
    Messages,
    /// `POST /v1/messages/count_tokens`.
    CountTokens,
    /// `GET /v1/streams/{id}`.
    ResumeStream(&'a str),
    /// `DELETE /v1/streams/{id}`.
    StopStream(&'a str),
    /// `GET /healthz`.
    Healthz,
    /// `GET /metrics`.
    Metrics,
    /// `GET /metrics/history`.
    MetricsHistory,
    /// `GET` of a file of the web page.
    Page(&'static Asset),
    /// `GET /web/config`.
    WebConfig,
    /// `POST /web/search`.
    WebSearch,
    /// A known path with another method; holds the `Allow` value.
    WrongMethod(&'static str),
    /// Anything else.
    Unknown,
}

impl<'a> Route<'a> {
    /// Finds the route of a request. The web page has none if it is off.
    fn of(head: &'a Head, web_ui: bool) -> Self {
        let get = matches!(head.method.as_str(), "GET" | "HEAD");
        let post = head.method == "POST";
        let pick = |allowed: bool, route: Self, allow: &'static str| {
            if allowed {
                route
            } else {
                Self::WrongMethod(allow)
            }
        };
        if let Some(asset) = web::find(&head.path).filter(|_| web_ui) {
            return pick(get, Self::Page(asset), "GET, HEAD");
        }

        match head.path.as_str() {
            search::CONFIG_PATH if web_ui => pick(get, Self::WebConfig, "GET, HEAD"),
            search::SEARCH_PATH if web_ui => pick(post, Self::WebSearch, "POST"),
            "/v1/chat/completions" => pick(post, Self::ChatCompletions, "POST"),
            "/v1/completions" => pick(post, Self::Completions, "POST"),
            "/v1/messages" => pick(post, Self::Messages, "POST"),
            "/v1/messages/count_tokens" => pick(post, Self::CountTokens, "POST"),
            "/v1/models" => pick(get, Self::Models, "GET, HEAD"),
            "/healthz" => pick(get, Self::Healthz, "GET, HEAD"),
            "/metrics" => pick(get, Self::Metrics, "GET, HEAD"),
            "/metrics/history" => pick(get, Self::MetricsHistory, "GET, HEAD"),
            path if path.starts_with("/v1/streams/") => {
                let id = &path["/v1/streams/".len()..];
                match head.method.as_str() {
                    _ if id.is_empty() || id.contains('/') => Self::Unknown,
                    "GET" => Self::ResumeStream(id),
                    "DELETE" => Self::StopStream(id),
                    _ => Self::WrongMethod("GET, DELETE"),
                }
            }
            path => match path.strip_prefix("/v1/models/") {
                Some(id) if !id.is_empty() && !id.contains('/') => {
                    pick(get, Self::Model(id), "GET, HEAD")
                }
                _ => Self::Unknown,
            },
        }
    }

    /// The API label in the metrics.
    fn api(self) -> Api {
        match self {
            Self::ChatCompletions => Api::OpenAiChat,
            Self::Completions => Api::OpenAiCompletions,
            Self::Models | Self::Model(_) => Api::OpenAiModels,
            Self::Messages => Api::AnthropicMessages,
            Self::CountTokens => Api::AnthropicCountTokens,
            Self::ResumeStream(_)
            | Self::StopStream(_)
            | Self::Healthz
            | Self::Metrics
            | Self::MetricsHistory
            | Self::Page(_)
            | Self::WebConfig
            | Self::WebSearch
            | Self::WrongMethod(_)
            | Self::Unknown => Api::Other,
        }
    }
}

/// The dialect for errors about a path.
fn dialect_of(path: &str) -> Dialect {
    if path == "/v1/messages" || path.starts_with("/v1/messages/") {
        return Dialect::Anthropic;
    }

    Dialect::OpenAi
}

/// How a request ended, for the metrics and the console.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Finished {
    /// The status sent, or 499 if the client left first.
    pub status: u16,
    /// The outcome.
    pub outcome: Outcome,
    /// The token counts, if the request generated.
    pub usage: Option<Usage>,
    /// The time to the first generated output.
    pub ttft: Option<Duration>,
    /// Whether the connection cannot be reused, whatever the head said.
    pub close: bool,
}

impl Finished {
    /// A request that ended with this status and nothing more to report.
    pub fn plain(status: u16, outcome: Outcome) -> Self {
        Self {
            status,
            outcome,
            usage: None,
            ttft: None,
            close: false,
        }
    }
}

/// One request being served.
pub(crate) struct Exchange<'a> {
    /// The server state.
    pub shared: &'a Arc<Shared>,
    /// The socket.
    pub stream: &'a TcpStream,
    /// The request head.
    pub head: &'a Head,
    /// The request id, also the suffix of response ids.
    pub id: String,
    /// The API label.
    pub api: Api,
    /// The conventions for responses.
    pub dialect: Dialect,
    /// When the head arrived.
    pub started: Instant,
    /// Set when the connection must close after this response.
    closing: Cell<bool>,
}

impl Exchange<'_> {
    /// Whether the connection closes after this response.
    pub fn closes(&self) -> bool {
        self.closing.get() || !self.head.keep_alive
    }

    /// The head of a response with this status and type.
    pub fn response_head<'a>(&'a self, (status, content_type): (u16, &'a str)) -> ResponseHead<'a> {
        ResponseHead {
            status,
            content_type,
            close: self.closes(),
            request_id: &self.id,
            allow: None,
            stream_id: None,
            extra: "",
        }
    }

    /// Sends a body in one piece. A failed write means the client is gone, so the connection ends.
    fn send(&self, (head, body): (&ResponseHead<'_>, &[u8])) {
        let head_only = self.head.method == "HEAD";
        if head.write_full((self.stream, body, head_only)).is_err() {
            self.closing.set(true);
        }
    }

    /// Sends a JSON response.
    pub fn send_json(&self, (status, value): (u16, &Value)) {
        let head = self.response_head((status, "application/json"));
        self.send((&head, value.to_string().as_bytes()));
    }

    /// Sends an error in the request's dialect and reports how the request ended.
    pub fn send_error(&self, error: &ApiError) -> Finished {
        let status = error.status(self.dialect);
        self.send_json((status, &error.body((self.dialect, &self.id))));
        Finished::plain(status, error.outcome())
    }
}

/// The current time in seconds since the epoch, for the `created` fields.
pub(crate) fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Serves a connection until it ends.
pub(crate) fn serve(shared: &Arc<Shared>, stream: &TcpStream) {
    let config = &shared.config;
    let configured = stream
        .set_nodelay(true)
        .and_then(|()| stream.set_read_timeout(Some(config.poll_interval)))
        .and_then(|()| stream.set_write_timeout(Some(config.write_timeout)));
    if configured.is_err() {
        return;
    }

    let limits = ReadLimits {
        max_head: config.max_head_bytes,
        max_body: config.max_body_bytes,
        idle: config.idle_timeout,
        request: config.request_timeout,
    };
    let mut conn = Conn::new(stream, &shared.shutdown);
    loop {
        match conn.read_head(&limits) {
            Ok(Some(head)) => {
                if !serve_one(shared, (stream, &mut conn, &head, &limits)) {
                    break;
                }
            }
            Ok(None) | Err(ReadError::Closed | ReadError::ShuttingDown) => break,
            Err(ReadError::Respond(error)) => {
                refuse_unparsed(shared, (stream, &error));
                break;
            }
        }
    }

    linger_close(stream);
}

/// Answers a request whose head could not be read. There is no path, so the error has `OpenAI`
/// shape, and it is counted as [`Api::Other`].
fn refuse_unparsed(shared: &Arc<Shared>, (stream, error): (&TcpStream, &ApiError)) {
    let id = shared.new_id();
    let status = error.status(Dialect::OpenAi);
    let head = ResponseHead {
        status,
        content_type: "application/json",
        close: true,
        request_id: &id,
        allow: None,
        stream_id: None,
        extra: "",
    };
    let body = error.body((Dialect::OpenAi, &id)).to_string();
    let _ = head.write_full((stream, body.as_bytes(), false));
    shared.metrics.count_request((Api::Other, error.outcome()));
    tracing::info!(target: "gravel::request", status, id, "refused an unreadable request");
}

/// Serves one request; returns whether the connection can serve another.
fn serve_one(
    shared: &Arc<Shared>,
    (stream, conn, head, limits): (&TcpStream, &mut Conn<'_>, &Head, &ReadLimits),
) -> bool {
    let route = Route::of(head, shared.config.web_ui);
    let exchange = Exchange {
        shared,
        stream,
        head,
        id: shared.new_id(),
        api: route.api(),
        dialect: dialect_of(&head.path),
        started: Instant::now(),
        closing: Cell::new(false),
    };
    // Health, metrics and the web page are not API traffic and stay out of the request metrics.
    if matches!(
        route,
        Route::Healthz
            | Route::Metrics
            | Route::MetricsHistory
            | Route::Page(_)
            | Route::WebConfig
    ) {
        if read_ignored_body(&exchange, (conn, limits)).is_err() {
            return false;
        }

        serve_public(&exchange, route);
        return !exchange.closes();
    }

    let Some(finished) = serve_api(&exchange, (route, conn, limits)) else {
        return false;
    };
    account(&exchange, &finished);
    !finished.close && !exchange.closes()
}

/// Reads a body nobody needs. On failure the connection is done, after any response that is due.
fn read_ignored_body(
    exchange: &Exchange<'_>,
    (conn, limits): (&mut Conn<'_>, &ReadLimits),
) -> Result<(), ()> {
    match conn.read_body((exchange.head, limits)) {
        Ok(_) => Ok(()),
        Err(ReadError::Respond(error)) => {
            exchange.closing.set(true);
            exchange.send_error(&error);
            Err(())
        }
        Err(_) => Err(()),
    }
}

/// Serves a file of the web page, or tells the browser that it still has it.
fn serve_page(exchange: &Exchange<'_>, asset: &Asset) {
    let known = asset.is_known(exchange.head.header("if-none-match"));
    let extra = asset.headers();
    let head = ResponseHead {
        extra: &extra,
        ..exchange.response_head((if known { 304 } else { 200 }, asset.content_type))
    };
    let head_only = known || exchange.head.method == "HEAD";
    let sent = head.write_full((exchange.stream, asset.body, head_only));
    if sent.is_err() {
        exchange.closing.set(true);
    }
}

/// Serves `/healthz`, `/metrics`, `/metrics/history`, the web page or its settings.
fn serve_public(exchange: &Exchange<'_>, route: Route<'_>) {
    if let Route::Page(asset) = route {
        serve_page(exchange, asset);
        return;
    }

    if route == Route::WebConfig {
        exchange.send_json((200, &search::config(exchange.shared.search.as_ref())));
        return;
    }

    if route == Route::Metrics {
        let text = exchange.shared.metrics.render_prometheus();
        let head = exchange.response_head((200, CONTENT_TYPE));
        exchange.send((&head, text.as_bytes()));
        return;
    }

    if route == Route::MetricsHistory {
        serve_history(exchange);
        return;
    }

    let model = exchange.shared.backend.model_info().id;
    exchange.send_json((200, &json!({"status": "ok", "model": model})));
}

/// Serves the samples of the history after `since`, seconds since the server was bound. Without it, all of them.
fn serve_history(exchange: &Exchange<'_>) {
    let Some(since) = since_of(&exchange.head.query) else {
        let error = ApiError::new(
            ErrorKind::Invalid,
            "since must be a number of seconds since the server's start",
        );
        exchange.send_error(&error);
        return;
    };
    let shared = exchange.shared;
    let json = shared.history.to_json(HistoryView {
        since,
        now: shared.started.elapsed().as_secs_f64(),
        start: shared.boot_seconds(),
    });
    let head = exchange.response_head((200, "application/json"));
    exchange.send((&head, json.as_bytes()));
}

/// The value of `since` in a query: 0 without one, and `None` if it is not a number of seconds.
fn since_of(query: &str) -> Option<f64> {
    let given = query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(name, _)| *name == "since");
    let Some((_, value)) = given else {
        return Some(0.0);
    };
    value
        .parse::<f64>()
        .ok()
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
}

/// Checks the API key of a request, by either header.
fn authorized(shared: &Shared, head: &Head) -> bool {
    let Some(key) = &shared.config.api_key else {
        return true;
    };
    let bearer = head.header("authorization").and_then(|value| {
        let (scheme, token) = value.split_at_checked(7)?;
        scheme.eq_ignore_ascii_case(b"bearer ").then_some(token)
    });
    let by_bearer = bearer.is_some_and(|token| key.matches(token.trim_ascii()));
    let by_header = head
        .header("x-api-key")
        .is_some_and(|token| key.matches(token));
    by_bearer || by_header
}

/// Authenticates, reads the body and dispatches a `/v1/*` or unknown request. `None` means the
/// client left before a response could be due.
fn serve_api(
    exchange: &Exchange<'_>,
    (route, conn, limits): (Route<'_>, &mut Conn<'_>, &ReadLimits),
) -> Option<Finished> {
    let is_search = route == Route::WebSearch;
    let protected =
        is_search || exchange.head.path.starts_with("/v1/") || exchange.head.path == "/v1";
    if protected && !authorized(exchange.shared, exchange.head) {
        // The check comes before reading the body, so that strangers cannot make the server buffer
        // one. An unread body means the connection cannot be reused.
        exchange.closing.set(exchange.head.has_body());
        let error = ApiError {
            code: Some("invalid_api_key"),
            ..ApiError::new(ErrorKind::Authentication, "invalid or missing API key")
        };
        return Some(exchange.send_error(&error));
    }

    if protected
        && exchange.shared.config.api_key.is_none()
        && let Err(error) = origin::check(exchange.head)
    {
        exchange.closing.set(exchange.head.has_body());
        return Some(exchange.send_error(&error));
    }

    let small = search::read_limits(limits);
    let limits = if is_search { &small } else { limits };
    let body = match conn.read_body((exchange.head, limits)) {
        Ok(body) => body,
        Err(ReadError::Respond(error)) => {
            exchange.closing.set(true);
            return Some(exchange.send_error(&error));
        }
        Err(ReadError::Closed | ReadError::ShuttingDown) => return None,
    };
    Some(dispatch(exchange, (route, &body)))
}

/// Runs the handler of a route.
fn dispatch(exchange: &Exchange<'_>, (route, body): (Route<'_>, &[u8])) -> Finished {
    match route {
        Route::ChatCompletions => openai::chat(exchange, body),
        Route::Completions => openai::completions(exchange, body),
        Route::Models => openai::models(exchange),
        Route::Model(id) => openai::model(exchange, id),
        Route::Messages => anthropic::messages(exchange, body),
        Route::CountTokens => anthropic::count_tokens(exchange, body),
        Route::ResumeStream(id) => generation::resume(exchange, id),
        Route::StopStream(id) => generation::stop(exchange, id),
        Route::WebSearch => search::search(exchange, body),
        Route::WrongMethod(allow) => {
            let error = ApiError::new(ErrorKind::MethodNotAllowed, "method not allowed");
            let status = error.status(exchange.dialect);
            let head = ResponseHead {
                allow: Some(allow),
                ..exchange.response_head((status, "application/json"))
            };
            let text = error.body((exchange.dialect, &exchange.id)).to_string();
            exchange.send((&head, text.as_bytes()));
            Finished::plain(status, error.outcome())
        }
        Route::Unknown
        | Route::Healthz
        | Route::Metrics
        | Route::MetricsHistory
        | Route::Page(_)
        | Route::WebConfig => {
            exchange.send_error(&ApiError::new(
                ErrorKind::NotFound,
                format!("no such endpoint: {}", exchange.head.path),
            ))
        }
    }
}

/// Records a finished request in the metrics and on the console.
fn account(exchange: &Exchange<'_>, finished: &Finished) {
    let metrics = &exchange.shared.metrics;
    let duration = exchange.started.elapsed();
    metrics.count_request((exchange.api, finished.outcome));
    metrics.requests.duration.observe_duration(duration);
    let usage = finished.usage.unwrap_or_default();
    let tokens = &metrics.requests.tokens;
    tokens
        .get((exchange.api, TokenKind::Prompt))
        .add(usage.prompt_tokens);
    tokens
        .get((exchange.api, TokenKind::CachedPrompt))
        .add(usage.cached_prompt_tokens);
    tokens
        .get((exchange.api, TokenKind::Completion))
        .add(usage.completion_tokens);
    tokens
        .get((exchange.api, TokenKind::Reasoning))
        .add(usage.reasoning_tokens);
    let line = RequestLine {
        id: &exchange.id,
        api: exchange.api,
        outcome: finished.outcome,
        status: finished.status,
        prompt_tokens: usage.prompt_tokens,
        cached_tokens: usage.cached_prompt_tokens,
        completion_tokens: usage.completion_tokens,
        ttft: finished.ttft,
        duration,
    };
    tracing::info!(target: "gravel::request", "{line}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A head with a method and path.
    fn head(method: &str, path: &str) -> Head {
        Head {
            method: method.to_owned(),
            path: path.to_owned(),
            query: String::new(),
            minor: 1,
            headers: Vec::new(),
            keep_alive: true,
        }
    }

    mod route_of {
        use super::*;

        #[test]
        fn finds_each_endpoint() {
            let of = |m, p: &str| format!("{:?}", Route::of(&head(m, p), true));
            assert_eq!(of("POST", "/v1/chat/completions"), "ChatCompletions");
            assert_eq!(of("POST", "/v1/completions"), "Completions");
            assert_eq!(of("POST", "/v1/messages"), "Messages");
            assert_eq!(of("POST", "/v1/messages/count_tokens"), "CountTokens");
            assert_eq!(of("GET", "/v1/models"), "Models");
            assert_eq!(of("GET", "/v1/models/m"), "Model(\"m\")");
            assert_eq!(of("GET", "/v1/streams/a"), "ResumeStream(\"a\")");
            assert_eq!(of("DELETE", "/v1/streams/a"), "StopStream(\"a\")");
            assert_eq!(of("GET", "/metrics"), "Metrics");
            assert_eq!(of("GET", "/metrics/history"), "MetricsHistory");
            assert_eq!(of("HEAD", "/healthz"), "Healthz");
        }

        #[test]
        fn tells_wrong_methods_from_unknown_paths() {
            let wrong = head("GET", "/v1/chat/completions");
            assert_eq!(Route::of(&wrong, true), Route::WrongMethod("POST"));
            let unknown = head("GET", "/v1/nope");
            assert_eq!(Route::of(&unknown, true), Route::Unknown);
            let nested = head("GET", "/v1/models/a/b");
            assert_eq!(Route::of(&nested, true), Route::Unknown);
        }
    }

    mod since_of {
        use super::*;

        #[test]
        fn reads_seconds_and_refuses_what_is_not_a_time() {
            assert_eq!(since_of(""), Some(0.0));
            assert_eq!(since_of("other=1"), Some(0.0));
            assert_eq!(since_of("since=12.5"), Some(12.5));
            assert_eq!(since_of("a=b&since=3"), Some(3.0));
            for wrong in ["since=", "since=x", "since=-1", "since=NaN", "since=inf"] {
                assert_eq!(since_of(wrong), None, "{wrong}");
            }
        }
    }

    mod dialect_of {
        use super::*;

        #[test]
        fn is_anthropic_only_under_messages() {
            assert_eq!(dialect_of("/v1/messages"), Dialect::Anthropic);
            assert_eq!(dialect_of("/v1/messages/count_tokens"), Dialect::Anthropic);
            assert_eq!(dialect_of("/v1/messages_other"), Dialect::OpenAi);
            assert_eq!(dialect_of("/v1/models"), Dialect::OpenAi);
        }
    }
}
