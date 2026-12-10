//! The `OpenAI` API: chat completions, completions and models.

mod encode;
mod parse;

pub(crate) use parse::check_tool_choice;

use gravel_metrics::Outcome;
use serde_json::{Value, json};

use crate::backend::{ModelInfo, ResponseFormat};
use crate::connection::{Exchange, Finished, now_seconds};
use crate::error::{ApiError, ErrorKind};
use crate::generation::{self, Job, Mode};

/// Refuses a response format the backend does not honour.
pub(crate) fn check_response_format(
    format: &ResponseFormat,
    (info, param): (&ModelInfo, &str),
) -> Result<(), ApiError> {
    if *format == ResponseFormat::Text || info.supports_response_format {
        return Ok(());
    }

    Err(ApiError::unsupported(
        param,
        format!("{param} is not supported by this backend; only plain text output is available"),
    ))
}

/// Serves `POST /v1/chat/completions`.
pub(crate) fn chat(exchange: &Exchange<'_>, body: &[u8]) -> Finished {
    let backend = &exchange.shared.backend;
    let info = backend.model_info();
    let parsed = parse::chat(body).and_then(|parsed| {
        check_response_format(&parsed.request.response_format, (&info, "response_format"))?;
        Ok(parsed)
    });
    let parsed = match parsed {
        Ok(parsed) => parsed,
        Err(error) => return exchange.send_error(&error),
    };
    let cancel = parsed.request.cancel.clone();
    let identity = encode::Identity {
        id: format!("chatcmpl-{}", exchange.id),
        created: now_seconds(),
        model: info.id,
    };
    let mode = if parsed.request.stream {
        Mode::Stream(Box::new(encode::ChatEncoder::new(
            identity,
            parsed.include_usage,
        )))
    } else {
        Mode::Collect(Box::new(move |collected| {
            Ok(encode::chat_body(&identity, collected))
        }))
    };
    let request = parsed.request;
    generation::run(
        exchange,
        Job {
            start: Box::new(move || backend.chat(request)),
            cancel,
            mode,
        },
    )
}

/// Serves `POST /v1/completions`.
pub(crate) fn completions(exchange: &Exchange<'_>, body: &[u8]) -> Finished {
    let parsed = match parse::completion(body) {
        Ok(parsed) => parsed,
        Err(error) => return exchange.send_error(&error),
    };
    let backend = &exchange.shared.backend;
    let identity = encode::Identity {
        id: format!("cmpl-{}", exchange.id),
        created: now_seconds(),
        model: backend.model_info().id,
    };
    let cancel = parsed.request.cancel.clone();
    let mode = if parsed.request.stream {
        Mode::Stream(Box::new(encode::CompletionEncoder::new(
            identity,
            parsed.include_usage,
        )))
    } else {
        Mode::Collect(Box::new(move |collected| {
            Ok(encode::completion_body(&identity, collected))
        }))
    };
    let request = parsed.request;
    generation::run(
        exchange,
        Job {
            start: Box::new(move || backend.complete(request)),
            cancel,
            mode,
        },
    )
}

/// Describes the model, in a form that both SDKs' model types accept.
fn model_entry(info: &ModelInfo) -> Value {
    json!({
        "id": info.id,
        "object": "model",
        "created": info.created,
        "owned_by": info.owned_by,
        "type": "model",
        "display_name": info.id,
        "created_at": "1970-01-01T00:00:00Z",
        "context_length": info.context_length,
    })
}

/// Serves `GET /v1/models`.
pub(crate) fn models(exchange: &Exchange<'_>) -> Finished {
    let info = exchange.shared.backend.model_info();
    let body = json!({
        "object": "list",
        "data": [model_entry(&info)],
        "has_more": false,
        "first_id": info.id,
        "last_id": info.id,
    });
    exchange.send_json((200, &body));
    Finished::plain(200, Outcome::Ok)
}

/// Serves `GET /v1/models/{id}`.
pub(crate) fn model(exchange: &Exchange<'_>, id: &str) -> Finished {
    let info = exchange.shared.backend.model_info();
    if id != info.id {
        return exchange.send_error(&ApiError {
            code: Some("model_not_found"),
            ..ApiError::new(ErrorKind::NotFound, format!("no such model: {id}"))
        });
    }

    exchange.send_json((200, &model_entry(&info)));
    Finished::plain(200, Outcome::Ok)
}
