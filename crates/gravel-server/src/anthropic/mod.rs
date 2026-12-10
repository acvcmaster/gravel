//! The Anthropic API: messages and token counting.

mod encode;
mod parse;

use gravel_metrics::Outcome;
use serde_json::json;

use crate::connection::{Exchange, Finished};
use crate::error::ApiError;
use crate::generation::{self, Job, Mode};
use crate::openai::check_response_format;

/// Serves `POST /v1/messages`.
pub(crate) fn messages(exchange: &Exchange<'_>, body: &[u8]) -> Finished {
    let backend = &exchange.shared.backend;
    let info = backend.model_info();
    let request = parse::messages(body).and_then(|request| {
        check_response_format(&request.response_format, (&info, "output_config.format"))?;
        Ok(request)
    });
    let request = match request {
        Ok(request) => request,
        Err(error) => return exchange.send_error(&error),
    };
    let identity = encode::Identity {
        id: format!("msg_{}", exchange.id),
        model: info.id,
    };
    let cancel = request.cancel.clone();
    let mode = if request.stream {
        Mode::Stream(Box::new(encode::MessageEncoder::new(identity)))
    } else {
        Mode::Collect(Box::new(move |collected| {
            encode::message_body(&identity, collected)
        }))
    };
    generation::run(
        exchange,
        Job {
            start: Box::new(move || backend.chat(request)),
            cancel,
            mode,
        },
    )
}

/// Serves `POST /v1/messages/count_tokens`.
pub(crate) fn count_tokens(exchange: &Exchange<'_>, body: &[u8]) -> Finished {
    let counted = parse::count_tokens(body).and_then(|request| {
        exchange
            .shared
            .backend
            .count_tokens(&request)
            .map_err(|error| ApiError::from(&error))
    });
    match counted {
        Ok(tokens) => {
            exchange.send_json((200, &json!({"input_tokens": tokens})));
            Finished::plain(200, Outcome::Ok)
        }
        Err(error) => exchange.send_error(&error),
    }
}
