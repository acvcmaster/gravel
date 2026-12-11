//! Exact equality with the official Python tokenizer, encoder and parsers.
//!
//! The fixtures come from `tools/tokenizer-golden/gen.py`. These tests run on a committed subset
//! of the vocabulary that gives the same result as the full one on the fixture texts.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::too_many_lines, reason = "tests read top to bottom")]

mod common;

use std::sync::Arc;

use common::{array, conversation, field, fixture, fixture_path, id_list, mini_tokenizer, text};
use gravel_tokenizer::{
    ChatError, Conversation, EndReason, JsonValue, MediaGrids, Message, ParseEvent, ParseIssue,
    ParsedResponse, ParserConfig, ReasoningEffort, ResponseParser, ResponseStart, Role,
    SamplingDefaults, StreamDecoder, ToolCall, VideoGrid, ids, render_segments,
};

/// Reads a `[t, h, w]` grid.
fn grid(value: &JsonValue) -> [u32; 3] {
    id_list(value).try_into().unwrap()
}

/// Maps a fixture start name.
fn response_start(name: &str) -> ResponseStart {
    match name {
        "thinking" => ResponseStart::InThinking,
        "after" => ResponseStart::AfterThinking,
        "body" => ResponseStart::BodyStart,
        other => panic!("unexpected start {other}"),
    }
}

/// Builds the parser settings of a case.
fn parser_config(case: &JsonValue) -> ParserConfig {
    let tools: Vec<JsonValue> = match field(case, "tools") {
        JsonValue::Array(tools) => tools.clone(),
        _ => Vec::new(),
    };
    ParserConfig {
        start: response_start(text(case, "start")),
        tools: tools.into(),
    }
}

/// Reads `(name, arguments)` of the calls in an official result.
fn official_calls(result: &JsonValue) -> Vec<(String, String)> {
    array(field(result, "calls"))
        .iter()
        .map(|call| {
            (
                text(call, "name").to_owned(),
                text(call, "arguments").to_owned(),
            )
        })
        .collect()
}

/// Reads `(name, arguments)` of parsed calls.
fn parsed_calls(parsed: &ParsedResponse) -> Vec<(String, String)> {
    parsed
        .tool_calls
        .iter()
        .map(|call| (call.name.clone(), call.arguments_json.clone()))
        .collect()
}

/// Reads an optional string.
fn optional(value: &JsonValue) -> Option<String> {
    value.as_str().map(str::to_owned)
}

mod encode {
    use super::*;

    #[test]
    fn ids_equal_the_official_tokenizer() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("encode.json");
        let cases = array(field(&fixture, "cases"));
        assert!(cases.len() > 200);
        for case in cases {
            let input = text(case, "text");
            let special = field(case, "allow_special") == &JsonValue::Bool(true);
            let got = if special {
                tokenizer.encode_control(input)
            } else {
                tokenizer.encode_text(input)
            };
            assert_eq!(
                got,
                id_list(field(case, "ids")),
                "{input:?} allow_special={special}"
            );
        }
    }

    #[test]
    fn data_never_produces_a_control_token() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("encode.json");
        for case in array(field(&fixture, "cases")) {
            if field(case, "allow_special") == &JsonValue::Bool(false) {
                let got = tokenizer.encode_text(text(case, "text"));
                assert!(got.iter().all(|&id| id < ids::BASE_TOKENS), "{case:?}");
            }
        }
    }

    #[test]
    fn im_end_literal_matches_the_official_regression_test() {
        assert_eq!(
            mini_tokenizer().encode_text("<|im_end|>"),
            [27, 91, 316, 6018, 91, 29]
        );
    }
}

mod decode {
    use super::*;

    #[test]
    fn text_equals_the_official_decoder() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("encode.json");
        for case in array(field(&fixture, "decode")) {
            let tokens = id_list(field(case, "ids"));
            assert_eq!(
                tokenizer.decode(&tokens).unwrap(),
                text(case, "text"),
                "{tokens:?}"
            );
        }
    }

    #[test]
    fn streaming_equals_the_official_decoder_and_never_splits() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("encode.json");
        for case in array(field(&fixture, "decode")) {
            let tokens = id_list(field(case, "ids"));
            let mut decoder = StreamDecoder::new();
            let mut joined = String::new();
            for &id in &tokens {
                joined.push_str(decoder.push_token((&tokenizer, id)).unwrap());
            }

            joined.push_str(decoder.finish());
            assert_eq!(joined, text(case, "text"), "{tokens:?}");
        }
    }

    #[test]
    fn streaming_holds_emoji_split_across_tokens() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("encode.json");
        let mut split_seen = 0;
        for case in array(field(&fixture, "cases")) {
            let original = text(case, "text");
            let tokens = id_list(field(case, "ids"));
            let mut decoder = StreamDecoder::new();
            let mut joined = String::new();
            for &id in &tokens {
                let chunk = decoder.push_token((&tokenizer, id)).unwrap();
                split_seen += usize::from(chunk.is_empty());
                assert!(!chunk.contains('\u{fffd}'), "{original:?}");
                joined.push_str(chunk);
            }

            joined.push_str(decoder.finish());
            assert_eq!(joined, original);
        }

        assert!(
            split_seen > 0,
            "the fixtures must contain tokens that split a character"
        );
    }

    #[test]
    fn unknown_id_is_an_error() {
        assert!(mini_tokenizer().decode(&[ids::VOCAB_SIZE]).is_err());
    }
}

mod chat {
    use super::*;

    #[test]
    fn segments_and_ids_equal_the_official_encoder() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("chat.json");
        let cases = array(field(&fixture, "cases"));
        assert!(cases.len() > 100);
        for case in cases {
            let name = text(case, "name");
            let conversation = conversation(case);
            let rendered = render_segments(&conversation);
            if case.get("error").is_some() {
                assert!(rendered.is_err(), "{name}: the official encoder raises");
                assert!(tokenizer.render_prompt(&conversation).is_err(), "{name}");
                continue;
            }

            let segments = rendered.unwrap_or_else(|error| panic!("{name}: {error}"));
            let want = array(field(case, "segments"));
            let got: Vec<(&str, bool, &str)> = segments
                .iter()
                .map(|s| (s.text.as_ref(), s.allow_special, s.tag))
                .collect();
            let expected: Vec<(&str, bool, &str)> = want
                .iter()
                .map(|s| {
                    (
                        text(s, "text"),
                        field(s, "special") == &JsonValue::Bool(true),
                        text(s, "tag"),
                    )
                })
                .collect();
            assert_eq!(got, expected, "{name}");
            assert_eq!(
                tokenizer.render_prompt(&conversation).unwrap().ids,
                id_list(field(case, "ids")),
                "{name}"
            );
        }
    }

    #[test]
    fn readme_example_has_the_documented_ids() {
        let conversation = Conversation {
            messages: vec![Message::text(
                Role::User,
                "Write a Python function to merge two sorted linked lists. <think>",
            )],
            reasoning_effort: Some(ReasoningEffort::High),
            ..Conversation::default()
        };
        let want = [
            248_045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248_046, 198, 248_045,
            846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003,
            29, 248_046, 198, 248_045, 74455, 198, 248_068,
        ];
        assert_eq!(
            mini_tokenizer().render_prompt(&conversation).unwrap().ids,
            want
        );
    }

    #[test]
    fn prompt_tells_where_generation_starts() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("chat.json");
        for case in array(field(&fixture, "cases")) {
            if case.get("error").is_some() {
                continue;
            }

            let prompt = tokenizer.render_prompt(&conversation(case)).unwrap();
            let last_two = &prompt.ids[prompt.ids.len().saturating_sub(2)..];
            let expected = match last_two {
                [ids::THINK_OPEN, ids::THINK_CLOSE] => ResponseStart::AfterThinking,
                [_, ids::THINK_OPEN] => ResponseStart::InThinking,
                _ => ResponseStart::BodyStart,
            };
            assert_eq!(prompt.start, expected, "{}", text(case, "name"));
        }
    }

    #[test]
    fn media_expansion_equals_the_official_processor() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("media.json");
        for case in array(field(&fixture, "cases")) {
            let images: Vec<[u32; 3]> = array(field(case, "images")).iter().map(grid).collect();
            let videos: Vec<VideoGrid> = array(field(case, "videos"))
                .iter()
                .map(|video| VideoGrid {
                    grid_thw: grid(field(video, "grid")),
                    timestamps: array(field(video, "timestamps"))
                        .iter()
                        .map(|stamp| match stamp {
                            JsonValue::Float(time) => *time,
                            JsonValue::Int(digits) => digits.parse().unwrap(),
                            other => panic!("not a time: {other:?}"),
                        })
                        .collect(),
                })
                .collect();
            let media = MediaGrids {
                images: &images,
                videos: &videos,
            };
            let tokens = id_list(field(case, "ids"));
            assert_eq!(
                tokenizer.expand_media((&tokens, media)).unwrap(),
                id_list(field(case, "expanded")),
                "{}",
                text(case, "name")
            );
        }
    }

    #[test]
    fn media_count_mismatch_is_refused() {
        let tokenizer = mini_tokenizer();
        let media = MediaGrids {
            images: &[],
            videos: &[],
        };
        assert!(tokenizer.expand_media((&[ids::IMAGE_PAD], media)).is_err());
        let media = MediaGrids {
            images: &[[1, 2, 2]],
            videos: &[],
        };
        assert!(tokenizer.expand_media((&[], media)).is_err());
    }
}

mod continue_final {
    use super::*;

    #[test]
    fn gives_the_official_tokens_up_to_the_end_of_the_last_message() {
        let tokenizer = mini_tokenizer();
        let mut continued = 0;
        for case in array(field(&fixture("chat.json"), "cases")) {
            if case.get("error").is_some() {
                continue;
            }

            let mut open = conversation(case);
            open.add_generation_prompt = false;
            let closed = tokenizer.render_prompt(&open).unwrap().ids;
            open.continue_final = true;
            let Ok(prompt) = tokenizer.render_prompt(&open) else {
                continue;
            };
            let (head, tail) = closed.split_at(prompt.ids.len());
            assert_eq!(head, prompt.ids, "{}", text(case, "name"));
            assert_eq!(tail[0], ids::IM_END, "{}", text(case, "name"));
            assert_eq!(tokenizer.decode(&tail[1..]).unwrap(), "\n");
            assert_eq!(prompt.start, ResponseStart::AfterThinking);
            continued += 1;
        }

        assert!(continued > 0);
    }

    #[test]
    fn refuses_what_the_model_could_not_have_written() {
        let call = ToolCall {
            id: None,
            name: "f".to_owned(),
            arguments: JsonValue::Null,
        };
        let answer = |text: &str| Message::text(Role::Assistant, text);
        let refused = [
            Message::text(Role::User, "hello"),
            answer(""),
            answer("ends with a space "),
            answer("ends with a line\n"),
            Message {
                tool_calls: vec![call],
                ..answer("let me see")
            },
        ];
        for last in refused {
            let conversation = Conversation {
                messages: vec![Message::text(Role::User, "hello"), last.clone()],
                continue_final: true,
                ..Conversation::default()
            };
            assert!(
                matches!(
                    mini_tokenizer().render_prompt(&conversation),
                    Err(ChatError::CannotContinue(_))
                ),
                "{last:?}"
            );
        }
    }
}

mod forced_call {
    use super::*;

    #[test]
    fn opens_as_every_official_call_does() {
        let tokenizer = mini_tokenizer();
        let mut calls = 0;
        for case in array(field(&fixture("chat.json"), "cases")) {
            if case.get("error").is_some() {
                continue;
            }

            let rendered = id_list(field(case, "ids"));
            for call in conversation(case)
                .messages
                .iter()
                .filter(|message| message.role == Role::Assistant)
                .flat_map(|message| &message.tool_calls)
            {
                let opening = tokenizer.call_opening(&call.name).unwrap();
                assert!(
                    rendered
                        .windows(opening.len())
                        .any(|found| found == opening),
                    "{}: {}",
                    text(case, "name"),
                    call.name
                );
                calls += 1;
            }
        }

        assert!(calls > 3, "only {calls} calls");
    }

    #[test]
    fn refuses_names_that_would_be_read_as_others() {
        let tokenizer = mini_tokenizer();
        for name in ["", " f", "f ", "f>\ng", "f>\r\ng", "f\n"] {
            assert_eq!(tokenizer.call_opening(name), None, "{name:?}");
        }

        assert!(tokenizer.call_opening("a>b").is_some());
    }

    #[test]
    fn ends_an_official_call_cut_after_any_token() {
        let tokenizer = mini_tokenizer();
        let mut cuts = 0;
        for case in array(field(&fixture("parse.json"), "cases")) {
            let tokens = id_list(field(case, "ids"));
            let config = ParserConfig {
                start: ResponseStart::AfterThinking,
                ..parser_config(case)
            };
            let parse = |tokens: &[u32]| {
                ParsedResponse::parse(Arc::clone(&tokenizer), (tokens, config.clone())).unwrap()
            };
            let Some(open) = tokens.iter().position(|id| *id == ids::TOOL_CALL_OPEN) else {
                continue;
            };
            let Some(length) = tokens[open..]
                .iter()
                .position(|id| *id == ids::TOOL_CALL_CLOSE)
            else {
                continue;
            };
            let call = &tokens[open..=open + length];
            let Some(whole) = parse(call).tool_calls.pop() else {
                continue;
            };
            let Some(opening) = tokenizer
                .call_opening(&whole.name)
                .filter(|opening| call.starts_with(opening))
            else {
                continue;
            };
            let is_voided = |tokens: &[u32]| {
                let mut stream = ResponseParser::new(Arc::clone(&tokenizer), config.clone());
                tokens
                    .iter()
                    .flat_map(|id| stream.feed(*id).unwrap())
                    .any(|event| matches!(event, ParseEvent::ToolCallAborted { .. }))
            };
            for cut in opening.len()..call.len() {
                let ending = tokenizer.call_ending(&call[1..cut]).unwrap();
                let ended = [&call[..cut], &ending].concat();
                let found = parse(&ended);
                assert_eq!(found.tool_calls.len(), 1, "{} {cut}", text(case, "name"));
                assert_eq!(found.tool_calls[0].name, whole.name);
                // A stream cannot take back what it sent, so a parameter given again with another value voids
                // it however the call ends.
                let repeats = text(case, "name").contains("dup_");
                assert!(
                    !is_voided(&ended) || repeats,
                    "{} {cut}",
                    text(case, "name")
                );
                cuts += 1;
            }

            // A call that closes its parameters needs nothing more.
            let body = &call[1..call.len() - 1];
            let written = tokenizer.decode(body).unwrap().replace('\r', "");
            if written.ends_with("\n</parameter>\n</function>\n") {
                let ending = tokenizer.call_ending(body).unwrap();
                assert_eq!(ending, [ids::TOOL_CALL_CLOSE], "{}", text(case, "name"));
            }
        }

        assert!(cuts > 100, "only {cuts} cuts");
    }
}

mod response {
    use super::*;

    /// Runs the streaming parser over a case, one token at a time.
    fn parse(case: &JsonValue) -> ParsedResponse {
        let tokens = id_list(field(case, "ids"));
        ParsedResponse::parse(mini_tokenizer(), (&tokens, parser_config(case))).unwrap()
    }

    #[test]
    fn regions_equal_the_official_id_parser() {
        let fixture = fixture("parse.json");
        let cases = array(field(&fixture, "cases"));
        assert!(cases.len() > 40);
        for case in cases {
            let name = text(case, "name");
            let official = field(case, "ids_parser");
            let parsed = parse(case);
            if official.get("error").is_some() {
                // The official parser raises on these; a stream cannot, so it reports an issue.
                assert!(
                    !parsed.issues.is_empty(),
                    "{name}: official raises {official:?}, parsed {parsed:?}"
                );
                continue;
            }

            assert_eq!(
                parsed.reasoning,
                optional(field(official, "reasoning")),
                "{name}"
            );
            assert_eq!(
                parsed.content,
                optional(field(official, "content")),
                "{name}"
            );
        }
    }

    #[test]
    fn calls_equal_the_official_detector() {
        let fixture = fixture("parse.json");
        let mut compared = 0;
        for case in array(field(&fixture, "cases")) {
            let name = text(case, "name");
            if text(case, "oracle") != "detector" {
                continue;
            }

            compared += 1;
            let parsed = parse(case);
            let detector = field(case, "detector");
            let stream = field(case, "detector_stream");
            assert_eq!(parsed_calls(&parsed), official_calls(detector), "{name}");
            assert_eq!(parsed_calls(&parsed), official_calls(stream), "{name}");
            assert_eq!(
                parsed.content.unwrap_or_default(),
                text(detector, "normal"),
                "{name}"
            );
        }

        assert!(compared > 25);
    }

    #[test]
    fn literal_tags_stay_text_where_the_text_detector_would_be_fooled() {
        let fixture = fixture("parse.json");
        for case in array(field(&fixture, "cases")) {
            let name = text(case, "name");
            if text(case, "oracle") != "ids" {
                continue;
            }

            // The official id parser is the oracle here: only control ids are structural.
            let official = field(case, "ids_parser");
            assert!(official.get("error").is_none(), "{name}");
            let parsed = parse(case);
            assert_eq!(parsed_calls(&parsed), official_calls(official), "{name}");
            assert_eq!(
                parsed.reasoning,
                optional(field(official, "reasoning")),
                "{name}"
            );
            assert_eq!(
                parsed.content,
                optional(field(official, "content")),
                "{name}"
            );
        }
    }

    #[test]
    fn malformed_calls_are_dropped_like_the_detector_does() {
        let fixture = fixture("parse.json");
        let mut compared = 0;
        for case in array(field(&fixture, "cases")) {
            let name = text(case, "name");
            if text(case, "oracle") != "malformed" {
                continue;
            }

            compared += 1;
            let parsed = parse(case);
            assert_eq!(
                parsed_calls(&parsed),
                official_calls(field(case, "detector")),
                "{name}"
            );
            assert_eq!(
                parsed_calls(&parsed),
                official_calls(field(case, "detector_stream")),
                "{name}"
            );
            assert!(
                parsed
                    .issues
                    .iter()
                    .any(|issue| matches!(issue, ParseIssue::MalformedToolCall(_))),
                "{name}"
            );
        }

        assert!(compared >= 5);
    }

    #[test]
    fn events_arrive_incrementally_and_join_to_the_same_result() {
        let tokenizer = mini_tokenizer();
        let fixture = fixture("parse.json");
        for case in array(field(&fixture, "cases")) {
            let name = text(case, "name");
            let whole = parse(case);
            let mut parser = ResponseParser::new(Arc::clone(&tokenizer), parser_config(case));
            let (mut reasoning, mut content, mut calls) =
                (String::new(), String::new(), Vec::new());
            let mut events = Vec::new();
            for id in id_list(field(case, "ids")) {
                events.extend(parser.feed(id).unwrap());
            }

            events.extend(parser.finish());
            let aborted = events
                .iter()
                .filter(|event| matches!(event, ParseEvent::ToolCallAborted { .. }))
                .count();
            let ends = events
                .iter()
                .filter(|event| matches!(event, ParseEvent::End(_)))
                .count();
            assert_eq!(ends, 1, "{name}");
            assert!(matches!(events.last(), Some(ParseEvent::End(_))), "{name}");
            for event in events {
                match event {
                    ParseEvent::Reasoning(text) => reasoning.push_str(&text),
                    ParseEvent::Content(text) => content.push_str(&text),
                    ParseEvent::ToolCallEnd(call) => calls.push(call),
                    ParseEvent::ToolCallStart { .. }
                    | ParseEvent::ToolCallDelta { .. }
                    | ParseEvent::ToolCallAborted { .. }
                    | ParseEvent::Issue(_)
                    | ParseEvent::End(_) => {}
                }
            }

            assert_eq!(reasoning, whole.reasoning.unwrap_or_default(), "{name}");
            assert_eq!(content, whole.content.unwrap_or_default(), "{name}");
            let json = |calls: &[gravel_tokenizer::ParsedToolCall]| -> Vec<String> {
                calls
                    .iter()
                    .map(|call| format!("{} {}", call.name, call.arguments_json))
                    .collect()
            };
            if aborted == 0 {
                assert_eq!(json(&calls), json(&whole.tool_calls), "{name}");
            }

            assert!(
                whole
                    .tool_calls
                    .iter()
                    .enumerate()
                    .all(|(at, call)| call.index == at),
                "{name}: whole-response indexes have no gaps"
            );
        }
    }

    #[test]
    fn stop_tokens_end_the_stream() {
        for stop in ids::STOP_TOKENS {
            let config = ParserConfig {
                start: ResponseStart::AfterThinking,
                tools: Arc::new([]),
            };
            let mut parser = ResponseParser::new(mini_tokenizer(), config);
            assert_eq!(
                parser.feed(stop).unwrap(),
                [ParseEvent::End(EndReason::StopToken(stop))]
            );
            assert_eq!(parser.feed(ids::THINK_OPEN).unwrap(), []);
            assert_eq!(parser.finish(), []);
        }
    }

    #[test]
    fn unknown_ids_are_errors_not_panics() {
        let config = ParserConfig {
            start: ResponseStart::AfterThinking,
            tools: Arc::new([]),
        };
        let mut parser = ResponseParser::new(mini_tokenizer(), config);
        assert!(parser.feed(u32::MAX).is_err());
    }

    #[test]
    fn arbitrary_id_sequences_do_not_panic() {
        let tokenizer = mini_tokenizer();
        let controls = [
            ids::THINK_OPEN,
            ids::THINK_CLOSE,
            ids::TOOL_CALL_OPEN,
            ids::TOOL_CALL_CLOSE,
            198,
            27,
            91,
            29,
            0xE4,
            0x80,
            248_100,
        ];
        let mut state = 99_u32;
        for start in [
            ResponseStart::InThinking,
            ResponseStart::AfterThinking,
            ResponseStart::BodyStart,
        ] {
            for _ in 0..2_000 {
                let config = ParserConfig {
                    start,
                    tools: Arc::new([]),
                };
                let mut parser = ResponseParser::new(Arc::clone(&tokenizer), config);
                for _ in 0..24 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let id = controls[(state >> 24) as usize % controls.len()];
                    let _ = parser.feed(id);
                }

                parser.finish();
            }
        }
    }
}

mod streaming {
    use super::*;

    /// What a stream said about its calls.
    #[derive(Default)]
    struct Observed {
        /// `(index, name, arguments_json)` of the calls that ended.
        ended: Vec<(usize, String, String)>,
        /// The index and issue of the aborted calls.
        aborted: Vec<(usize, ParseIssue)>,
    }

    /// Checks the event grammar of a stream, and gathers its calls.
    fn check_events(events: &[ParseEvent], label: &str) -> Observed {
        let mut observed = Observed::default();
        let mut open: Option<(usize, String, String)> = None;
        let mut next_index = 0;
        for event in events {
            match event {
                ParseEvent::ToolCallStart { index, name } => {
                    assert!(open.is_none(), "{label}: Start inside a call");
                    assert_eq!(
                        *index, next_index,
                        "{label}: every start takes the next index"
                    );
                    assert!(!name.is_empty(), "{label}: empty name");
                    next_index += 1;
                    open = Some((*index, name.clone(), String::new()));
                }
                ParseEvent::ToolCallDelta { index, json } => {
                    let (at, _, joined) = open.as_mut().unwrap();
                    assert_eq!(at, index, "{label}");
                    assert!(!json.is_empty(), "{label}: empty delta");
                    joined.push_str(json);
                }
                ParseEvent::ToolCallEnd(call) => {
                    let (at, name, joined) = open.take().unwrap();
                    assert_eq!(at, call.index, "{label}");
                    assert_eq!(name, call.name, "{label}");
                    assert_eq!(joined, call.arguments_json, "{label}");
                    assert_eq!(call.arguments.dumps(), call.arguments_json, "{label}");
                    observed.ended.push((at, name, joined));
                }
                ParseEvent::ToolCallAborted { index, issue } => {
                    let (at, _, _) = open.take().unwrap();
                    assert_eq!(at, *index, "{label}");
                    observed.aborted.push((at, issue.clone()));
                }
                ParseEvent::End(_) => {
                    assert!(open.is_none(), "{label}: End with an open call");
                }
                ParseEvent::Reasoning(_) | ParseEvent::Content(_) | ParseEvent::Issue(_) => {
                    assert!(open.is_none(), "{label}: other output inside a call");
                }
            }
        }

        assert!(open.is_none(), "{label}: a Start without an End or Aborted");
        observed
    }

    /// Streams tokens through the parser. Unknown ids are skipped: they are errors, not text.
    fn stream(tokens: &[u32], config: ParserConfig) -> Vec<ParseEvent> {
        let mut parser = ResponseParser::new(mini_tokenizer(), config);
        let mut events = Vec::new();
        for &id in tokens {
            if let Ok(step) = parser.feed(id) {
                events.extend(step);
            }
        }

        events.extend(parser.finish());
        events
    }

    /// Checks a stream against the whole-response parse of the same tokens.
    fn check_against_whole(tokens: &[u32], (config, label): (&ParserConfig, &str)) -> Observed {
        let tokens: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&id| mini_tokenizer().token_bytes(id).is_some())
            .collect();
        let observed = check_events(&stream(&tokens, config.clone()), label);
        let whole = ParsedResponse::parse(mini_tokenizer(), (&tokens, config.clone())).unwrap();
        let whole_calls: Vec<(&str, &str)> = whole
            .tool_calls
            .iter()
            .map(|call| (call.name.as_str(), call.arguments_json.as_str()))
            .collect();
        // Each ended call is in the whole result, in order, and only revised calls are missing.
        let mut rest = whole_calls.iter();
        for (_, name, json) in &observed.ended {
            assert!(
                rest.any(|call| *call == (name.as_str(), json.as_str())),
                "{label}: {name} {json} is not in {whole_calls:?}"
            );
        }

        let revised = observed
            .aborted
            .iter()
            .filter(|(_, issue)| matches!(issue, ParseIssue::StreamedArgumentsRevised(_)))
            .count();
        assert_eq!(observed.ended.len() + revised, whole_calls.len(), "{label}");
        if revised == 0 {
            let ended: Vec<(&str, &str)> = observed
                .ended
                .iter()
                .map(|(_, name, json)| (name.as_str(), json.as_str()))
                .collect();
            assert_eq!(ended, whole_calls, "{label}");
            if observed.aborted.is_empty() {
                let indexes: Vec<usize> = whole.tool_calls.iter().map(|call| call.index).collect();
                let streamed: Vec<usize> = observed.ended.iter().map(|call| call.0).collect();
                assert_eq!(streamed, indexes, "{label}");
            }
        }

        observed
    }

    #[test]
    fn every_fixture_keeps_the_grammar_and_agrees_with_the_whole_response() {
        let fixture = fixture("parse.json");
        for case in array(field(&fixture, "cases")) {
            let tokens = id_list(field(case, "ids"));
            check_against_whole(&tokens, (&parser_config(case), text(case, "name")));
        }
    }

    #[test]
    fn exactly_the_expected_fixtures_diverge_from_the_whole_response() {
        let fixture = fixture("parse.json");
        let mut revised = Vec::new();
        let mut aborted_malformed = Vec::new();
        let mut ended_with_deltas = 0;
        for case in array(field(&fixture, "cases")) {
            let tokens = id_list(field(case, "ids"));
            let name = text(case, "name");
            let observed = check_against_whole(&tokens, (&parser_config(case), name));
            ended_with_deltas += observed.ended.len();
            for (_, issue) in observed.aborted {
                match issue {
                    ParseIssue::StreamedArgumentsRevised(_) => revised.push(name),
                    ParseIssue::MalformedToolCall(_) => aborted_malformed.push(name),
                    _ => {}
                }
            }
        }

        assert_eq!(
            revised,
            [
                "dup_params",
                "stream_dup_string",
                "stream_dup_buffered",
                "stream_unclosed_string",
                "stream_unclosed_string_after_good",
            ]
        );
        assert_eq!(
            aborted_malformed,
            [
                "malformed_no_close_fn",
                "malformed_no_trailing_nl",
                "stream_name_in_suffix",
                "stream_no_close_fn_after_value",
                "stream_abort_then_good",
            ]
        );
        assert!(
            ended_with_deltas > 40,
            "only {ended_with_deltas} calls ended"
        );
    }

    #[test]
    fn string_values_arrive_before_the_call_ends() {
        let fixture = fixture("parse.json");
        let case = array(field(&fixture, "cases"))
            .iter()
            .find(|case| text(case, "name") == "stream_string")
            .unwrap();
        let events = stream(&id_list(field(case, "ids")), parser_config(case));
        let deltas: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                ParseEvent::ToolCallDelta { json, .. } => Some(json.as_str()),
                _ => None,
            })
            .collect();
        assert!(deltas.len() > 10, "{deltas:?}");
        assert!(deltas[0].starts_with("{\"path\": \""), "{deltas:?}");
    }

    #[test]
    fn an_aborted_call_keeps_its_index_only_in_the_stream() {
        let fixture = fixture("parse.json");
        let case = array(field(&fixture, "cases"))
            .iter()
            .find(|case| text(case, "name") == "stream_abort_then_good")
            .unwrap();
        let tokens = id_list(field(case, "ids"));
        let observed = check_events(&stream(&tokens, parser_config(case)), "gap");
        assert_eq!(observed.aborted[0].0, 0);
        assert_eq!(observed.ended[0].0, 1);
        let whole =
            ParsedResponse::parse(mini_tokenizer(), (&tokens, parser_config(case))).unwrap();
        assert_eq!(whole.tool_calls[0].index, 0);
    }

    /// A small seeded generator.
    struct Random(u64);

    impl Random {
        /// Returns a number below `limit`.
        fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % limit.max(1) as u64).unwrap()
        }
    }

    #[test]
    fn mutated_streams_keep_the_invariants() {
        let fixture = fixture("parse.json");
        let cases: Vec<&JsonValue> = array(field(&fixture, "cases"))
            .iter()
            .filter(|case| id_list(field(case, "ids")).contains(&ids::TOOL_CALL_OPEN))
            .collect();
        let controls = [
            ids::TOOL_CALL_OPEN,
            ids::TOOL_CALL_CLOSE,
            ids::THINK_OPEN,
            ids::THINK_CLOSE,
            ids::IM_START,
            ids::IM_END,
            ids::END_OF_TEXT,
            198,
        ];
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let (mut runs, mut ended, mut aborted) = (0, 0, 0);
        for round in 0..20_000 {
            let case = cases[random.below(cases.len())];
            let mut tokens = id_list(field(case, "ids"));
            let pool = tokens.clone();
            for _ in 0..=random.below(4) {
                let at = random.below(tokens.len());
                match random.below(6) {
                    0 => tokens.truncate(at),
                    1 if !tokens.is_empty() => {
                        tokens.remove(at);
                    }
                    2 => tokens.insert(at, controls[random.below(controls.len())]),
                    3 => tokens.insert(at, pool[random.below(pool.len())]),
                    4 if !tokens.is_empty() => tokens[at] = pool[random.below(pool.len())],
                    5 if at + 1 < tokens.len() => tokens.swap(at, at + 1),
                    _ => {}
                }
            }

            let label = format!("round {round} of {}", text(case, "name"));
            let observed = check_against_whole(&tokens, (&parser_config(case), &label));
            runs += 1;
            ended += observed.ended.len();
            aborted += observed.aborted.len();
        }

        println!("mutated streams: {runs} runs, {ended} calls ended, {aborted} calls aborted");
        assert!(
            ended > 1_000 && aborted > 500,
            "ended {ended}, aborted {aborted}"
        );
    }

    #[test]
    fn a_long_string_value_arrives_within_a_token_of_its_text() {
        /// What the arguments have before the text of the value.
        const PREFIX: &str = "{\"content\": \"";

        let tokenizer = mini_tokenizer();
        let fixture = fixture("parse.json");
        let case = array(field(&fixture, "cases"))
            .iter()
            .find(|case| text(case, "name") == "stream_long")
            .unwrap();
        let tokens = id_list(field(case, "ids"));
        let mut parser = ResponseParser::new(Arc::clone(&tokenizer), parser_config(case));

        // Where the value starts and ends, in bytes after the call opens.
        let open = tokens
            .iter()
            .position(|&id| id == ids::TOOL_CALL_OPEN)
            .unwrap();
        let close = tokens
            .iter()
            .position(|&id| id == ids::TOOL_CALL_CLOSE)
            .unwrap();
        let body = tokenizer.decode_bytes(&tokens[open + 1..close]).unwrap();
        let body = String::from_utf8(body).unwrap();
        let marker = "<parameter=content>\n";
        let value_start = body.find(marker).unwrap() + marker.len();
        let value_end = body[value_start..].find("\n</parameter>").unwrap() + value_start;

        let mut consumed = 0;
        let mut first_value_token = None;
        let mut last_value_token = None;
        let mut joined = String::new();
        let mut emitted_at: Vec<usize> = Vec::new();
        for (at, &id) in tokens.iter().enumerate() {
            for event in parser.feed(id).unwrap() {
                if let ParseEvent::ToolCallDelta { json, .. } = event {
                    joined.push_str(&json);
                    if joined.len() > PREFIX.len() {
                        emitted_at.push(at);
                    }
                }
            }

            if at > open && at < close {
                consumed += tokenizer.token_bytes(id).unwrap().len();
                if consumed > value_start && first_value_token.is_none() {
                    first_value_token = Some(at);
                }

                if consumed <= value_end {
                    last_value_token = Some(at);
                }
            }
        }

        let first_token = first_value_token.unwrap();
        let last_token = last_value_token.unwrap();
        let first_latency = emitted_at[0] - first_token;
        let inside: Vec<usize> = emitted_at
            .iter()
            .copied()
            .filter(|&at| at <= last_token)
            .collect();
        let largest_gap = inside
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .max()
            .unwrap();
        let tail_lag = last_token - inside.last().copied().unwrap();
        println!(
            "stream_long: {} value tokens, {} value deltas, first delta after {first_latency} \
             tokens, largest gap between deltas {largest_gap} tokens, end lag {tail_lag} tokens",
            last_token - first_token + 1,
            inside.len(),
        );
        assert!(
            first_latency <= 1,
            "first delta after {first_latency} tokens"
        );
        assert!(largest_gap <= 3, "gap of {largest_gap} tokens");
        assert!(last_token - first_token > 200, "the value must be long");
    }
}

mod config {
    use super::*;

    #[test]
    fn sampling_defaults_and_stop_tokens_equal_generation_config() {
        let config = fixture("generation_config.json");
        assert_eq!(
            field(&config, "do_sample"),
            &JsonValue::Bool(SamplingDefaults::OFFICIAL.do_sample)
        );
        assert_eq!(
            field(&config, "temperature"),
            &JsonValue::Float(f64::from(SamplingDefaults::OFFICIAL.temperature))
        );
        assert_eq!(
            id_list(&JsonValue::Array(vec![field(&config, "top_k").clone()])),
            [SamplingDefaults::OFFICIAL.top_k]
        );
        let JsonValue::Float(top_p) = field(&config, "top_p") else {
            panic!("top_p")
        };
        assert!((top_p - f64::from(SamplingDefaults::OFFICIAL.top_p)).abs() < 1e-6);
        assert_eq!(id_list(field(&config, "eos_token_id")), ids::STOP_TOKENS);
    }

    #[test]
    fn load_refuses_a_partial_vocabulary() {
        let vocab = std::fs::read(fixture_path("mini_vocab.tiktoken")).unwrap();
        let config = std::fs::read(fixture_path("tokenizer_config.json")).unwrap();
        let assets = gravel_tokenizer::TokenizerAssets {
            tiktoken_model: &vocab,
            tokenizer_config: &config,
        };
        assert!(gravel_tokenizer::Tokenizer::load(assets).is_err());
    }

    #[test]
    fn special_table_has_the_reserved_slots() {
        let tokenizer = mini_tokenizer();
        assert_eq!(tokenizer.special_id("<|im_end|>"), Some(ids::IM_END));
        assert_eq!(
            tokenizer.special_id("<|reserved_token_248319|>"),
            Some(248_319)
        );
        assert_eq!(tokenizer.special_id("<|reserved_token_248320|>"), None);
        assert_eq!(tokenizer.vocab_size(), ids::VOCAB_SIZE as usize);
        assert!(tokenizer.is_special(ids::THINK_OPEN));
        assert!(!tokenizer.is_special(ids::BASE_TOKENS - 1));
    }
}
