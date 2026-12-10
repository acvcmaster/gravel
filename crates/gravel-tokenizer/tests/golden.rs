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
    Conversation, EndReason, JsonValue, MediaGrids, Message, ParseEvent, ParseIssue,
    ParsedResponse, ParserConfig, ReasoningEffort, ResponseParser, ResponseStart, Role,
    SamplingDefaults, StreamDecoder, VideoGrid, ids, render_segments,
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
                    ParseEvent::ToolCall(call) => calls.push(call),
                    ParseEvent::Issue(_) | ParseEvent::End(_) => {}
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
            assert_eq!(json(&calls), json(&whole.tool_calls), "{name}");
            assert!(
                calls.iter().enumerate().all(|(at, call)| call.index == at),
                "{name}"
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
