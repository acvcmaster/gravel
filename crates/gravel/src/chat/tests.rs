//! Tests of the chat's state and drawing, without a terminal or a server.

use clap::Parser as _;
use gravel_server::{
    BackendError, CancelToken, ContentPart, FinishReason, ImageSource, ModelInfo, ReasoningEffort,
    Role, Usage,
};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::style::Modifier;

use super::*;
use crate::cli::{Cli, Command};

/// A chat on a test terminal.
struct Bench {
    /// The state.
    app: App,
    /// The terminal.
    terminal: Terminal<TestBackend>,
    /// The current time, which only moves when told.
    now: Instant,
    /// The last request started.
    started: Option<(u64, ChatRequest)>,
}

impl Bench {
    /// Creates a chat of 60 by 16 cells with command line options.
    fn new(options: &[&str]) -> Self {
        let line = ["gravel", "chat"].iter().chain(options);
        let Command::Chat(args) = Cli::try_parse_from(line).unwrap().command else {
            panic!("parsed as another command");
        };
        let model = ModelInfo {
            id: "mock\u{1b}[31m".to_owned(),
            created: 0,
            owned_by: String::new(),
            context_length: 4096,
            supports_response_format: false,
        };
        Self {
            app: App::new(model, args.generation.clone()),
            terminal: Terminal::new(TestBackend::new(60, 16)).unwrap(),
            now: Instant::now(),
            started: None,
        }
    }

    /// Presses a key with modifiers.
    fn press(&mut self, (code, modifiers): (KeyCode, KeyModifiers)) -> Effect {
        match self.app.key((KeyEvent::new(code, modifiers), self.now)) {
            Effect::Start(id, request) => {
                self.started = Some((id, *request));
                Effect::None
            }
            effect => effect,
        }
    }

    /// Presses a plain key.
    fn key(&mut self, code: KeyCode) -> Effect {
        self.press((code, KeyModifiers::NONE))
    }

    /// Presses a key with Ctrl.
    fn control(&mut self, c: char) -> Effect {
        self.press((KeyCode::Char(c), KeyModifiers::CONTROL))
    }

    /// Types a text and presses Enter.
    fn send(&mut self, text: &str) -> Effect {
        self.app.paste(text);
        self.key(KeyCode::Enter)
    }

    /// Delivers an event of the last request.
    fn event(&mut self, event: BackendEvent) {
        let id = self.started.as_ref().unwrap().0;
        self.app.update(Update {
            id,
            at: self.now,
            event: Some(event),
        });
    }

    /// Delivers a piece of the answer.
    fn say(&mut self, text: &str) {
        self.event(BackendEvent::TextDelta(text.to_owned()));
    }

    /// Delivers the end of the answer.
    fn finish(&mut self) {
        self.event(BackendEvent::Finish(FinishReason::Stop));
    }

    /// The token of the last request.
    fn cancel_token(&self) -> &CancelToken {
        &self.started.as_ref().unwrap().1.cancel
    }

    /// The roles of the last request.
    fn roles(&self) -> Vec<Role> {
        let messages = &self.started.as_ref().unwrap().1.messages;
        messages.iter().map(|message| message.role).collect()
    }

    /// Draws, and returns the rows without trailing spaces.
    fn draw(&mut self) -> Vec<String> {
        let (app, now) = (&mut self.app, self.now);
        self.terminal
            .draw(|frame| view::draw(frame, (app, now)))
            .unwrap();
        let buffer = self.terminal.backend().buffer();
        let width = usize::from(buffer.area.width).max(1);
        let rows = buffer.content.chunks(width);
        rows.map(|row| {
            let mut text = String::new();
            let mut skip = 0;
            for cell in row {
                if skip > 0 {
                    skip -= 1;
                    continue;
                }

                skip = unicode_width::UnicodeWidthStr::width(cell.symbol()).saturating_sub(1);
                text.push_str(cell.symbol());
            }
            text.trim_end().to_owned()
        })
        .collect()
    }

    /// Draws, and returns the screen as one text.
    fn screen(&mut self) -> String {
        self.draw().join("\n")
    }
}

mod sending {
    use super::*;

    #[test]
    fn carries_the_history_and_the_options() {
        let mut bench = Bench::new(&[
            "--system",
            "s",
            "--seed",
            "4",
            "--effort",
            "low",
            "--max-tokens",
            "9",
            "--stop",
            "X",
        ]);
        bench.send("one");
        bench.event(BackendEvent::ReasoningDelta("hm".to_owned()));
        bench.say("first");
        bench.finish();
        bench.send("two");
        assert_eq!(
            bench.roles(),
            [Role::System, Role::User, Role::Assistant, Role::User]
        );
        let request = &bench.started.as_ref().unwrap().1;
        assert_eq!(request.messages[2].reasoning.as_deref(), Some("hm"));
        assert_eq!(request.sampling.seed, Some(4));
        assert_eq!(request.reasoning, Some(ReasoningEffort::Low));
        assert_eq!(
            (request.max_tokens, request.stop.as_slice()),
            (Some(9), &["X".to_owned()][..])
        );
    }

    #[test]
    fn waits_for_the_answer_and_keeps_the_draft() {
        let mut bench = Bench::new(&[]);
        bench.send("one");
        bench.started = None;
        bench.send("two");
        assert!(bench.started.is_none());
        assert_eq!(bench.app.editor.text(), "two");
        assert!(bench.screen().contains("still coming"));
    }

    #[test]
    fn needs_some_text() {
        let mut bench = Bench::new(&[]);
        bench.send(" \n ");
        assert!(bench.started.is_none());
    }

    #[test]
    fn takes_several_lines() {
        let mut bench = Bench::new(&[]);
        bench.key(KeyCode::Char('a'));
        bench.press((KeyCode::Enter, KeyModifiers::ALT));
        bench.key(KeyCode::Char('b'));
        bench.control('j');
        bench.app.paste("c\rd");
        bench.key(KeyCode::Enter);
        let messages = &bench.started.as_ref().unwrap().1.messages;
        assert_eq!(
            messages[0].content,
            [ContentPart::Text("a\nb\nc\nd".to_owned())]
        );
    }
}

mod stopping {
    use super::*;

    #[test]
    fn keeps_the_partial_answer() {
        for key in [KeyCode::Esc, KeyCode::Char('c')] {
            let mut bench = Bench::new(&[]);
            bench.send("one");
            bench.say("partial answer");
            bench.press((key, KeyModifiers::CONTROL));
            assert!(bench.cancel_token().is_cancelled());
            bench.say(" and late news");
            let screen = bench.screen();
            assert!(
                screen.contains("partial answer\n[stopped by you]"),
                "{screen}"
            );
            assert!(!screen.contains("late"), "{screen}");
            bench.send("two");
            assert_eq!(bench.roles(), [Role::User, Role::Assistant, Role::User]);
        }
    }

    #[test]
    fn leaves_with_ctrl_c_only_when_pressed_twice() {
        let mut bench = Bench::new(&[]);
        bench.app.paste("draft");
        assert!(matches!(bench.control('c'), Effect::None));
        assert_eq!(bench.app.editor.text(), "");
        assert!(matches!(bench.control('c'), Effect::None));
        assert!(bench.screen().contains("Ctrl+C again leaves"));
        bench.key(KeyCode::Char('x'));
        bench.key(KeyCode::Backspace);
        assert!(matches!(bench.control('c'), Effect::None));
        assert!(matches!(bench.control('c'), Effect::Quit));
    }

    #[test]
    fn leaves_with_ctrl_d_only_without_a_draft() {
        let mut bench = Bench::new(&[]);
        bench.app.paste("x");
        assert!(matches!(bench.control('d'), Effect::None));
        bench.key(KeyCode::Backspace);
        assert!(matches!(bench.control('d'), Effect::Quit));
    }
}

mod failing {
    use super::*;

    #[test]
    fn keeps_the_chat_going() {
        let mut bench = Bench::new(&[]);
        bench.send("one");
        bench.say("part");
        let why = "broken\u{1b}[2J\nserver".to_owned();
        bench.event(BackendEvent::Error(BackendError::Internal(why)));
        let screen = bench.screen();
        assert!(screen.contains("part\n[failed: broken server]"), "{screen}");
        assert!(!bench.app.is_running());
        bench.send("/retry");
        assert_eq!(bench.roles(), [Role::User]);
        assert!(!bench.screen().contains("part"));
    }

    #[test]
    fn notices_an_end_without_a_finish_reason() {
        let mut bench = Bench::new(&[]);
        bench.send("one");
        let id = bench.started.as_ref().unwrap().0;
        let at = bench.now;
        bench.app.update(Update {
            id,
            at,
            event: None,
        });
        assert!(bench.screen().contains("without a finish reason"));
    }
}

mod commands {
    use super::*;

    #[test]
    fn change_the_next_request() {
        let mut bench = Bench::new(&["--system", "old"]);
        bench.send("/system new");
        bench.send("/effort none");
        assert!(matches!(bench.send("/image a.png"), Effect::LoadImage(name) if name == "a.png"));
        let image = ImageSource::Url("http://h/a.png".to_owned());
        bench.app.image_loaded(("a.png", Ok(image.clone())));
        assert!(bench.screen().contains("message with a.png"));
        bench.send("look");
        let request = &bench.started.as_ref().unwrap().1;
        assert_eq!(
            request.messages[0].content,
            [ContentPart::Text("new".to_owned())]
        );
        assert_eq!(request.messages[1].content[0], ContentPart::Image(image));
        assert_eq!(request.reasoning, Some(ReasoningEffort::Off));
        assert_eq!(bench.app.image_names().len(), 0);
        bench.finish();
        bench.send("/system -");
        bench.send("/effort default");
        bench.send("again");
        // The first answer had nothing, and its question stays. The system message is gone.
        assert_eq!(bench.roles(), [Role::User, Role::User]);
        assert_eq!(bench.started.as_ref().unwrap().1.reasoning, None);
    }

    #[test]
    fn clear_the_conversation() {
        let mut bench = Bench::new(&[]);
        bench.send("one");
        bench.say("answer");
        bench.finish();
        bench.send("/clear");
        let screen = bench.screen();
        assert!(
            !screen.contains("answer") && screen.contains("cleared"),
            "{screen}"
        );
        bench.send("two");
        assert_eq!(bench.roles(), [Role::User]);
    }

    #[test]
    fn report_mistakes_and_keep_them_for_correction() {
        let mut bench = Bench::new(&[]);
        bench.send("/hepl");
        assert!(bench.screen().contains("unknown command /hepl"));
        assert_eq!(bench.app.editor.text(), "/hepl");
        bench.control('u');
        bench
            .app
            .image_loaded(("x", Err(anyhow::anyhow!("cannot read x"))));
        assert!(bench.screen().contains("cannot read x"));
        bench.send("/help");
        assert!(bench.screen().contains("Ctrl+D"));
        assert!(matches!(bench.send("/quit"), Effect::Quit));
    }
}

mod drawing {
    use super::*;

    #[test]
    fn shows_a_whole_exchange() {
        let mut bench = Bench::new(&[]);
        bench.send("What is 東京?");
        bench.now += Duration::from_millis(300);
        bench.event(BackendEvent::ReasoningDelta("A city.".to_owned()));
        bench.now += Duration::from_secs(1);
        bench.say("\n\nThe capital of Japan 🗼");
        bench.event(BackendEvent::Usage(Usage {
            prompt_tokens: 8,
            completion_tokens: 41,
            ..Usage::default()
        }));
        bench.finish();
        bench.app.paste("thanks");
        let want = [
            "Chatting with mock. Enter sends, /help lists the commands",
            "and keys.",
            "",
            "you",
            "What is 東京?",
            "",
            "assistant",
            "▾ reasoning, 2 words (Ctrl+R hides)",
            "A city.",
            "The capital of Japan 🗼",
            "",
            "",
            "",
        ];
        let screen = bench.draw();
        assert_eq!(screen[..13], want);
        assert!(screen[13].starts_with(" message ─"), "{screen:?}");
        assert_eq!(screen[14], "thanks");
        assert_eq!(
            screen[15],
            "mock · ready · 40.0 tok/s · TTFT 300 ms · cache 0%"
        );
        bench.terminal.backend_mut().assert_cursor_position((6, 14));
    }

    #[test]
    fn shows_the_cache_ratio_once_it_is_known() {
        let mut bench = Bench::new(&[]);
        let usage = |cached_prompt_tokens, completion_tokens| {
            BackendEvent::Usage(Usage {
                prompt_tokens: 1000,
                cached_prompt_tokens,
                completion_tokens,
                ..Usage::default()
            })
        };
        bench.send("q");
        bench.event(usage(0, 0));
        assert!(!bench.screen().contains("cache"));
        bench.event(usage(973, 0));
        let screen = bench.screen();
        assert!(screen.ends_with("cache 97% · output 0"), "{screen}");
        bench.say("a");
        bench.event(usage(973, 2));
        bench.finish();
        // It goes before what is longer, on any width that has room for it.
        for (width, shown) in [(36, true), (35, false)] {
            bench.terminal.backend_mut().resize(width, 16);
            assert_eq!(bench.screen().contains("cache 97%"), shown, "{width}");
        }

        bench.terminal.backend_mut().resize(60, 16);
        bench.send("again");
        assert!(!bench.screen().contains("cache"), "the last answer's");
    }

    #[test]
    fn dims_and_hides_reasoning() {
        let mut bench = Bench::new(&[]);
        bench.send("q");
        bench.event(BackendEvent::ReasoningDelta("secret plan".to_owned()));
        let row = bench
            .draw()
            .iter()
            .position(|row| row == "secret plan")
            .unwrap();
        let cell = &bench.terminal.backend().buffer()[(0, u16::try_from(row).unwrap())];
        assert!(cell.modifier.contains(Modifier::DIM));
        bench.control('r');
        let screen = bench.screen();
        assert!(!screen.contains("secret plan"), "{screen}");
        assert!(
            screen.contains("▸ reasoning, 2 words (Ctrl+R shows)"),
            "{screen}"
        );
    }

    #[test]
    fn marks_streaming_figures_as_approximate() {
        let mut bench = Bench::new(&[]);
        bench.send("q");
        bench.now += Duration::from_millis(1500);
        assert!(bench.screen().ends_with("mock · waiting 1.5 s · output ~0"));
        bench.say("some");
        bench.now += Duration::from_secs(1);
        bench.say("more text");
        let screen = bench.screen();
        assert!(
            screen.ends_with("mock · answering · ~3.0 tok/s · TTFT 1.5 s · output ~4"),
            "{screen}"
        );
    }

    #[test]
    fn never_lets_escape_sequences_through() {
        let mut bench = Bench::new(&[]);
        bench.app.paste("\u{1b}[31mq\u{9b}0m");
        bench.key(KeyCode::Enter);
        for piece in [
            "a\u{1b}",
            "]52;c;ZXZpbA==",
            "\u{7}b\u{1b}[",
            "2Jc\u{202e}\u{8}",
        ] {
            bench.say(piece);
            let screen = bench.screen();
            let bad = |c: char| (c.is_control() && c != '\n') || c == '\u{202e}';
            assert!(!screen.contains(bad), "{screen:?}");
            assert!(!screen.contains("ZXZpbA"), "{screen}");
        }
        assert!(bench.screen().contains("\nabc\n"));
    }

    #[test]
    fn stays_put_while_reading_and_tells_how_to_return() {
        let mut bench = Bench::new(&[]);
        bench.send("count");
        (0..100).for_each(|n| bench.say(&format!("line {n}\n")));
        bench.draw();
        bench.key(KeyCode::PageUp);
        bench.key(KeyCode::Up);
        let before = bench.draw();
        (100..200).for_each(|n| bench.say(&format!("line {n}\n")));
        let after = bench.draw();
        assert_eq!(after[..13], before[..13]);
        assert!(after[13].ends_with("rows below, Ctrl+End"), "{after:?}");
        bench.press((KeyCode::End, KeyModifiers::CONTROL));
        assert!(bench.screen().contains("line 199"));
    }

    #[test]
    fn survives_any_size() {
        let mut bench = Bench::new(&[]);
        bench.send("日本語 and a long question that wraps on most widths");
        bench.say(&"word 👩‍👩‍👧 日本語 ".repeat(200));
        bench
            .app
            .paste("a draft\nof several\nlines with 日本語 and so on and so forth");
        bench.draw();
        bench.key(KeyCode::PageUp);
        for (width, height) in [(1, 1), (2, 2), (3, 40), (200, 3), (7, 5), (0, 0), (60, 16)] {
            bench.terminal.backend_mut().resize(width, height);
            bench.draw();
            bench.key(KeyCode::Up);
            bench.key(KeyCode::PageUp);
            bench.draw();
        }
        assert!(bench.screen().contains("日本語"));
    }

    #[test]
    fn fills_the_screen_after_it_grows() {
        let mut bench = Bench::new(&[]);
        bench.send("q");
        (0..50).for_each(|n| bench.say(&format!("line {n}\n")));
        bench.draw();
        bench.terminal.backend_mut().resize(80, 30);
        let screen = bench.draw();
        assert_eq!(screen[0], "line 24");
        assert_eq!(screen[25], "line 49");
    }

    #[test]
    fn keeps_the_cursor_of_a_long_draft_in_view() {
        let mut bench = Bench::new(&[]);
        bench.app.paste(&"x\n".repeat(30));
        bench.app.paste("last");
        let screen = bench.draw();
        assert_eq!(screen[14], "last");
        bench.terminal.backend_mut().assert_cursor_position((4, 14));
    }
}

mod reconnecting {
    use super::*;

    #[test]
    fn shows_in_the_status_line_while_an_answer_is_coming() {
        let mut bench = Bench::new(&[]);
        bench.app.reconnecting = true;
        assert!(!bench.screen().contains("reconnecting"));
        bench.send("hi");
        assert!(bench.screen().contains("reconnecting"));
        bench.app.reconnecting = false;
        assert!(!bench.screen().contains("reconnecting"));
    }
}

mod wait_for_requests {
    use super::*;

    #[test]
    fn ends_when_the_last_request_does() {
        let (sender, updates) = channel();
        let start = Instant::now();
        let request = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop::<Sender<Update>>(sender);
        });
        wait_for_requests(&updates);
        assert!(start.elapsed() >= Duration::from_millis(50));
        assert!(start.elapsed() < STOP_WAIT);
        request.join().unwrap();
    }
}

mod pump {
    use super::*;
    use crate::remote::Link;
    use gravel_server::mock::MockBackend;

    #[test]
    fn passes_on_a_whole_answer_and_its_end() {
        let source = Source {
            backend: Arc::new(MockBackend::new()),
            link: Link::default(),
        };
        let mut bench = Bench::new(&[]);
        let (sender, updates) = channel();
        for (question, want) in [
            ("hi", "Hello from the mock backend."),
            ("__reject__", "[refused: the mock rejects this request]"),
            (
                "__stream_error__",
                "partial\n[failed: the mock failed in mid-stream]",
            ),
        ] {
            bench.send(question);
            let (id, request) = bench.started.take().unwrap();
            super::super::pump(&source, (id, request, &sender));
            for update in updates.try_iter() {
                bench.app.update(update);
            }
            assert!(!bench.app.is_running());
            let screen = bench.screen();
            assert!(screen.contains(want), "{screen}");
        }
    }
}
