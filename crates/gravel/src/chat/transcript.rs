//! The conversation and its layout: what was said, how it wraps, and which rows are on the screen.

use gravel_server::{ContentPart, FinishReason, ImageSource, Message, Role};

use super::wrap::{clip, wrap};
use crate::sanitize::Sanitizer;

/// Text from the model. What goes back to the server is the original; what is shown is filtered.
#[derive(Debug, Default)]
pub struct ModelText {
    /// The text as it came.
    raw: String,
    /// The text without control and escape sequences.
    shown: String,
    /// The filter between the two.
    filter: Sanitizer,
}

impl ModelText {
    /// Adds a piece.
    pub fn push(&mut self, text: &str) {
        self.raw.push_str(text);
        self.shown.push_str(&self.filter.push(text));
    }

    /// Whether nothing came yet.
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }
}

/// How an answer stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It is still coming.
    Running,
    /// The model finished.
    Finished(FinishReason),
    /// The user stopped it.
    Cancelled,
    /// It failed; holds the reason, already filtered.
    Failed(String),
    /// The engine did not take the request as it was, for example because it is too long; holds the reason, already
    /// filtered.
    Refused(String),
}

/// A user's message.
#[derive(Debug)]
pub struct Question {
    /// The text.
    pub text: String,
    /// The images, with the names the user gave.
    pub images: Vec<(String, ImageSource)>,
}

/// A model's answer.
#[derive(Debug)]
pub struct Answer {
    /// The reasoning.
    pub reasoning: ModelText,
    /// The answer proper.
    pub text: ModelText,
    /// How it stands.
    pub outcome: Outcome,
}

/// Something in the transcript.
#[derive(Debug)]
pub enum Entry {
    /// A user's message.
    Question(Question),
    /// A model's answer.
    Answer(Answer),
    /// A message from the program, which the model never sees.
    Notice(String),
    /// The same, about a mistake or failure.
    Problem(String),
}

/// The parts of an entry, in the order they are shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    /// Who speaks.
    Heading,
    /// The line about the reasoning.
    ReasoningHeading,
    /// The reasoning.
    Reasoning,
    /// The text.
    Text,
    /// How the answer ended, if not normally.
    Footer,
    /// The empty row after the entry.
    Gap,
}

/// A place in the transcript that stays the same when the layout changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Anchor {
    /// The entry.
    entry: usize,
    /// The part of it.
    part: Part,
    /// The byte in the part.
    offset: usize,
}

/// How a row looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    /// The user's heading.
    User,
    /// The model's heading.
    Model,
    /// Plain text.
    Plain,
    /// Reasoning.
    Dim,
    /// A notice.
    Notice,
    /// A problem.
    Problem,
}

/// A row of the transcript.
#[derive(Debug, PartialEq, Eq)]
pub struct Row {
    /// What to show.
    pub text: String,
    /// How it looks.
    pub tone: Tone,
    /// Where it is in its entry.
    place: (Part, usize),
}

/// What the screen shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scroll {
    /// The end, as it grows.
    Follow,
    /// The rows from this place on, whatever comes after.
    At(Anchor),
}

/// The conversation.
#[derive(Debug)]
pub struct Transcript {
    /// What was said.
    entries: Vec<Entry>,
    /// The rows of each entry, if they are up to date.
    rows: Vec<Option<Vec<Row>>>,
    /// The size of the view in cells.
    size: (usize, usize),
    /// Whether the reasoning is shown.
    show_reasoning: bool,
    /// What the screen shows.
    scroll: Scroll,
}

/// Collects the rows of an entry.
struct RowSink {
    /// The width in cells.
    width: usize,
    /// The rows so far.
    rows: Vec<Row>,
}

impl RowSink {
    /// Adds wrapped text.
    fn add(&mut self, (text, tone, part): (&str, Tone, Part)) {
        self.rows
            .extend(wrap(text, self.width).into_iter().map(|row| Row {
                text: row.text,
                tone,
                place: (part, row.start),
            }));
    }

    /// Adds text from the model, without the empty lines around it.
    fn add_model(&mut self, (text, tone, part): (&ModelText, Tone, Part)) {
        let start = text.shown.trim_start_matches('\n');
        if start.trim_end().is_empty() {
            return;
        }

        self.add((start.trim_end(), tone, part));
    }
}

/// The words in a text, with its unit.
fn word_count(text: &str) -> String {
    match text.split_whitespace().count() {
        1 => "1 word".to_owned(),
        count => format!("{count} words"),
    }
}

/// Lays an answer out.
fn answer_rows(answer: &Answer, (sink, show_reasoning): (&mut RowSink, bool)) {
    sink.add(("assistant", Tone::Model, Part::Heading));
    if !answer.reasoning.is_empty() {
        let (arrow, action) = if show_reasoning {
            ('▾', "hides")
        } else {
            ('▸', "shows")
        };
        let words = word_count(&answer.reasoning.shown);
        let heading = format!("{arrow} reasoning, {words} (Ctrl+R {action})");
        // One row at any width, so that it is a whole place to scroll to when the rest is hidden.
        let heading = clip(&heading, sink.width);
        sink.add((&heading, Tone::Dim, Part::ReasoningHeading));
        if show_reasoning {
            sink.add_model((&answer.reasoning, Tone::Dim, Part::Reasoning));
        }
    }

    sink.add_model((&answer.text, Tone::Plain, Part::Text));
    let no_answer = if answer.text.is_empty() {
        " There is no answer yet: the next message goes on from here, and /retry asks again."
    } else {
        ""
    };
    let footer = match &answer.outcome {
        Outcome::Finished(FinishReason::Stop | FinishReason::StopSequence(_))
            if answer.text.is_empty() =>
        {
            (
                format!("[the model stopped without an answer]{no_answer}"),
                Tone::Notice,
            )
        }
        Outcome::Running
        | Outcome::Finished(FinishReason::Stop | FinishReason::StopSequence(_)) => {
            return;
        }
        Outcome::Finished(FinishReason::Length) => (
            format!("[stopped at the token limit]{no_answer}"),
            Tone::Notice,
        ),
        Outcome::Finished(FinishReason::ToolCalls) => (
            format!("[stopped for a tool call]{no_answer}"),
            Tone::Notice,
        ),
        Outcome::Cancelled => (format!("[stopped by you]{no_answer}"), Tone::Notice),
        Outcome::Failed(why) => (format!("[failed: {why}]{no_answer}"), Tone::Problem),
        Outcome::Refused(why) => (
            format!(
                "[refused: {why}] Later messages leave this question out, because with it they would be refused too."
            ),
            Tone::Problem,
        ),
    };
    sink.add((&footer.0, footer.1, Part::Footer));
}

/// Lays an entry out.
fn entry_rows(entry: &Entry, (width, show_reasoning): (usize, bool)) -> Vec<Row> {
    let mut sink = RowSink {
        width,
        rows: Vec::new(),
    };
    match entry {
        Entry::Question(question) => {
            let names: Vec<&str> = question
                .images
                .iter()
                .map(|(name, _)| name.as_str())
                .collect();
            let heading = match names.as_slice() {
                [] => "you".to_owned(),
                names => format!("you, with {}", names.join(", ")),
            };
            sink.add((&heading, Tone::User, Part::Heading));
            if !question.text.is_empty() {
                sink.add((&question.text, Tone::Plain, Part::Text));
            }
        }
        Entry::Answer(answer) => answer_rows(answer, (&mut sink, show_reasoning)),
        Entry::Notice(text) => sink.add((text, Tone::Notice, Part::Text)),
        Entry::Problem(text) => sink.add((text, Tone::Problem, Part::Text)),
    }
    sink.add(("", Tone::Plain, Part::Gap));
    sink.rows
}

impl Default for Transcript {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            rows: Vec::new(),
            size: (80, 24),
            show_reasoning: true,
            scroll: Scroll::Follow,
        }
    }
}

impl Transcript {
    /// Whether nothing was said yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Adds an entry.
    pub fn push(&mut self, entry: Entry) {
        self.entries.push(entry);
        self.rows.push(None);
    }

    /// Adds a question and the answer to come, and shows them.
    pub fn ask(&mut self, question: Question) {
        self.push(Entry::Question(question));
        self.start_answer();
    }

    /// Starts an answer and shows it.
    fn start_answer(&mut self) {
        self.push(Entry::Answer(Answer {
            reasoning: ModelText::default(),
            text: ModelText::default(),
            outcome: Outcome::Running,
        }));
        self.scroll = Scroll::Follow;
    }

    /// Removes everything after the last question, and starts its answer anew. Returns false if
    /// there is no question.
    pub fn ask_again(&mut self) -> bool {
        let question = |entry: &Entry| matches!(entry, Entry::Question(_));
        let Some(last) = self.entries.iter().rposition(question) else {
            return false;
        };
        self.entries.truncate(last + 1);
        self.rows.truncate(last + 1);
        self.start_answer();
        true
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.rows.clear();
        self.scroll = Scroll::Follow;
    }

    /// Changes the last answer.
    pub fn update_answer(&mut self, change: impl FnOnce(&mut Answer)) {
        let mut entries = self.entries.iter_mut().zip(&mut self.rows).rev();
        let last = entries.find_map(|(entry, rows)| match entry {
            Entry::Answer(answer) => Some((answer, rows)),
            _ => None,
        });
        if let Some((answer, rows)) = last {
            change(answer);
            *rows = None;
        }
    }

    /// The last answer.
    pub fn last_answer(&self) -> Option<&Answer> {
        self.entries.iter().rev().find_map(|entry| match entry {
            Entry::Answer(answer) => Some(answer),
            _ => None,
        })
    }

    /// The conversation for the server. Nothing that the user asked is left out, however its answer ended: the model's
    /// format does not need turns that alternate, and an answer without a text goes back as the reasoning that the
    /// model wrote. Only a question that was refused is left out, because everything after it would be refused too.
    pub fn messages(&self) -> Vec<Message> {
        let mut messages = Vec::new();
        for entry in &self.entries {
            match entry {
                Entry::Question(question) => messages.push(question_message(question)),
                Entry::Answer(answer) if matches!(answer.outcome, Outcome::Refused(_)) => {
                    messages.pop();
                }
                Entry::Answer(answer)
                    if answer.outcome != Outcome::Running
                        && !(answer.text.is_empty() && answer.reasoning.is_empty()) =>
                {
                    let text = Some(answer.text.raw.clone()).filter(|text| !text.is_empty());
                    let reasoning = answer.reasoning.raw.clone();
                    messages.push(Message {
                        reasoning: Some(reasoning).filter(|text| !text.is_empty()),
                        ..Message::new(
                            Role::Assistant,
                            text.map(ContentPart::Text).into_iter().collect(),
                        )
                    });
                }
                Entry::Answer(_) | Entry::Notice(_) | Entry::Problem(_) => {}
            }
        }

        messages
    }

    /// Sets the size of the view in cells.
    pub fn resize(&mut self, size: (usize, usize)) {
        if size.0 != self.size.0 {
            self.rows.fill_with(|| None);
        }

        self.size = size;
        self.lay_out();
    }

    /// Shows or hides the reasoning.
    pub fn toggle_reasoning(&mut self) {
        self.show_reasoning = !self.show_reasoning;
        self.rows.fill_with(|| None);
    }

    /// Lays out what changed.
    fn lay_out(&mut self) {
        let settings = (self.size.0, self.show_reasoning);
        for (entry, rows) in self.entries.iter().zip(&mut self.rows) {
            rows.get_or_insert_with(|| entry_rows(entry, settings));
        }
    }

    /// All rows with their places.
    fn all_rows(&self) -> impl Iterator<Item = (Anchor, &Row)> {
        self.rows.iter().enumerate().flat_map(|(entry, rows)| {
            rows.iter().flatten().map(move |row| {
                let (part, offset) = row.place;
                let anchor = Anchor {
                    entry,
                    part,
                    offset,
                };
                (anchor, row)
            })
        })
    }

    /// The number of rows.
    fn row_count(&self) -> usize {
        self.rows.iter().flatten().map(Vec::len).sum()
    }

    /// The first row of the last page.
    fn last_top(&self) -> usize {
        self.row_count().saturating_sub(self.size.1)
    }

    /// The first row on the screen: the last one at or before the place it is anchored to.
    fn top(&self) -> usize {
        let Scroll::At(target) = self.scroll else {
            return self.last_top();
        };
        let before = self
            .all_rows()
            .take_while(|(anchor, _)| *anchor <= target)
            .count();
        before.saturating_sub(1).min(self.last_top())
    }

    /// Scrolls so that a row is the first one on the screen, or to follow the end from the last page.
    fn scroll_to(&mut self, top: usize) {
        let anchor = self.all_rows().nth(top).map(|(anchor, _)| anchor);
        self.scroll = match anchor {
            Some(anchor) if top < self.last_top() => Scroll::At(anchor),
            _ => Scroll::Follow,
        };
    }

    /// Scrolls by rows, down if positive.
    pub fn scroll_by(&mut self, rows: isize) {
        self.lay_out();
        self.scroll_to(self.top().saturating_add_signed(rows));
    }

    /// Scrolls by almost a page, down or up.
    pub fn scroll_page(&mut self, down: bool) {
        let page = isize::try_from(self.size.1.saturating_sub(1).max(1)).unwrap_or(1);
        self.scroll_by(if down { page } else { -page });
    }

    /// Scrolls to the start or the end.
    pub fn scroll_end(&mut self, down: bool) {
        self.lay_out();
        self.scroll_to(if down { usize::MAX } else { 0 });
    }

    /// The rows on the screen.
    pub fn visible(&self) -> impl Iterator<Item = &Row> {
        self.all_rows()
            .map(|(_, row)| row)
            .skip(self.top())
            .take(self.size.1)
    }

    /// The number of rows below the screen.
    pub fn rows_below(&self) -> usize {
        self.last_top() - self.top()
    }
}

/// A question as a message: the images, then the text.
fn question_message(question: &Question) -> Message {
    let images = question
        .images
        .iter()
        .map(|(_, image)| ContentPart::Image(image.clone()));
    let text = Some(&question.text).filter(|text| !text.is_empty());
    let content = images.chain(text.cloned().map(ContentPart::Text)).collect();
    Message::new(Role::User, content)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A question without images.
    fn question(text: &str) -> Question {
        Question {
            text: text.to_owned(),
            images: Vec::new(),
        }
    }

    /// Adds text to the last answer.
    fn say(transcript: &mut Transcript, text: &str) {
        transcript.update_answer(|answer| answer.text.push(text));
        transcript.lay_out();
    }

    /// Ends the last answer.
    fn end(transcript: &mut Transcript, outcome: Outcome) {
        transcript.update_answer(|answer| answer.outcome = outcome);
        transcript.lay_out();
    }

    /// The text on the screen.
    fn screen(transcript: &Transcript) -> Vec<String> {
        transcript.visible().map(|row| row.text.clone()).collect()
    }

    /// A transcript of 20 by 5 cells with an answer of 30 numbered lines.
    fn long() -> Transcript {
        let mut transcript = Transcript::default();
        transcript.resize((20, 5));
        transcript.ask(question("count"));
        for line in 0..30 {
            say(&mut transcript, &format!("line {line}\n"));
        }
        transcript
    }

    mod scrolling {
        use super::*;

        #[test]
        fn follows_the_end_until_scrolled() {
            let mut transcript = long();
            assert_eq!(screen(&transcript)[3], "line 29");
            say(&mut transcript, "line 30\n");
            assert_eq!(screen(&transcript)[3], "line 30");
            assert_eq!(transcript.rows_below(), 0);
        }

        #[test]
        fn stays_put_while_text_arrives() {
            let mut transcript = long();
            transcript.scroll_by(-10);
            let before = screen(&transcript);
            for _ in 0..50 {
                say(&mut transcript, "more and more and more and more text\n");
            }
            transcript.push(Entry::Notice("note".to_owned()));
            transcript.lay_out();
            assert_eq!(screen(&transcript), before);
            assert!(transcript.rows_below() > 50);
            transcript.scroll_end(true);
            say(&mut transcript, "the end");
            assert_eq!(transcript.rows_below(), 0);
        }

        #[test]
        fn keeps_the_text_in_view_when_resized() {
            let mut transcript = long();
            transcript.scroll_by(-10);
            let top = screen(&transcript)[0].clone();
            for size in [(6, 5), (3, 2), (80, 9), (20, 5)] {
                transcript.resize(size);
                assert!(top.starts_with(screen(&transcript)[0].trim()), "{size:?}");
            }
            assert_eq!(screen(&transcript)[0], top);
        }

        #[test]
        fn keeps_the_text_in_view_when_reasoning_is_hidden() {
            let mut transcript = long();
            transcript.update_answer(|answer| answer.reasoning.push(&"hm\n".repeat(40)));
            transcript.lay_out();
            transcript.scroll_by(-10);
            let before = screen(&transcript);
            transcript.toggle_reasoning();
            transcript.lay_out();
            assert_eq!(screen(&transcript), before);
            transcript.toggle_reasoning();
            transcript.lay_out();
            transcript.scroll_end(false);
            transcript.scroll_by(20);
            assert_eq!(screen(&transcript)[0], "hm");
            transcript.toggle_reasoning();
            transcript.lay_out();
            assert!(
                screen(&transcript)[0].starts_with('▸'),
                "{:?}",
                screen(&transcript)
            );
        }

        #[test]
        fn stops_at_the_ends() {
            let mut transcript = long();
            transcript.scroll_by(-1000);
            assert_eq!(screen(&transcript)[..2], ["you", "count"]);
            transcript.scroll_page(false);
            assert_eq!(screen(&transcript)[0], "you");
            transcript.scroll_page(true);
            assert_eq!(screen(&transcript)[0], "line 0");
            transcript.scroll_by(1000);
            assert_eq!(transcript.scroll, Scroll::Follow);
        }

        #[test]
        fn survives_an_empty_view() {
            let mut transcript = long();
            transcript.resize((0, 0));
            transcript.scroll_page(false);
            assert_eq!(screen(&transcript).len(), 0);
            transcript.clear();
            transcript.scroll_by(-3);
            assert_eq!(transcript.rows_below(), 0);
        }
    }

    mod messages {
        use super::*;

        /// The roles and texts of the conversation.
        fn said(transcript: &Transcript) -> Vec<(Role, String)> {
            let text = |message: &Message| match &message.content[..] {
                [ContentPart::Text(text)] => text.clone(),
                other => format!("{other:?}"),
            };
            let messages = transcript.messages();
            messages
                .iter()
                .map(|message| (message.role, text(message)))
                .collect()
        }

        #[test]
        fn returns_partial_answers_unfiltered_with_their_reasoning() {
            let mut transcript = Transcript::default();
            transcript.ask(question("a"));
            transcript.update_answer(|answer| answer.reasoning.push("r"));
            say(&mut transcript, "\u{1b}[31mpart");
            end(&mut transcript, Outcome::Cancelled);
            transcript.push(Entry::Notice("not for the model".to_owned()));
            transcript.ask(question("b"));
            let want = [
                (Role::User, "a".to_owned()),
                (Role::Assistant, "\u{1b}[31mpart".to_owned()),
                (Role::User, "b".to_owned()),
            ];
            assert_eq!(said(&transcript), want);
            assert_eq!(transcript.messages()[1].reasoning.as_deref(), Some("r"));
            assert!(screen(&transcript).contains(&"part".to_owned()) || transcript.size.1 < 5);
        }

        #[test]
        fn keeps_the_question_however_its_answer_ended() {
            for outcome in [
                Outcome::Finished(FinishReason::Stop),
                Outcome::Finished(FinishReason::Length),
                Outcome::Cancelled,
                Outcome::Failed("x".to_owned()),
            ] {
                let mut transcript = Transcript::default();
                transcript.ask(question("a"));
                transcript.update_answer(|answer| answer.reasoning.push("r"));
                end(&mut transcript, outcome.clone());
                transcript.ask(question("b"));
                let messages = transcript.messages();
                let roles: Vec<_> = messages.iter().map(|message| message.role).collect();
                assert_eq!(roles, [Role::User, Role::Assistant, Role::User]);
                assert_eq!(messages[1].reasoning.as_deref(), Some("r"));
                assert_eq!(messages[1].content, []);

                // Without anything at all, the questions follow each other.
                let mut transcript = Transcript::default();
                transcript.ask(question("a"));
                end(&mut transcript, outcome);
                transcript.ask(question("b"));
                let want = ["a", "b"].map(|text| (Role::User, text.to_owned()));
                assert_eq!(said(&transcript), want);
            }
        }

        #[test]
        fn leaves_out_a_refused_question_so_that_the_chat_can_go_on() {
            let mut transcript = Transcript::default();
            transcript.ask(question("too long"));
            end(&mut transcript, Outcome::Refused("x".to_owned()));
            transcript.ask(question("b"));
            assert_eq!(said(&transcript), [(Role::User, "b".to_owned())]);
            end(&mut transcript, Outcome::Cancelled);
            assert!(transcript.ask_again());
            assert_eq!(said(&transcript), [(Role::User, "b".to_owned())]);
        }

        #[test]
        fn put_images_before_the_text() {
            let mut transcript = Transcript::default();
            let image = ImageSource::Url("http://h/i".to_owned());
            transcript.ask(Question {
                text: "what".to_owned(),
                images: vec![("i".to_owned(), image.clone())],
            });
            let want = [
                ContentPart::Image(image),
                ContentPart::Text("what".to_owned()),
            ];
            assert_eq!(transcript.messages()[0].content, want);
        }
    }

    mod ask_again {
        use super::*;

        #[test]
        fn drops_the_old_answer() {
            let mut transcript = Transcript::default();
            assert!(!transcript.ask_again());
            transcript.ask(question("a"));
            say(&mut transcript, "old");
            end(&mut transcript, Outcome::Finished(FinishReason::Stop));
            transcript.push(Entry::Notice("n".to_owned()));
            assert!(transcript.ask_again());
            say(&mut transcript, "new");
            transcript.resize((40, 20));
            assert_eq!(
                screen(&transcript),
                ["you", "a", "", "assistant", "new", ""]
            );
        }
    }
}
