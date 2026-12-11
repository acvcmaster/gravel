//! Finds the request's stop sequences in the answer, and keeps them out of it.

use gravel_server::BackendEvent;

/// Holds back text that may begin a stop sequence, until it is known not to.
///
/// Only the answer's text counts. Reasoning and tool calls pass unchanged, and no sequence spans them.
#[derive(Clone, Debug, Default)]
pub struct StopFilter {
    /// The sequences, none empty.
    stops: Vec<String>,
    /// Text held back.
    held: String,
    /// The sequence that was found.
    matched: Option<String>,
}

impl StopFilter {
    /// Creates a filter. Empty sequences are ignored.
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(),
            held: String::new(),
            matched: None,
        }
    }

    /// Whether there is nothing to look for.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// The sequence that was found, which ends the answer.
    #[must_use]
    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Filters events. Everything after a stop sequence is dropped.
    pub fn apply(&mut self, events: Vec<BackendEvent>) -> Vec<BackendEvent> {
        if self.is_empty() {
            return events;
        }

        let mut out = Vec::with_capacity(events.len() + 1);
        for event in events {
            match event {
                _ if self.matched.is_some() => break,
                BackendEvent::TextDelta(text) => out.extend(self.push(&text)),
                other => {
                    out.extend(self.flush());
                    out.push(other);
                }
            }
        }

        out
    }

    /// Gives up what is still held, at the end of the text.
    pub fn flush(&mut self) -> Option<BackendEvent> {
        let held = std::mem::take(&mut self.held);
        (!held.is_empty()).then_some(BackendEvent::TextDelta(held))
    }

    /// Adds text, and returns what is certain to belong to the answer.
    fn push(&mut self, text: &str) -> Option<BackendEvent> {
        self.held.push_str(text);
        // The match that is complete first wins, so that the result does not depend on how the text was
        // cut into pieces.
        let found = self
            .stops
            .iter()
            .filter_map(|stop| {
                self.held
                    .find(stop.as_str())
                    .map(|at| (at + stop.len(), at, stop))
            })
            .min_by_key(|(end, at, _)| (*end, *at));
        if let Some((_, at, stop)) = found {
            self.matched = Some(stop.clone());
            self.held.truncate(at);
            return self.flush();
        }

        let keep = self.undecided();
        let rest = self.held.split_off(self.held.len() - keep);
        let certain = std::mem::replace(&mut self.held, rest);
        (!certain.is_empty()).then_some(BackendEvent::TextDelta(certain))
    }

    /// The length of the longest end of the held text that begins a stop sequence.
    fn undecided(&self) -> usize {
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        self.held
            .char_indices()
            .map(|(at, _)| &self.held[at..])
            .filter(|tail| tail.len() < longest)
            .find(|tail| self.stops.iter().any(|stop| stop.starts_with(tail)))
            .map_or(0, str::len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Filters pieces of text, and returns the answer and the sequence found.
    fn run((stops, pieces): (&[&str], &[&str])) -> (String, Option<String>) {
        let mut filter = StopFilter::new(stops.iter().map(|stop| (*stop).to_owned()).collect());
        let mut events: Vec<BackendEvent> = pieces
            .iter()
            .flat_map(|piece| filter.apply(vec![BackendEvent::TextDelta((*piece).to_owned())]))
            .collect();
        events.extend(filter.flush());
        let text = events
            .into_iter()
            .map(|event| match event {
                BackendEvent::TextDelta(text) => text,
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        (text, filter.matched().map(str::to_owned))
    }

    mod apply {
        use super::*;

        #[test]
        fn finds_a_sequence_however_the_text_is_cut() {
            let text = "añb END tail";
            for (cut, _) in text.char_indices() {
                let (head, tail) = text.split_at(cut);
                let found = run((&["END", "tail"], &[head, tail]));
                assert_eq!(found, ("añb ".to_owned(), Some("END".to_owned())), "{cut}");
            }

            let letters: Vec<String> = text.chars().map(String::from).collect();
            let letters: Vec<&str> = letters.iter().map(String::as_str).collect();
            assert_eq!(run((&["END"], &letters)).0, "añb ");
        }

        #[test]
        fn gives_back_what_only_looked_like_a_sequence() {
            assert_eq!(
                run((&["\n\nQ"], &["a\n", "\n", "b\n\n"])),
                ("a\n\nb\n\n".to_owned(), None)
            );
            assert_eq!(run((&["aab"], &["a", "a", "a", "b", "c"])).0, "a");
        }

        #[test]
        fn takes_the_sequence_that_is_complete_first() {
            for pieces in [
                &["xabcde"][..],
                &["xab", "cd", "e"],
                &["x", "a", "b", "c", "d", "e"],
            ] {
                let found = run((&["abcde", "bcd"], pieces));
                assert_eq!(
                    found,
                    ("xa".to_owned(), Some("bcd".to_owned())),
                    "{pieces:?}"
                );
            }
        }

        #[test]
        fn releases_held_text_before_a_tool_call_and_ignores_reasoning() {
            let mut filter = StopFilter::new(vec!["END".to_owned()]);
            let reasoning = BackendEvent::ReasoningDelta("END".to_owned());
            let start = BackendEvent::ToolCallStart {
                index: 0,
                id: None,
                name: "f".to_owned(),
            };
            let text = |text: &str| BackendEvent::TextDelta(text.to_owned());
            let events = filter.apply(vec![reasoning.clone(), text("a E"), start.clone()]);
            assert_eq!(events, [reasoning, text("a "), text("E"), start]);
            assert_eq!(filter.matched(), None);
        }
    }
}
