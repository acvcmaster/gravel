//! Decodes response bodies and the events in them, from pieces of any size.

/// The most bytes in a chunk-size or trailer line.
const MAX_LINE: usize = 16 * 1024;

/// The most bytes in one event.
const MAX_EVENT: usize = 16 * 1024 * 1024;

/// How a response body is delimited.
#[derive(Debug, PartialEq, Eq)]
pub enum Framing {
    /// This many more bytes.
    Length(u64),
    /// The chunked coding.
    Chunked(Chunked),
    /// Until the connection closes.
    UntilClose,
}

/// Where a chunked body is.
#[derive(Debug, PartialEq, Eq)]
pub enum Chunked {
    /// In a chunk-size line; holds it so far.
    Size(Vec<u8>),
    /// In a chunk with this many more bytes.
    Data(u64),
    /// In the line end after a chunk.
    DataEnd,
    /// In the trailers; holds the length of the current line.
    Trailer(usize),
    /// After the end.
    Done,
}

impl Framing {
    /// Whether the body is complete.
    pub fn is_done(&self) -> bool {
        matches!(self, Self::Length(0) | Self::Chunked(Chunked::Done))
    }

    /// Whether the body may end when the connection closes.
    pub fn may_close(&self) -> bool {
        self.is_done() || *self == Self::UntilClose
    }

    /// Decodes the next bytes from the socket. Bytes after the end are ignored.
    pub fn decode(&mut self, bytes: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Self::UntilClose => Ok(bytes.to_vec()),
            Self::Length(left) => {
                let taken = take(left, bytes.len());
                Ok(bytes[..taken].to_vec())
            }
            Self::Chunked(state) => {
                let mut out = Vec::with_capacity(bytes.len());
                let mut rest = bytes;
                while !rest.is_empty() && *state != Chunked::Done {
                    rest = state.step((rest, &mut out))?;
                }
                Ok(out)
            }
        }
    }
}

/// Takes up to `available` bytes from a count, and returns how many.
fn take(left: &mut u64, available: usize) -> usize {
    let taken = usize::try_from(*left).map_or(available, |left| left.min(available));
    *left -= taken as u64;
    taken
}

impl Chunked {
    /// Consumes some of the bytes, which are not empty, and returns the rest.
    fn step<'a>(&mut self, (bytes, out): (&'a [u8], &mut Vec<u8>)) -> Result<&'a [u8], String> {
        if let Self::Data(left) = self {
            let taken = take(left, bytes.len());
            out.extend_from_slice(&bytes[..taken]);
            if *left == 0 {
                *self = Self::DataEnd;
            }

            return Ok(&bytes[taken..]);
        }

        let byte = bytes[0];
        match (&mut *self, byte) {
            (Self::Size(line), b'\n') => {
                *self = match parse_size(line)? {
                    0 => Self::Trailer(0),
                    size => Self::Data(size),
                }
            }
            (Self::Size(line), _) if line.len() < MAX_LINE => line.push(byte),
            (Self::DataEnd | Self::Trailer(0), b'\r') => {}
            (Self::DataEnd, b'\n') => *self = Self::Size(Vec::new()),
            (Self::Trailer(0), b'\n') => *self = Self::Done,
            (Self::Trailer(length), b'\n') => *length = 0,
            (Self::Trailer(length), _) if *length < MAX_LINE => *length += 1,
            _ => return Err("the server sent a malformed chunk".to_owned()),
        }
        Ok(&bytes[1..])
    }
}

/// Parses a chunk-size line, ignoring extensions.
fn parse_size(line: &[u8]) -> Result<u64, String> {
    let digits = line.split(|byte| *byte == b';').next().unwrap_or(line);
    let digits = digits.trim_ascii();
    std::str::from_utf8(digits)
        .ok()
        .filter(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_hexdigit()))
        .and_then(|digits| u64::from_str_radix(digits, 16).ok())
        .ok_or_else(|| "the server sent a malformed chunk size".to_owned())
}

/// Splits server-sent events out of a body.
#[derive(Debug, Default)]
pub struct EventParser {
    /// The current line, as bytes since a character can be split between pieces.
    line: Vec<u8>,
    /// The data of the current event, with a line feed after each line.
    data: Vec<u8>,
    /// Whether the last byte was a carriage return, whose line feed is then not another line end.
    after_return: bool,
    /// The number given to the current event.
    id: Option<u64>,
    /// The number of the last complete event that had one.
    last_id: Option<u64>,
}

impl EventParser {
    /// The number of the last complete event, if the server numbers them.
    pub fn last_id(&self) -> Option<u64> {
        self.last_id
    }

    /// Forgets an event that a lost connection cut off. The stream continues with the one after
    /// [`Self::last_id`].
    pub fn restart(&mut self) {
        *self = Self {
            last_id: self.last_id,
            ..Self::default()
        };
    }

    /// Adds bytes and returns the data of the events they complete.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, String> {
        let mut events = Vec::new();
        for &byte in bytes {
            let after_return = std::mem::replace(&mut self.after_return, byte == b'\r');
            match byte {
                b'\n' if after_return => {}
                b'\n' | b'\r' => events.extend(self.end_line()?),
                _ => self.line.push(byte),
            }
            if self.line.len() + self.data.len() > MAX_EVENT {
                return Err("the server sent an event over the size limit".to_owned());
            }
        }

        Ok(events)
    }

    /// Ends a line. An empty one completes the event.
    fn end_line(&mut self) -> Result<Option<String>, String> {
        let line = std::mem::take(&mut self.line);
        if let Some(value) = line.strip_prefix(b"data:") {
            self.data
                .extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            self.data.push(b'\n');
        }

        if let Some(value) = line.strip_prefix(b"id:") {
            let digits = std::str::from_utf8(value).unwrap_or_default();
            self.id = digits.trim().parse().ok();
        }

        // Other fields and comments, which start with a colon, mean nothing here.
        if !line.is_empty() || self.data.is_empty() {
            return Ok(None);
        }

        self.last_id = self.id.take().or(self.last_id);
        let mut data = std::mem::take(&mut self.data);
        data.pop();
        String::from_utf8(data)
            .map(Some)
            .map_err(|_| "the server sent an event that is not valid UTF-8".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new chunked body.
    fn chunked() -> Framing {
        Framing::Chunked(Chunked::Size(Vec::new()))
    }

    mod decode {
        use super::*;

        #[test]
        fn decodes_chunks_split_at_every_byte() {
            let wire = b"5\r\nhello\r\n00A;ext=1\r\n 0123456\r\n\r\n0\r\nTrailer: x\r\n\r\nignored";
            for at in 0..wire.len() {
                let mut framing = chunked();
                let mut out = framing.decode(&wire[..at]).unwrap();
                out.extend(framing.decode(&wire[at..]).unwrap());
                assert_eq!(out, b"hello 0123456\r\n", "split at {at}");
                assert!(framing.is_done());
            }
        }

        #[test]
        fn notices_a_missing_end() {
            let mut framing = chunked();
            framing.decode(b"5\r\nhello\r\n").unwrap();
            assert!(!framing.may_close());
            let mut framing = Framing::Length(5);
            assert_eq!(framing.decode(b"hel").unwrap(), b"hel");
            assert!(!framing.may_close());
            assert_eq!(framing.decode(b"lo+").unwrap(), b"lo");
            assert!(framing.is_done());
        }

        #[test]
        fn refuses_malformed_chunks() {
            for wire in [
                &b"x\r\n"[..],
                b"\r\n",
                b"-1\r\n",
                b"1\r\nab",
                b"fffffffffffffffff\r\n",
            ] {
                assert!(chunked().decode(wire).is_err(), "{wire:?}");
            }
        }
    }

    mod push {
        use super::*;

        /// A stream with every kind of line end, a comment, other fields and wide characters.
        const WIRE: &str = ": keep-alive\n\ndata: one\n\nevent: x\r\ndata:two 東京\r\ndata:  😀\r\n\r\n\
                            data: é\r\rid: 3\n\ndata: unfinished";

        /// The events in it.
        const EVENTS: [&str; 3] = ["one", "two 東京\n 😀", "é"];

        #[test]
        fn finds_events_split_at_every_byte() {
            let bytes = WIRE.as_bytes();
            for at in 0..=bytes.len() {
                let mut parser = EventParser::default();
                let mut events = parser.push(&bytes[..at]).unwrap();
                events.extend(parser.push(&bytes[at..]).unwrap());
                assert_eq!(events, EVENTS, "split at {at}");
            }
        }

        #[test]
        fn finds_events_byte_by_byte() {
            let mut parser = EventParser::default();
            let events: Vec<String> = WIRE
                .bytes()
                .flat_map(|byte| parser.push(&[byte]).unwrap())
                .collect();
            assert_eq!(events, EVENTS);
        }

        #[test]
        fn counts_only_complete_events() {
            let mut parser = EventParser::default();
            assert_eq!(parser.last_id(), None);
            parser
                .push(b"id: 1\ndata: a\n\nid: 2\ndata: cut o")
                .unwrap();
            assert_eq!(parser.last_id(), Some(1));
            parser.restart();
            let events = parser.push(b"id: 2\ndata: whole\n\n").unwrap();
            assert_eq!(
                (events, parser.last_id()),
                (vec!["whole".to_owned()], Some(2))
            );
        }

        #[test]
        fn refuses_invalid_utf8() {
            assert!(EventParser::default().push(b"data: \xff\n\n").is_err());
        }
    }
}
