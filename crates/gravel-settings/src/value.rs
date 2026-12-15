//! The types of the settings: what text stands for a value, and which values there are.
//!
//! The same text form is used on the command line, in the config file and when settings are printed.

use std::fmt;
use std::net::SocketAddr;
use std::str::FromStr;

use gravel_core::experts::placement::Shares;
use gravel_core::ngram::TablePlace;
use gravel_model::geometry::EXPERTS_TOTAL;
use gravel_model::identity::check_id;

/// The most logical CPUs that the kernel's affinity sets hold.
const MAX_CPUS: usize = 1024;

/// A value of a setting. [`fmt::Display`] gives the form that [`Self::parse`] reads.
pub trait Value: Sized + fmt::Display {
    /// Reads a value.
    ///
    /// # Errors
    ///
    /// Says what is allowed.
    fn parse(text: &str) -> Result<Self, String>;

    /// What is allowed, for the help and the document, such as `1 to 8`.
    fn allowed() -> String;
}

/// The error for a text that is not an allowed value.
fn refuse<T: Value>(text: &str) -> String {
    format!("'{text}' is not {}", T::allowed())
}

/// A whole number from `MIN` to `MAX`, in multiples of `STEP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count<const MIN: usize, const MAX: usize, const STEP: usize = 1>(usize);

impl<const MIN: usize, const MAX: usize, const STEP: usize> Count<MIN, MAX, STEP> {
    /// The number.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl<const MIN: usize, const MAX: usize, const STEP: usize> fmt::Display for Count<MIN, MAX, STEP> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl<const MIN: usize, const MAX: usize, const STEP: usize> Value for Count<MIN, MAX, STEP> {
    fn parse(text: &str) -> Result<Self, String> {
        text.parse()
            .ok()
            .filter(|number| (MIN..=MAX).contains(number) && number.is_multiple_of(STEP))
            .map(Self)
            .ok_or_else(|| refuse::<Self>(text))
    }

    fn allowed() -> String {
        match STEP {
            1 => format!("{MIN} to {MAX}"),
            _ => format!("{MIN} to {MAX} in multiples of {STEP}"),
        }
    }
}

/// A number from `MIN` to `MAX`, which need not be whole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Real<const MIN: u32, const MAX: u32>(f64);

impl<const MIN: u32, const MAX: u32> Real<MIN, MAX> {
    /// The number.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl<const MIN: u32, const MAX: u32> fmt::Display for Real<MIN, MAX> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl<const MIN: u32, const MAX: u32> Value for Real<MIN, MAX> {
    fn parse(text: &str) -> Result<Self, String> {
        text.parse()
            .ok()
            .filter(|number| (f64::from(MIN)..=f64::from(MAX)).contains(number))
            .map(Self)
            .ok_or_else(|| refuse::<Self>(text))
    }

    fn allowed() -> String {
        format!("a number from {MIN} to {MAX}")
    }
}

/// A value, or `auto`, which lets the engine work it out from other settings or the machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Auto<T>(Option<T>);

impl<T> Auto<T> {
    /// The value, or `None` for `auto`.
    #[must_use]
    pub const fn get(&self) -> Option<&T> {
        self.0.as_ref()
    }
}

impl<T: fmt::Display> fmt::Display for Auto<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(formatter),
            None => formatter.write_str("auto"),
        }
    }
}

impl<T: Value> Value for Auto<T> {
    fn parse(text: &str) -> Result<Self, String> {
        if text == "auto" {
            return Ok(Self(None));
        }

        T::parse(text)
            .map(|value| Self(Some(value)))
            .map_err(|error| format!("{error}, or auto"))
    }

    fn allowed() -> String {
        format!("auto, or {}", T::allowed())
    }
}

/// Declares a type whose values are a few names.
macro_rules! choices {
    ($(#[doc = $doc:literal])+ $type:ident { $( $(#[doc = $variant_doc:literal])+ $variant:ident = $text:literal, )+ }) => {
        $(#[doc = $doc])+
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $type {
            $( $(#[doc = $variant_doc])+ $variant, )+
        }

        impl fmt::Display for $type {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(match self {
                    $( Self::$variant => $text, )+
                })
            }
        }

        impl Value for $type {
            fn parse(text: &str) -> Result<Self, String> {
                match text {
                    $( $text => Ok(Self::$variant), )+
                    _ => Err(refuse::<Self>(text)),
                }
            }

            fn allowed() -> String {
                [$($text),+].join(" or ")
            }
        }
    };
}

choices! {
    /// A switch. `true` and `false` of a config file stand for it too.
    Switch {
        /// On.
        On = "on",
        /// Off.
        Off = "off",
    }
}

/// How the main card guesses the experts that a window will use, to copy them in before they are needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guessing {
    /// It does not.
    Off,
    /// From the experts that the window's tokens took before, before the window starts.
    TokenId,
    /// From the next layer's router on each layer's input, while the window runs.
    Router,
}

impl fmt::Display for Guessing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Off => "off",
            Self::TokenId => "token-id",
            Self::Router => "router",
        })
    }
}

impl Value for Guessing {
    fn parse(text: &str) -> Result<Self, String> {
        match text {
            "off" => Ok(Self::Off),
            "token-id" => Ok(Self::TokenId),
            "router" => Ok(Self::Router),
            // `true` of a config file reads as `on`.
            "on" => Err(format!(
                "'on' is not {}: the guess from token ids that it meant is token-id now",
                Self::allowed()
            )),
            _ => Err(refuse::<Self>(text)),
        }
    }

    fn allowed() -> String {
        "off or token-id or router".to_owned()
    }
}

choices! {
    /// The formats of the weights outside the experts.
    Dense {
        /// The checkpoint's values.
        Bf16 = "bf16",
        /// Rounded to 8 bits.
        Int8 = "int8",
    }
}

choices! {
    /// The drafters.
    Drafter {
        /// None: every step gives one token.
        Off = "off",
        /// `DFlash` 2, up to 7 tokens at a time.
        Dflash2 = "dflash2",
        /// The model's own MTP layer, up to 3 tokens at a time.
        Mtp = "mtp",
    }
}

choices! {
    /// Who searches the web for the page.
    WebSearch {
        /// Nobody.
        Off = "off",
        /// `DuckDuckGo`, without a key.
        Ddg = "ddg",
        /// Exa, with a key.
        Exa = "exa",
    }
}

choices! {
    /// How experts are ranked for the slots of a card.
    Ranking {
        /// By a count of uses that fades.
        Decayed = "decayed",
        /// By the last use alone.
        Lru = "lru",
    }
}

choices! {
    /// What the second card sends back.
    Reply {
        /// One sum for each row.
        Sums = "sums",
        /// The output of each expert.
        Outputs = "outputs",
    }
}

choices! {
    /// How much the model reasons before it answers. The API's medium is the same as high.
    Effort {
        /// No reasoning.
        None = "none",
        /// Short reasoning.
        Low = "low",
        /// Long reasoning.
        High = "high",
        /// The longest reasoning.
        Xhigh = "xhigh",
    }
}

impl Value for TablePlace {
    fn parse(text: &str) -> Result<Self, String> {
        text.parse().map_err(|_| refuse::<Self>(text))
    }

    fn allowed() -> String {
        format!("{} or {}", Self::Ssd, Self::Ram)
    }
}

impl Value for SocketAddr {
    fn parse(text: &str) -> Result<Self, String> {
        Self::from_str(text).map_err(|_| refuse::<Self>(text))
    }

    fn allowed() -> String {
        "an IP address and a port".to_owned()
    }
}

impl Value for Shares {
    fn parse(text: &str) -> Result<Self, String> {
        Self::from_str(text).map_err(|error| error.to_string())
    }

    fn allowed() -> String {
        "two percentages above 0 that add up to at most 100".to_owned()
    }
}

/// The cards, as CUDA numbers them, or none: then the model runs on the CPU alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cards {
    /// The card that runs the model, or `None` for the CPU mode.
    pub main: Option<u32>,
    /// The card that runs only experts.
    pub peer: Option<u32>,
}

impl Cards {
    /// The word that asks for the CPU mode.
    pub const NONE: &'static str = "none";

    /// Whether the model runs on the CPU alone.
    #[must_use]
    pub const fn is_cpu(&self) -> bool {
        self.main.is_none()
    }
}

impl fmt::Display for Cards {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.main, self.peer) {
            (None, _) => formatter.write_str(Self::NONE),
            (Some(main), None) => main.fmt(formatter),
            (Some(main), Some(peer)) => write!(formatter, "{main},{peer}"),
        }
    }
}

impl Value for Cards {
    fn parse(text: &str) -> Result<Self, String> {
        if text.trim() == Self::NONE {
            return Ok(Self {
                main: None,
                peer: None,
            });
        }

        let number = |text: &str| {
            text.trim()
                .parse::<u32>()
                .map_err(|_| format!("'{text}' is not the number of a card, nor none"))
        };
        let Some((main, peer)) = text.split_once(',') else {
            return Ok(Self {
                main: Some(number(text)?),
                peer: None,
            });
        };
        let (main, peer) = (number(main)?, number(peer)?);
        if main == peer {
            return Err(format!("card {main} cannot be both cards"));
        }

        Ok(Self {
            main: Some(main),
            peer: Some(peer),
        })
    }

    fn allowed() -> String {
        "the number of a card, or of two different ones, or none for the CPU alone".to_owned()
    }
}

/// How many experts a card holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    /// A number of them.
    Number(usize),
    /// A percentage of all of them.
    Percent(usize),
}

impl Experts {
    /// The number of them. A percentage is rounded to the nearest.
    #[must_use]
    pub const fn count(self) -> usize {
        match self {
            Self::Number(count) => count,
            Self::Percent(percent) => (EXPERTS_TOTAL * percent + 50) / 100,
        }
    }
}

impl fmt::Display for Experts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(count) => count.fmt(formatter),
            Self::Percent(percent) => write!(formatter, "{percent}%"),
        }
    }
}

impl Value for Experts {
    fn parse(text: &str) -> Result<Self, String> {
        let (digits, limit, make): (_, _, fn(usize) -> Self) = match text.strip_suffix('%') {
            Some(digits) => (digits, 100, Self::Percent),
            None => (text, EXPERTS_TOTAL, Self::Number),
        };
        digits
            .parse()
            .ok()
            .filter(|number| (1..=limit).contains(number))
            .map(make)
            .ok_or_else(|| refuse::<Self>(text))
    }

    fn allowed() -> String {
        format!("1 to {EXPERTS_TOTAL}, or 1% to 100%")
    }
}

/// How much RAM the routed experts may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertRam {
    /// All of them if they fit, or else as many as fit.
    Auto,
    /// All of them, or the engine does not start.
    All,
    /// This many MiB, given in GiB with up to two decimals.
    Mib(u64),
}

impl ExpertRam {
    /// The most GiB that may be given.
    const MAX_GIB: u64 = 1024;
}

impl fmt::Display for ExpertRam {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => formatter.write_str("auto"),
            Self::All => formatter.write_str("all"),
            Self::Mib(mib) if mib % 1024 == 0 => write!(formatter, "{}", mib / 1024),
            Self::Mib(mib) => {
                // Up to two decimals, as typed, without trailing zeros.
                let hundredths = (mib * 100).div_ceil(1024);
                let text = format!("{}.{:02}", hundredths / 100, hundredths % 100);
                formatter.write_str(text.trim_end_matches('0'))
            }
        }
    }
}

impl Value for ExpertRam {
    fn parse(text: &str) -> Result<Self, String> {
        match text {
            "auto" => return Ok(Self::Auto),
            "all" => return Ok(Self::All),
            _ => {}
        }

        let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
        let digits =
            |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
        if !digits(whole) || (text.contains('.') && !digits(fraction)) || fraction.len() > 2 {
            return Err(refuse::<Self>(text));
        }

        let whole: u64 = whole.parse().map_err(|_| refuse::<Self>(text))?;
        let fraction: u64 = format!("{fraction:0<2}")
            .parse()
            .map_err(|_| refuse::<Self>(text))?;
        let hundredths = whole.saturating_mul(100).saturating_add(fraction);
        if hundredths == 0 || hundredths > Self::MAX_GIB * 100 {
            return Err(refuse::<Self>(text));
        }

        Ok(Self::Mib(hundredths * 1024 / 100))
    }

    fn allowed() -> String {
        format!("auto, all, or GiB from 0.01 to {}", Self::MAX_GIB)
    }
}

/// Logical CPUs, in ascending order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuList(Vec<usize>);

impl CpuList {
    /// Their numbers.
    #[must_use]
    pub fn get(&self) -> &[usize] {
        &self.0
    }
}

impl fmt::Display for CpuList {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let runs = self.0.chunk_by(|one, next| one + 1 == *next);
        for (index, run) in runs.enumerate() {
            let separator = if index > 0 { "," } else { "" };
            match run {
                [first, .., last] => write!(formatter, "{separator}{first}-{last}")?,
                _ => write!(formatter, "{separator}{}", run[0])?,
            }
        }

        Ok(())
    }
}

impl Value for CpuList {
    fn parse(text: &str) -> Result<Self, String> {
        let number = |text: &str| {
            text.trim()
                .parse::<usize>()
                .ok()
                .filter(|cpu| *cpu < MAX_CPUS)
                .ok_or_else(|| refuse::<Self>(text))
        };
        let mut cpus = Vec::new();
        for part in text.split(',') {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            let (first, last) = (number(first)?, number(last)?);
            if first > last {
                return Err(refuse::<Self>(part));
            }

            cpus.extend(first..=last);
        }

        cpus.sort_unstable();
        match cpus.windows(2).find(|pair| pair[0] == pair[1]) {
            Some(pair) => Err(format!("CPU {} is in the list twice", pair[0])),
            None => Ok(Self(cpus)),
        }
    }

    fn allowed() -> String {
        "a list of CPUs such as 2-7,10".to_owned()
    }
}

/// A model id, as the APIs report it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelId(String);

impl ModelId {
    /// The id.
    #[must_use]
    pub fn get(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Value for ModelId {
    fn parse(text: &str) -> Result<Self, String> {
        check_id(text)
            .map(|()| Self(text.to_owned()))
            .map_err(|error| error.to_string())
    }

    fn allowed() -> String {
        "an id of 1 to 64 lowercase letters, digits, '-', '.' and '_'".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads texts that a type must read, and compares what it prints.
    fn accepts<T: Value>(texts: &[(&str, &str)]) {
        for (text, printed) in texts {
            let value = T::parse(text).unwrap_or_else(|error| panic!("{text}: {error}"));
            assert_eq!(value.to_string(), *printed, "{text}");
            assert_eq!(T::parse(printed).unwrap().to_string(), *printed);
        }
    }

    /// Reads texts that a type must refuse.
    fn refuses<T: Value>(texts: &[&str]) {
        for text in texts {
            assert!(T::parse(text).is_err(), "{text}");
        }
    }

    mod numbers {
        use super::*;

        #[test]
        fn stay_in_their_range_and_steps() {
            accepts::<Count<8, 64, 8>>(&[("8", "8"), ("64", "64"), ("+16", "16")]);
            refuses::<Count<8, 64, 8>>(&["0", "12", "72", "-8", "8.0", "", "x", "1e9"]);
            accepts::<Real<0, 2>>(&[("0", "0"), ("0.95", "0.95"), ("1.0", "1"), ("2", "2")]);
            refuses::<Real<0, 2>>(&["2.1", "-0.1", "NaN", "inf", ""]);
            let error = Count::<8, 64, 8>::parse("12").unwrap_err();
            assert_eq!(error, "'12' is not 8 to 64 in multiples of 8");
        }
    }

    mod auto {
        use super::*;

        #[test]
        fn is_a_value_beside_the_others() {
            accepts::<Auto<Count<0, 8>>>(&[("auto", "auto"), ("0", "0")]);
            refuses::<Auto<Count<0, 8>>>(&["9", "Auto", ""]);
            assert!(Auto::<Count<0, 8>>::parse("auto").unwrap().get().is_none());
        }
    }

    mod names {
        use super::*;

        #[test]
        fn are_read_as_they_are_printed() {
            accepts::<Drafter>(&[("off", "off"), ("dflash2", "dflash2"), ("mtp", "mtp")]);
            accepts::<WebSearch>(&[("off", "off"), ("ddg", "ddg"), ("exa", "exa")]);
            accepts::<Switch>(&[("on", "on"), ("off", "off")]);
            accepts::<Dense>(&[("bf16", "bf16"), ("int8", "int8")]);
            accepts::<Ranking>(&[("decayed", "decayed"), ("lru", "lru")]);
            accepts::<Effort>(&[("none", "none"), ("low", "low"), ("high", "high")]);
            accepts::<Effort>(&[("xhigh", "xhigh")]);
            accepts::<Reply>(&[("sums", "sums"), ("outputs", "outputs")]);
            accepts::<TablePlace>(&[("ssd", "ssd"), ("ram", "ram")]);
            accepts::<Guessing>(&[
                ("off", "off"),
                ("token-id", "token-id"),
                ("router", "router"),
            ]);
            refuses::<Guessing>(&["", "token-ids", "Router"]);
            assert_eq!(
                Guessing::parse("on").unwrap_err(),
                "'on' is not off or token-id or router: the guess from token ids that it meant is token-id now"
            );
            refuses::<Dense>(&["", "BF16", "fp4"]);
            assert_eq!(
                TablePlace::parse("hdd").unwrap_err(),
                "'hdd' is not ssd or ram"
            );
        }
    }

    mod cards {
        use super::*;

        #[test]
        fn are_one_or_two_different_ones() {
            accepts::<Cards>(&[("0", "0"), ("1,0", "1,0"), ("1, 0", "1,0")]);
            refuses::<Cards>(&["", "x", "0,0", "0,1,2", "-1", "0,", "none,1", "None"]);
        }

        #[test]
        fn are_none_for_the_cpu_alone() {
            accepts::<Cards>(&[("none", "none")]);
            assert!(Cards::parse("none").unwrap().is_cpu());
            assert!(!Cards::parse("0").unwrap().is_cpu());
        }
    }

    mod experts {
        use super::*;

        #[test]
        fn are_a_number_or_a_percentage_of_all() {
            accepts::<Experts>(&[("1", "1"), ("10240", "10240"), ("35%", "35%")]);
            refuses::<Experts>(&["0", "10241", "0%", "101%", "3.5%", "%", ""]);
            let count = |text| Experts::parse(text).unwrap().count();
            assert_eq!((count("100%"), count("1%"), count("77")), (10_240, 102, 77));
        }
    }

    mod expert_ram {
        use super::*;

        #[test]
        fn is_auto_all_or_gibibytes() {
            accepts::<ExpertRam>(&[("auto", "auto"), ("all", "all"), ("4", "4"), ("4.5", "4.5")]);
            accepts::<ExpertRam>(&[("0.25", "0.25"), ("1024", "1024"), ("12.10", "12.1")]);
            refuses::<ExpertRam>(&[
                "0", "0.0", "1025", "4.555", "-1", "4.", ".5", "4GiB", "All", "",
            ]);
            assert_eq!(ExpertRam::parse("4.5").unwrap(), ExpertRam::Mib(4608));
        }
    }

    mod cpu_list {
        use super::*;

        #[test]
        fn has_single_cpus_and_ranges() {
            accepts::<CpuList>(&[("2", "2"), ("2-4,8", "2-4,8"), ("9,3,2", "2-3,9")]);
            refuses::<CpuList>(&["", "2-", "4-2", "2,,3", "x", "0-99999999999", "1024"]);
            let twice = CpuList::parse("2-4,3").unwrap_err();
            assert!(twice.contains("CPU 3"), "{twice}");
        }
    }

    mod model_id {
        use super::*;

        #[test]
        fn is_an_id_the_apis_can_report() {
            accepts::<ModelId>(&[
                ("swift-qwen4-35b-a3b", "swift-qwen4-35b-a3b"),
                ("a.b_c", "a.b_c"),
            ]);
            refuses::<ModelId>(&["", "Swift", "a b", "a/b", &"x".repeat(65)]);
            let error = ModelId::parse("Swift").unwrap_err();
            assert!(error.contains("'S'"), "{error}");
        }

        #[test]
        fn is_auto_or_an_id_as_a_setting() {
            accepts::<Auto<ModelId>>(&[("auto", "auto"), ("swift", "swift")]);
            refuses::<Auto<ModelId>>(&["Auto", ""]);
        }
    }
}
