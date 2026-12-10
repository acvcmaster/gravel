//! What the user typed: a message or a slash command.

use clap::ValueEnum as _;

use crate::cli::Effort;

/// What `/help` shows.
pub const HELP: &str = "\
Commands
  /help            show this help
  /clear           forget the conversation, but not the settings
  /system [TEXT]   set the system prompt; alone, show it; with -, remove it
  /effort [LEVEL]  set none, low, medium, high, xhigh or default; alone, show it
  /image [SOURCE]  attach a file or URL to the next message; with -, detach all
  /retry           ask the last message again, replacing its answer
  /quit            leave
  //text           send a message that starts with a slash
Keys
  Enter             send                     Alt+Enter, Ctrl+J  new line
  Esc, Ctrl+C       stop the answer          Ctrl+R             fold reasoning
  PageUp, PageDown  scroll                   Ctrl+Home, End     oldest, newest
  Ctrl+U, K, W      delete to the line's start, to its end, the last word
  Ctrl+D            leave, if the message is empty";

/// A value that a command shows, removes or sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change<T> {
    /// Show the value.
    Show,
    /// Remove it.
    Remove,
    /// Set it.
    Set(T),
}

/// A slash command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlashCommand {
    /// Show the help.
    Help,
    /// Forget the conversation.
    Clear,
    /// Change the system prompt.
    System(Change<String>),
    /// Change the reasoning effort.
    Effort(Change<Effort>),
    /// Attach an image.
    Image(Change<String>),
    /// Ask the last message again.
    Retry,
    /// Leave.
    Quit,
}

/// What was typed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// A message for the model.
    Message(String),
    /// A command.
    Command(SlashCommand),
    /// A mistake, with an explanation.
    Invalid(String),
}

/// Reads a command's argument, where `-` removes the value.
fn change(argument: &str) -> Change<String> {
    match argument {
        "" => Change::Show,
        "-" => Change::Remove,
        text => Change::Set(text.to_owned()),
    }
}

/// Reads an effort.
fn effort(argument: &str) -> Input {
    let change = match argument {
        "" => Change::Show,
        "default" => Change::Remove,
        name => match Effort::from_str(name, false) {
            Ok(effort) => Change::Set(effort),
            Err(_) => {
                return Input::Invalid(format!(
                    "unknown effort {name:?}: use none, low, medium, high, xhigh or default"
                ));
            }
        },
    };
    Input::Command(SlashCommand::Effort(change))
}

/// Reads what was typed.
pub fn parse(text: &str) -> Input {
    let Some(rest) = text.strip_prefix('/') else {
        return Input::Message(text.to_owned());
    };
    if rest.starts_with('/') {
        return Input::Message(rest.to_owned());
    }

    let (name, argument) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    let argument = argument.trim();
    let plain = |command: SlashCommand| {
        if argument.is_empty() {
            return Input::Command(command);
        }

        Input::Invalid(format!("/{name} takes no argument"))
    };
    match name {
        "help" => plain(SlashCommand::Help),
        "clear" => plain(SlashCommand::Clear),
        "retry" => plain(SlashCommand::Retry),
        "quit" => plain(SlashCommand::Quit),
        "system" => Input::Command(SlashCommand::System(change(argument))),
        "image" => Input::Command(SlashCommand::Image(change(argument))),
        "effort" => effort(argument),
        _ => Input::Invalid(format!(
            "unknown command /{name}: see /help, or type // to send a message that starts with a slash"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod parse {
        use super::*;

        #[test]
        fn tells_messages_from_commands() {
            let command = Input::Command;
            for (text, want) in [
                ("hi /help", Input::Message("hi /help".to_owned())),
                ("//etc/hosts", Input::Message("/etc/hosts".to_owned())),
                ("/help", command(SlashCommand::Help)),
                ("/clear  ", command(SlashCommand::Clear)),
                ("/retry", command(SlashCommand::Retry)),
                ("/quit", command(SlashCommand::Quit)),
                ("/system", command(SlashCommand::System(Change::Show))),
                ("/system -", command(SlashCommand::System(Change::Remove))),
                (
                    "/system be brief\nand kind",
                    command(SlashCommand::System(Change::Set(
                        "be brief\nand kind".to_owned(),
                    ))),
                ),
                (
                    "/effort low",
                    command(SlashCommand::Effort(Change::Set(Effort::Low))),
                ),
                (
                    "/effort default",
                    command(SlashCommand::Effort(Change::Remove)),
                ),
                (
                    "/image a b.png",
                    command(SlashCommand::Image(Change::Set("a b.png".to_owned()))),
                ),
            ] {
                assert_eq!(parse(text), want, "{text:?}");
            }
        }

        #[test]
        fn explains_mistakes() {
            for text in ["/nope", "/", "/effort extreme", "/clear all"] {
                assert!(matches!(parse(text), Input::Invalid(_)), "{text:?}");
            }
        }
    }

    mod help {
        use super::*;

        #[test]
        fn fits_a_terminal_of_80_cells() {
            assert!(HELP.lines().all(|line| line.chars().count() <= 80));
        }

        #[test]
        fn names_every_command() {
            for name in [
                "help", "clear", "system", "effort", "image", "retry", "quit",
            ] {
                assert!(HELP.contains(&format!("/{name}")), "{name}");
                assert!(!matches!(parse(&format!("/{name}")), Input::Invalid(_)));
            }
        }
    }
}
