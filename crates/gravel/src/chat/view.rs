//! Draws the chat.

use std::time::Instant;

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};
use unicode_segmentation::UnicodeSegmentation as _;
use unicode_width::UnicodeWidthStr as _;

use super::app::App;
use super::transcript::{Row, Tone};
use super::wrap::{cells, clip};

/// The most rows of the message editor.
const MAX_EDITOR_ROWS: usize = 8;

/// The most cells of the model's name in the status line.
const MAX_MODEL_WIDTH: usize = 24;

/// The separator in the status line.
const SEPARATOR: &str = " · ";

/// The style of a row.
fn style(tone: Tone) -> Style {
    let style = Style::new();
    match tone {
        Tone::User => style.fg(Color::Cyan).add_modifier(Modifier::BOLD),
        Tone::Model => style.fg(Color::Green).add_modifier(Modifier::BOLD),
        Tone::Plain => style,
        Tone::Dim => style.add_modifier(Modifier::DIM),
        Tone::Notice => style.fg(Color::Yellow),
        Tone::Problem => style.fg(Color::Red),
    }
}

/// A row as a line.
fn line(row: &Row) -> Line<'_> {
    Line::styled(row.text.as_str(), style(row.tone))
}

/// Expands the tabs of an editor row.
fn expand_tabs(text: &str) -> String {
    let mut column = 0;
    text.graphemes(true)
        .map(|grapheme| {
            let (text, width) = cells(grapheme, column);
            column += width;
            text
        })
        .collect()
}

/// Joins as many parts as fit the width. The first one is always there, cut if need be.
fn join_fitting(parts: &[String], width: usize) -> String {
    let mut text = parts
        .first()
        .map_or_default(|first| clip(first, MAX_MODEL_WIDTH.min(width)));
    for part in parts.iter().skip(1) {
        if text.width() + SEPARATOR.width() + part.width() <= width {
            text.push_str(SEPARATOR);
            text.push_str(part);
        }
    }

    text
}

/// A count as cells, which never exceeds what a terminal can have.
fn to_cells(count: usize) -> u16 {
    u16::try_from(count).unwrap_or(u16::MAX)
}

/// Draws the whole chat, telling it the size of its parts.
pub fn draw(frame: &mut Frame<'_>, (app, now): (&mut App, Instant)) {
    let area = frame.area();
    app.editor.set_width(usize::from(area.width));
    let wanted = app.editor.layout().rows.len().min(MAX_EDITOR_ROWS);
    let wanted = wanted.min(usize::from(area.height / 3).max(1));
    let [transcript, editor, status] = Layout::vertical([
        Constraint::Min(0),
        Constraint::Length(to_cells(wanted + 1)),
        Constraint::Length(1),
    ])
    .areas(area);
    app.transcript.resize((
        usize::from(transcript.width),
        usize::from(transcript.height),
    ));
    if app.transcript.is_empty() {
        let banner = crate::cli::banner();
        let dim = Style::new().add_modifier(Modifier::DIM);
        let lines: Vec<Line<'_>> = banner
            .lines()
            .map(|text| Line::styled(text.to_owned(), dim))
            .collect();
        frame.render_widget(Paragraph::new(lines), transcript);
    } else {
        let lines: Vec<Line<'_>> = app.transcript.visible().map(line).collect();
        frame.render_widget(Paragraph::new(lines), transcript);
    }

    draw_editor(frame, (app, editor));
    let text = join_fitting(&app.status(now), usize::from(status.width));
    let bar = Style::new().add_modifier(Modifier::REVERSED);
    frame.render_widget(Paragraph::new(text).style(bar), status);
}

/// Draws the message editor, under a rule that tells what is attached and what is below the screen.
fn draw_editor(frame: &mut Frame<'_>, (app, area): (&App, Rect)) {
    let names: Vec<&str> = app.image_names().collect();
    let left = match names.as_slice() {
        [] => " message ".to_owned(),
        names => format!(" message with {} ", names.join(", ")),
    };
    let right = match app.transcript.rows_below() {
        0 => String::new(),
        below => format!(" {below} rows below, Ctrl+End "),
    };
    let left = clip(&left, usize::from(area.width).saturating_sub(right.width()));
    let dim = Style::new().add_modifier(Modifier::DIM);
    let block = Block::new()
        .borders(Borders::TOP)
        .border_style(dim)
        .title_top(left)
        .title_top(Line::from(Span::styled(right, style(Tone::Notice))).right_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let layout = app.editor.layout();
    let height = usize::from(inner.height);
    if height == 0 || inner.width == 0 {
        return;
    }

    let first = (layout.cursor_row + 1).saturating_sub(height);
    let lines: Vec<Line<'_>> = layout
        .rows
        .iter()
        .skip(first)
        .take(height)
        .map(|row| Line::raw(expand_tabs(&app.editor.text()[row.clone()])))
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
    frame.set_cursor_position(Position {
        x: inner.x + to_cells(layout.cursor_column).min(inner.width - 1),
        y: inner.y + to_cells(layout.cursor_row - first),
    });
}
