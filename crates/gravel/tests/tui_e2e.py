#!/usr/bin/env python3
"""Drives the real `gravel` binary in a real terminal (tmux) against the mock server, on loopback.

Not run by `cargo test`, as it needs tmux and a server process. Screens go to stdout:

    cargo build -p gravel && cargo build -p gravel-server --example mock_server
    python crates/gravel/tests/tui_e2e.py target/debug/gravel target/debug/examples/mock_server
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time

SOCKET = f"gravel-e2e-{os.getpid()}"
FAILURES = []

# Without line editing, bash leaves the bracketed paste mode alone, so that the checks see what the
# chat did to it.
SHELL = "bash --norc --noprofile --noediting"


def check(name, condition, detail=""):
    """Records and prints one check."""
    print(f"{'ok  ' if condition else 'FAIL'} {name}{f'  [{detail}]' if detail and not condition else ''}")
    if not condition:
        FAILURES.append(name)


def tmux(*args):
    """Runs a tmux command on a server of its own, without the user's configuration."""
    command = ["tmux", "-L", SOCKET, "-f", "/dev/null", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def screen(title=None):
    """The current screen, printed if it has a title."""
    text = tmux("capture-pane", "-p", "-t", "e2e")
    if title:
        width = int(tmux("display", "-p", "-t", "e2e", "#{pane_width}"))
        print(f"\n--- {title} {'-' * max(0, width - len(title) - 5)}\n{text.rstrip()}\n{'-' * width}")
    return text


def wait_for(text, timeout=5):
    """Waits until the screen has a text."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if text in screen():
            return True
        time.sleep(0.03)
    return False


def keys(*names):
    """Presses keys by their tmux names."""
    tmux("send-keys", "-t", "e2e", *names)


def type_text(text):
    """Types text literally."""
    tmux("send-keys", "-t", "e2e", "-l", text)


def shell(command):
    """Types a command at the shell prompt."""
    type_text(command)
    keys("Enter")


def modes():
    """The state of the terminal: alternate screen, cursor, bracketed paste."""
    flags = "#{alternate_on} #{cursor_flag} #{bracket_paste_flag}"
    return tmux("display", "-p", "-t", "e2e", flags).strip()


def stty(path):
    """Records the terminal's line settings, from inside it."""
    if os.path.exists(path):
        os.remove(path)
    shell(f"stty -a > {path}.tmp; mv {path}.tmp {path}")
    end = time.monotonic() + 5
    while not os.path.exists(path) and time.monotonic() < end:
        time.sleep(0.02)
    # Without the size, which the test changes itself.
    return re.sub(r"rows \d+; columns \d+;", "", open(path).read())


def restored(name, before, folder):
    """Checks that the terminal is as it was before the chat."""
    check(f"{name}: screen, cursor and paste modes restored", modes() == before[0], modes())
    check(f"{name}: line settings restored", stty(f"{folder}/after") == before[1])


def chat_tour(before, folder):
    """Sends, stops, scrolls, pastes, resizes and leaves."""
    shell("$GRAVEL chat --effort low; echo code=$?")
    check("chat opens", wait_for("Chatting with mock-qwen4"))
    check("chat takes the alternate screen", modes() == "1 1 1", modes())

    type_text("Hello, 東京 👋")
    keys("Enter")
    check("an answer arrives", wait_for("Hello from the mock backend."))
    check("the status has the speed of the prompt", wait_for("cache 0% · prefill 2000 tok/s"))
    # Both do not fit in 80 columns.
    tmux("resize-window", "-t", "e2e", "-x", "100", "-y", "24")
    check("the status has the server's counts", wait_for("output 10 (5 reasoning)"))
    tmux("resize-window", "-t", "e2e", "-x", "80", "-y", "24")
    time.sleep(0.4)
    screen("an answer with reasoning")

    keys("C-r")
    check("reasoning hides", wait_for("▸ reasoning, 5 words"))
    screen("reasoning hidden")
    keys("C-r")

    type_text("__wait_cancel__")
    keys("Enter")
    check("a partial answer shows", wait_for("waiting") and wait_for("answering"))
    screen("while answering")
    keys("Escape")
    check("the partial answer is kept", wait_for("[stopped by you]"))
    screen("stopped, partial answer kept")

    tmux("set-buffer", "a pasted\nmessage of\nthree lines")
    tmux("paste-buffer", "-p", "-t", "e2e")
    check("a paste is not sent", wait_for("three lines"))
    screen("a pasted draft")
    tmux("resize-window", "-t", "e2e", "-x", "44", "-y", "14")
    time.sleep(0.4)
    check("the draft survives a resize", "three lines" in screen("resized to 44 by 14"))
    keys("PageUp")
    check("scrolling tells the way back", wait_for("rows below, Ctrl+End"))
    screen("scrolled up")
    tmux("resize-window", "-t", "e2e", "-x", "80", "-y", "24")
    time.sleep(0.4)
    keys("Enter")
    check("the pasted message is answered", wait_for("ready"))

    shell("/help")
    check("help shows", wait_for("leave, if the message is empty"))
    screen("help")
    type_text("__stream_error__")
    keys("Enter")
    check("a failure shows", wait_for("[failed: the mock failed in mid-stream]"))
    shell("/quit")
    check("/quit exits with 0", wait_for("code=0"))
    restored("/quit", before, folder)
    screen("the shell after leaving")


def child_pid():
    """The process of the running chat."""
    pane = tmux("display", "-p", "-t", "e2e", "#{pane_pid}").strip()
    return int(subprocess.run(["pgrep", "-P", pane, "-x", "gravel"], capture_output=True, text=True).stdout)


def other_exits(before, folder):
    """Leaves in every other way."""
    for name, leave, code in [
        ("Ctrl+D", lambda: keys("C-d"), 0),
        ("Ctrl+C twice", lambda: keys("C-c", "C-c"), 0),
        ("SIGTERM", lambda: os.kill(child_pid(), signal.SIGTERM), 143),
        ("SIGTERM while answering", lambda: os.kill(child_pid(), signal.SIGTERM), 143),
    ]:
        shell("clear; $GRAVEL chat; echo code=$?")
        wait_for("Chatting with")
        if "answering" in name:
            type_text("__wait_cancel__")
            keys("Enter")
            wait_for("answering")
        leave()
        check(f"{name} exits with {code}", wait_for(f"code={code}"), screen())
        restored(name, before, folder)


def complete_on_a_terminal(before, folder):
    """Checks that `gravel complete` leaves the terminal alone."""
    shell("clear; $GRAVEL complete hi; echo code=$?")
    check("complete prints a line on a terminal", wait_for("Hello from the mock backend.\ncode=0"), screen())
    restored("complete", before, folder)
    shell("clear; $GRAVEL complete __wait_cancel__; echo code=$?")
    wait_for("waiting")
    keys("C-c")
    check("Ctrl+C ends complete with 130", wait_for("code=130"), screen())
    restored("complete after Ctrl+C", before, folder)
    shell("clear; $GRAVEL complete; echo code=$?")
    check("complete asks for a prompt", wait_for("code=2"), screen())
    shell("clear; $GRAVEL chat | cat; echo hi | $GRAVEL chat; echo code=$?")
    check("chat refuses a pipe", wait_for("code=2") and screen().count("needs a terminal") == 2, screen())
    screen("refusals")


def hang_up():
    """Closes the terminal under a chat."""
    shell("clear; $GRAVEL chat")
    wait_for("Chatting with")
    process = f"/proc/{child_pid()}"
    tmux("kill-session", "-t", "e2e")
    end = time.monotonic() + 3
    while os.path.exists(process) and time.monotonic() < end:
        time.sleep(0.05)
    check("a chat ends with its terminal", not os.path.exists(process))


def main():
    """Runs everything."""
    gravel, server = (os.path.abspath(path) for path in sys.argv[1:3])
    mock = subprocess.Popen([server], stdout=subprocess.PIPE, text=True)
    address = mock.stdout.readline().split()[-1]
    environment = [f"GRAVEL={gravel}", f"GRAVEL_URL=http://{address}", "GRAVEL_API_KEY=", "PS1=$ ", "HISTFILE="]
    try:
        with tempfile.TemporaryDirectory() as folder:
            options = [part for value in environment for part in ("-e", value)]
            tmux("new-session", "-d", "-s", "e2e", "-x", "80", "-y", "24", *options, SHELL)
            wait_for("$")
            before = (modes(), stty(f"{folder}/before"))
            chat_tour(before, folder)
            other_exits(before, folder)
            complete_on_a_terminal(before, folder)
            hang_up()
    finally:
        subprocess.run(["tmux", "-L", SOCKET, "kill-server"], check=False, capture_output=True)
        mock.terminate()
    print(f"\n{len(FAILURES)} failures: {FAILURES}" if FAILURES else "\nall passed")
    sys.exit(bool(FAILURES))


if __name__ == "__main__":
    main()
