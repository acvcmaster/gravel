#!/usr/bin/env python3
"""Asks the real model about pictures whose content is beyond doubt, through both official SDKs and the command line.

Not run by `cargo test`: it needs a GPU, the pack, 18 GB of RAM and a venv with `openai`, `anthropic` and `pillow`.

    cargo build --release -p gravel
    python crates/gravel/tests/vision_e2e.py target/release/gravel models/qwen4-35b-a3b.gravel

Every picture is drawn here, and every answer is greedy without reasoning, so a run repeats.
"""

import base64
import io
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import anthropic
import openai
from PIL import Image, ImageDraw, ImageFont

FAILURES = []
MODEL = "qwen4-35b-a3b"


def check(name, condition, detail=""):
    """Records and prints one check."""
    print(f"{'ok  ' if condition else 'FAIL'} {name}  [{detail.strip()!r}]", flush=True)
    if not condition:
        FAILURES.append(name)


def says(name, answer, *words):
    """Checks that an answer has these words in this order."""
    at, rest = 0, answer.lower()
    for word in words:
        at = rest.find(word, at)
        if at < 0:
            break
        at += len(word)
    check(name, at >= 0, answer)


def names(name, answer, *words):
    """Checks that an answer has these words in any order."""
    check(name, all(word in answer.lower() for word in words), answer)


def encode(image, kind="PNG", **options):
    """A picture as base64."""
    data = io.BytesIO()
    image.save(data, kind, **options)
    return base64.b64encode(data.getvalue()).decode()


def shape(kind, colour, size=(400, 400), background="white"):
    """One shape in the middle."""
    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    width, height = size
    side = min(size) // 3
    box = (width // 2 - side, height // 2 - side, width // 2 + side, height // 2 + side)
    if kind == "circle":
        draw.ellipse(box, fill=colour)
    if kind == "square":
        draw.rectangle(box, fill=colour)
    if kind == "triangle":
        draw.polygon([(width // 2, box[1]), (box[0], box[3]), (box[2], box[3])], fill=colour)
    return image


def written(text, size=(640, 200), scale=72):
    """Black text on white."""
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).text((30, 50), text, fill="black", font=ImageFont.load_default(scale))
    return image


def corners():
    """A large picture with a word in each corner."""
    image = Image.new("RGB", (1800, 1200), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(90)
    for place, word in (((40, 40), "LEMON"), ((1400, 40), "TIGER"), ((40, 1050), "PIANO"), ((1400, 1050), "RIVER")):
        draw.text(place, word, fill="black", font=font)
    return image


def openai_image(data, media="image/png"):
    """An image part."""
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def anthropic_image(data, media="image/png"):
    """An image block."""
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def text(words):
    """A text part of either API."""
    return {"type": "text", "text": words}


def check_openai(base):
    """The `OpenAI` SDK."""
    client = openai.OpenAI(base_url=f"{base}/v1", api_key="none", max_retries=0, timeout=300)

    def ask(*content, stream=False):
        options = {"model": MODEL, "temperature": 0, "max_tokens": 60, "reasoning_effort": "none"}
        request = {"messages": [{"role": "user", "content": list(content)}], **options}
        if not stream:
            return client.chat.completions.create(**request).choices[0].message.content
        chunks = client.chat.completions.create(**request, stream=True)
        return "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)

    plain = ask(text("Name the largest planet in one word."))
    says("openai text only", plain, "jupiter")

    question = text("What shape is in the picture, and what colour is it? Answer in a few words.")
    circle = openai_image(encode(shape("circle", "red")))
    names("openai red circle", ask(circle, question), "red", "circle")
    other = ask(openai_image(encode(shape("triangle", "green"))), question)
    names("openai green triangle of the same size", other, "green", "triangle")
    names("openai red circle again", ask(circle, question), "red", "circle")
    names("openai question first", ask(question, circle), "red", "circle")

    reading = text("What is written in the picture? Answer with the text only.")
    says("openai streamed text", ask(openai_image(encode(written("GRAVEL 4827"))), reading, stream=True), "gravel", "4827")
    for kind, media in (("JPEG", "image/jpeg"), ("WEBP", "image/webp"), ("GIF", "image/gif")):
        picture = openai_image(encode(written(f"{kind} 5193"), kind), media)
        says(f"openai {kind}", ask(picture, reading), "5193")

    see_through = Image.new("RGBA", (500, 300), (0, 0, 0, 0))
    ImageDraw.Draw(see_through).text((40, 90), "CLEAR 64", fill=(0, 0, 0, 255), font=ImageFont.load_default(80))
    says("openai black on transparent", ask(openai_image(encode(see_through)), reading), "64")

    blue, yellow = openai_image(encode(shape("square", "blue"))), openai_image(encode(shape("square", "yellow")))
    both = text("What colour is the square in the first picture, and in the second? Answer as: first, second.")
    says("openai two images in order", ask(blue, yellow, both), "blue", "yellow")
    says("openai two images swapped", ask(yellow, blue, both), "yellow", "blue")

    large = openai_image(encode(corners()))
    for corner, word in (("top left", "lemon"), ("top right", "tiger"), ("bottom left", "piano"), ("bottom right", "river")):
        answer = ask(large, text(f"Which word is in the {corner} corner? Answer with that word only."))
        says(f"openai {corner}", answer, word)

    check("openai text only is unchanged afterwards", ask(text("Name the largest planet in one word.")) == plain, plain)

    broken = base64.b64encode(b"\x89PNG\r\n\x1a\nnot really").decode()
    for name, url in (("a URL", "http://127.0.0.1:1/cat.png"), ("a broken file", f"data:image/png;base64,{broken}")):
        try:
            ask({"type": "image_url", "image_url": {"url": url}}, question)
            check(f"openai refuses {name}", False, "it answered")
        except openai.BadRequestError as error:
            check(f"openai refuses {name}", "image 1" in error.message, error.message)


def check_anthropic(base):
    """The Anthropic SDK."""
    client = anthropic.Anthropic(base_url=base, api_key="none", max_retries=0, timeout=300)
    options = {"model": MODEL, "max_tokens": 60, "thinking": {"type": "disabled"}}
    options["extra_body"] = {"temperature": 0}  # The SDK no longer has an argument for it.

    def ask(messages, **more):
        reply = client.messages.create(messages=messages, **options, **more)
        return "".join(block.text for block in reply.content if block.type == "text")

    def user(*content):
        return [{"role": "user", "content": list(content)}]

    question = text("What shape is in the picture, and what colour is it? Answer in a few words.")
    square = anthropic_image(encode(shape("square", "blue")))
    names("anthropic blue square", ask(user(square, question)), "blue", "square")

    with client.messages.stream(messages=user(anthropic_image(encode(written("HELLO 7305"))), question), **options) as stream:
        said = stream.get_final_message()
    reply = "".join(block.text for block in said.content if block.type == "text")
    check("anthropic stream answers", len(reply) > 0, reply)
    says("anthropic reads", ask(user(anthropic_image(encode(written("HELLO 7305"))), text("Read the text."))), "7305")

    asked = user(square, question)
    counted = client.messages.count_tokens(model=MODEL, messages=asked, thinking={"type": "disabled"}).input_tokens
    without = client.messages.count_tokens(model=MODEL, messages=user(question), thinking={"type": "disabled"}).input_tokens
    used = client.messages.create(messages=asked, **options).usage.input_tokens
    # 400x400 becomes 416x416 pixels (12.5 tokens round to the even 12, so 384x384), and two control tokens.
    check("anthropic counts image tokens", counted == used and counted - without == 144 + 2, f"{counted} {used} {without}")

    tool = {"name": "screenshot", "description": "Takes a screenshot.", "input_schema": {"type": "object", "properties": {}}}
    call = {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}}
    shown = {"type": "tool_result", "tool_use_id": "toolu_1", "content": [anthropic_image(encode(written("ERROR 918")))]}
    talk = [
        {"role": "user", "content": "Take a screenshot and tell me the error number."},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [shown]},
    ]
    says("anthropic image in a tool result", ask(talk, tools=[tool]), "918")

    remembered = [
        *user(square, question),
        {"role": "assistant", "content": "A blue square."},
        *user(text("Name a fruit of that colour in one word.")),
    ]
    check("anthropic later turn", len(ask(remembered)) > 0, ask(remembered))

    try:
        source = {"type": "url", "url": "http://127.0.0.1:1/cat.png"}
        ask(user({"type": "image", "source": source}, question))
        check("anthropic refuses a URL", False, "it answered")
    except anthropic.BadRequestError as error:
        check("anthropic refuses a URL", "does not fetch URLs" in str(error), str(error))


def complete(binary, source, picture):
    """Runs `gravel complete --image`."""
    command = [binary, "complete", *source, "--temperature", "0", "--effort", "none", "--max-tokens", "40"]
    prompt = "What is written in the picture? Answer with the text only."
    done = subprocess.run([*command, "--image", str(picture), prompt], capture_output=True, text=True, timeout=600)
    return done.stdout if done.returncode == 0 else f"exit {done.returncode}: {done.stderr[-400:]}"


def main():
    """Starts the server, asks everything and stops it. Then the command line loads the model itself."""
    binary, pack = sys.argv[1:3]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    card = ["--pack", pack, "--gpu", "0"]
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GRAVEL_")}
    server = subprocess.Popen([binary, "serve", *card, "--listen", f"127.0.0.1:{port}"], env=environment)
    with tempfile.TemporaryDirectory() as folder:
        picture = pathlib.Path(folder) / "note.png"
        written("COMPLETE 2460").save(picture)
        try:
            deadline = time.time() + 240
            while time.time() < deadline and server.poll() is None:
                try:
                    urllib.request.urlopen(f"{base}/v1/models", timeout=2).read()
                    break
                except OSError:
                    time.sleep(1)
            check_openai(base)
            check_anthropic(base)
            says("gravel complete --url --image", complete(binary, ["--url", base], picture), "2460")
            check("the server still runs", server.poll() is None)
        finally:
            server.terminate()
            server.wait(60)
        says("gravel complete --pack --image", complete(binary, card, picture), "2460")
    print(f"{len(FAILURES)} failures: {FAILURES}" if FAILURES else "all checks passed")
    sys.exit(bool(FAILURES))


if __name__ == "__main__":
    main()
