#!/usr/bin/env python3
"""Asks the real model about pictures whose content is beyond doubt, through both official SDKs and the command line.

Not run by `cargo test`: it needs a GPU, the pack, 18 GB of RAM and a venv with `openai`, `anthropic` and `pillow`.

    cargo build --release -p gravel
    python crates/gravel/tests/vision_e2e.py target/release/gravel models/qwen4-35b-a3b.gravel [PART...] [-- OPTION...]

The parts are `answers`, `turns`, `together`, `hostile` and `cli`, and without any, all of them run. The options go to `gravel serve`, such as
`--slots 4` or `--gpu 0,1`. The card is 0 if they do not say.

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
import threading
import time
import zlib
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
    only = ask(openai_image(encode(shape("triangle", "green"))), text("What colour is the shape? Answer in one word."))
    says("openai colour of the green triangle", only, "green")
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


COLOURS = {"circle": "red", "triangle": "green", "square": "blue"}


def check_turns(base):
    """Follow-up turns. Two pictures of one size have the same tokens, so only their pixels can say what to reuse."""
    openai_client = openai.OpenAI(base_url=f"{base}/v1", api_key="none", max_retries=0, timeout=300)
    anthropic_client = anthropic.Anthropic(base_url=base, api_key="none", max_retries=0, timeout=300)

    def by_openai(messages):
        options = {"model": MODEL, "temperature": 0, "max_tokens": 40, "reasoning_effort": "none"}
        reply = openai_client.chat.completions.create(messages=messages, **options)
        return reply.choices[0].message.content, reply.usage.prompt_tokens_details.cached_tokens

    def by_anthropic(messages):
        options = {"model": MODEL, "max_tokens": 40, "thinking": {"type": "disabled"}, "extra_body": {"temperature": 0}}
        reply = anthropic_client.messages.create(messages=messages, **options)
        return reply.content[0].text, reply.usage.cache_read_input_tokens

    for api, ask, part in (("openai", by_openai, openai_image), ("anthropic", by_anthropic, anthropic_image)):
        # The size is not used by other checks, so that nothing of it was reused before.
        size = (520, 392) if api == "openai" else (392, 520)
        pictures = {kind: part(encode(shape(kind, colour, size))) for kind, colour in COLOURS.items()}
        tokens = round(size[0] / 32) * round(size[1] / 32)

        def talk(kind):
            return [
                {"role": "user", "content": [pictures[kind], text("Look at this picture and say only: I see it.")]},
            ]

        def later(kind, said):
            question = text("What shape is it, and what colour is it? Answer in a few words.")
            return [*talk(kind), {"role": "assistant", "content": said}, {"role": "user", "content": [question]}]

        said, cached = ask(talk("circle"))
        check(f"{api} first turn reuses no image", cached < tokens, f"{cached} of at least {tokens}")
        answer, cached = ask(later("circle", said))
        names(f"{api} follow-up about the same image", answer, "red", "circle")
        check(f"{api} follow-up reuses the image", cached >= tokens, f"{cached} of at least {tokens}")
        # The same conversation to the letter, with another picture of the same size.
        for kind in ("triangle", "square", "circle"):
            answer, cached = ask(later(kind, said))
            names(f"{api} the same turns with a {kind} in the picture", answer, COLOURS[kind], kind)
            if kind != "circle":
                check(f"{api} the {kind} is not taken from another image", cached < tokens, f"{cached}")
            else:
                # With several slots, the circle's first conversation may still be in one, so its image may be reused here.
                again, cached = ask(later(kind, said))
                check(f"{api} the same request again reuses the image", cached >= tokens, f"{cached}")
                names(f"{api} the same request again", again, COLOURS[kind], kind)


def check_together(base):
    """Many requests at once, each with its own picture of the same size, or with none."""
    client = openai.OpenAI(base_url=f"{base}/v1", api_key="none", max_retries=0, timeout=600)
    options = {"model": MODEL, "temperature": 0, "max_tokens": 60, "reasoning_effort": "none"}
    answers = {}

    def ask(number):
        question = text("Read the number in the picture. Then say how many digits it has.")
        content = [openai_image(encode(written(f"No. {number}"))), question]
        if number is None:
            content = [text("Name the planets from the sun outwards, with commas.")]
        messages = [{"role": "user", "content": content}]
        try:
            first = client.chat.completions.create(messages=messages, **options).choices[0].message.content
            messages += [{"role": "assistant", "content": first}, {"role": "user", "content": "Repeat the number once more."}]
            second = client.chat.completions.create(messages=messages, **options).choices[0].message.content
            answers[number] = (first, second)
        except openai.APIError as error:
            answers[number] = (str(error), "")

    numbers = [4827, 1936, 7305, 2648, 9151, 3072, 6489, 5513, None]
    threads = [threading.Thread(target=ask, args=(number,)) for number in numbers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for number in numbers[:-1]:
        first, second = answers[number]
        says(f"together: {number}", first, str(number))
        says(f"together: {number} in the next turn", second, str(number))
        others = [str(other) for other in numbers[:-1] if other != number and str(other) in first + second]
        check(f"together: {number} sees no other picture", not others, str(others))
    says("together: text without a picture", answers[None][0], "mercury", "venus", "earth", "mars", "jupiter")


def memory(process, name):
    """A line of `/proc/PID/status` in MB."""
    with open(f"/proc/{process.pid}/status", encoding="ascii") as status:
        return next(int(line.split()[1]) // 1024 for line in status if line.startswith(f"{name}:"))


def claims(width, height, data=b""):
    """A PNG with a header of this size and other data."""
    def chunk(kind, body):
        return len(body).to_bytes(4) + kind + body + zlib.crc32(kind + body).to_bytes(4)

    header = width.to_bytes(4) + height.to_bytes(4) + bytes([8, 2, 0, 0, 0])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b"")


def check_hostile(base, server):
    """Files that are broken, cut off, or larger than they look. Each is refused with a reason, and the server goes on."""
    client = openai.OpenAI(base_url=f"{base}/v1", api_key="none", max_retries=0, timeout=300)
    anthropic_client = anthropic.Anthropic(base_url=base, api_key="none", max_retries=0, timeout=300)
    options = {"model": MODEL, "temperature": 0, "max_tokens": 5, "reasoning_effort": "none"}

    def ask(*content):
        messages = [{"role": "user", "content": [*content, text("What is this?")]}]
        return client.chat.completions.create(messages=messages, **options).choices[0].message.content

    def refused(name, *content, kind=openai.BadRequestError, word="image 1"):
        try:
            check(f"refuses {name}", False, f"it answered {ask(*content)!r}")
        except kind as error:
            check(f"refuses {name}", word in str(error), str(error)[:300])
        except openai.APIError as error:
            check(f"refuses {name}", False, f"{type(error).__name__}: {error}"[:300])

    def raw(data, media="image/png"):
        return openai_image(base64.b64encode(data).decode(), media)

    picture = corners()
    for kind in ("PNG", "JPEG", "GIF", "WEBP"):
        whole = base64.b64decode(encode(picture, kind))
        for percent in (1, 50, 95):
            cut = whole[: len(whole) * percent // 100]
            refused(f"{percent}% of a {kind}", raw(cut))
            media = f"image/{kind.lower()}"
            source = {"type": "base64", "media_type": media, "data": base64.b64encode(cut).decode()}
            try:
                message = {"role": "user", "content": [{"type": "image", "source": source}]}
                anthropic_client.messages.create(model=MODEL, max_tokens=5, messages=[message])
                check(f"anthropic refuses {percent}% of a {kind}", False, "it answered")
            except anthropic.BadRequestError as error:
                check(f"anthropic refuses {percent}% of a {kind}", "image 1" in str(error), str(error)[:300])
    damaged = bytearray(base64.b64decode(encode(picture)))
    damaged[len(damaged) // 2] ^= 0xFF
    refused("a PNG with a changed byte", raw(bytes(damaged)))
    refused("an empty file", raw(b""), word="base64")
    refused("base64 that is none", {"type": "image_url", "image_url": {"url": "data:image/png;base64,%%%%"}}, word="")
    for name, data in (("an SVG", b"<svg/>"), ("a PDF", b"%PDF-1.4"), ("a BMP", b"BM" + bytes(60)), ("zeros", bytes(1000))):
        refused(name, raw(data))
    refused("400 million pixels", raw(claims(20_000, 20_000)))
    refused("2 billion pixels", raw(claims(65_000, 32_000)))
    refused("a side of 2^31 - 1", raw(claims(2**31 - 1, 1)))
    refused("a ratio of 300", raw(claims(9000, 30)))
    for url in ("file:///etc/passwd", "http://127.0.0.1:1/cat.png", "ftp://127.0.0.1/cat.png"):
        refused(url, {"type": "image_url", "image_url": {"url": url}}, word="")
    small = openai_image(encode(shape("circle", "red", (64, 64))))
    refused("101 images", *[small] * 101, word="101 images")
    large = openai_image(encode(Image.new("RGB", (4000, 4000), "white")))
    context = client.models.list().data[0].model_dump().get("context_length") or 32_768
    refused("more image tokens than the context", *[large] * (context // 15_000 + 1), word="context")
    refused("a body over the limit", raw(bytes(70 << 20)), kind=openai.APIStatusError, word="")

    # The header is honest and 150 MB are decoded before the data turns out to end. Many of them at once have to take turns.
    with open(f"/proc/{server.pid}/clear_refs", "w", encoding="ascii") as clear:
        clear.write("5")
    before = memory(server, "VmRSS")
    bomb = raw(claims(20_000, 2_500, bytes(20_000 * 3 * 2_400)))
    errors = []

    def attack():
        try:
            errors.append(f"answered {ask(bomb)}")
        except openai.APIStatusError as error:
            errors.append(error.status_code)

    threads = [threading.Thread(target=attack) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    grown = memory(server, "VmHWM") - before
    # Each takes 48 MB of the 512 MB for all requests. Those that find no room are told to come back, which is a 503.
    right = len(errors) == 16 and set(errors) <= {400, 503} and errors.count(400) >= 10
    check("16 cut-off images of 50 million pixels are refused", right, str(errors))
    check("and take turns with the memory", grown < 700, f"{grown} MB more at the peak, {before} MB before")
    check("answers after all that", len(ask(small)) > 0)
    check("the server still runs after hostile images", server.poll() is None)


def complete(binary, source, picture):
    """Runs `gravel complete --image`."""
    command = [binary, "complete", *source, "--temperature", "0", "--effort", "none", "--max-tokens", "40"]
    prompt = "What is written in the picture? Answer with the text only."
    done = subprocess.run([*command, "--image", str(picture), prompt], capture_output=True, text=True, timeout=600)
    return done.stdout if done.returncode == 0 else f"exit {done.returncode}: {done.stderr[-400:]}"


def main():
    """Starts the server, asks everything and stops it. Then the command line loads the model itself."""
    binary, pack, *rest = sys.argv[1:]
    split = rest.index("--") if "--" in rest else len(rest)
    parts = set(rest[:split]) or {"answers", "turns", "together", "hostile", "cli"}
    options = rest[split + 1 :]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    card = ["--pack", pack, *([] if "--gpu" in options else ["--gpu", "0"])]
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GRAVEL_")}
    server = subprocess.Popen([binary, "serve", *card, *options, "--listen", f"127.0.0.1:{port}"], env=environment)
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
            if "answers" in parts:
                check_openai(base)
                check_anthropic(base)
            if "turns" in parts:
                check_turns(base)
            if "together" in parts:
                check_together(base)
            if "hostile" in parts:
                check_hostile(base, server)
            if "cli" in parts:
                says("gravel complete --url --image", complete(binary, ["--url", base], picture), "2460")
            check("the server still runs", server.poll() is None)
        finally:
            server.terminate()
            server.wait(60)
        if "cli" in parts:
            says("gravel complete --pack --image", complete(binary, card, picture), "2460")
    print(f"{len(FAILURES)} failures: {FAILURES}" if FAILURES else "all checks passed")
    sys.exit(bool(FAILURES))


if __name__ == "__main__":
    main()
