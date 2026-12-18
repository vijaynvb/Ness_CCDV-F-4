from dotenv import load_dotenv
load_dotenv()

from anthropic import Anthropic

client = Anthropic()
model = "claude-haiku-5-5"

SYSTEM = "You are a concise technical assistant. should answer only in 2 sentences"   # TODO 4: experiment with this

# chat bot -> only last 10 convesation is stored
messages = []

def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})

def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})

def text_of(message):
    """Join the text blocks. content[0] is not always text: it can be a thinking or tool_use block."""
    return "".join(b.text for b in message.content if b.type == "text")

def stream_reply(messages):
    with client.messages.stream(model=model, max_tokens=100, messages=messages) as stream:
        for text in stream.text_stream:
            pass
        final = stream.get_final_message()
    return text_of(final) 

while True:
    user_input = input("\nYou: ")
    if user_input.strip().lower() in {"exit", "quit"}:
        break
    add_user_message(messages, user_input)
    reply = stream_reply(messages)
    print(f"Claude: {reply}", end="")
    add_assistant_message(messages, reply)      # keep the history in sync
    print(f"\n total tokens {client.messages.count_tokens(model=model, messages=messages)}")

# Compaction -> messages -> sumarrization -> 1m -> 200k tokens -> 