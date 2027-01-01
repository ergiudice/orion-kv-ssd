# Conversation memory

[Project page](../../README.md) · [Server and agents](server.md) · [Full notes and measurements, in Italian](../memoria.md)

The server has two separate memories. Both are on by default and stay on this Mac, unencrypted.

## Conversations resume where they were

Orion saves the internal state of a conversation in `~/Library/Caches/Orion/chats` after ten quiet seconds, when another conversation takes its place, and when it closes. After a restart it resumes from there instead of reading everything again, with the same results.

| First word, conversation of about 7,100 tokens, M4 24 GB | Qwen4 | Defiant |
|---|---:|---:|
| First read, or no saved state | 39.8 s | 32.5–33.6 s |
| After a restart of Orion | 5.3 s | 1.4–2.6 s |
| Next message, after reading the answer | 3.1 s | 0.6 s |

Those 7,100 tokens take 113 MB with Qwen4. The limit is 24 GiB in all, and the conversations unused for longest go first. `--no-chats` turns it off.

## One conversation can use what you said in another

Orion also keeps questions and final answers as text, with their date and project folder, in `~/Library/Caches/Orion/memory`. For each new question it looks for passages of **other** conversations, and a small model decides whether they help. The chosen ones are placed before the question, as information and not as instructions. If nothing helps, the request does not change.

On 72 questions written for the test and used only once, it found 23 of the 32 useful passages and left 38 of the 40 unrelated questions alone.

The choice needs a small extra model that the installer does not include. Without it this part stays off ([setup, in Italian](../prefill.md)). `--no-memory` turns off this memory and stops saving the texts.

## Forget

Close Orion, then:

```sh
.venv/bin/python -m ssd_kv.memory clear
```

It forgets every text and also empties the saved conversations, which contain the same words. The [Italian notes](../memoria.md) explain how to remove single passages.
