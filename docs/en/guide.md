# Short guide

[Project page](../../README.md) · [Italiano](../guida.md) · [Server and agents](server.md) · [Qwen4](qwen4.md) · [Conversation memory](memory.md)

## Install

1. Get the project: `git clone https://github.com/ergiudice/orion-kv-ssd.git`.
2. Open **Install Orion.command** from the Finder. It prepares Python and the libraries inside the project folder, checks the GPU and asks which models to download.
3. From then on open **Start Orion.command**.

You need a Mac with an Apple chip. The installer uses [uv](https://docs.astral.sh/uv/), and offers to install it from its official site if it is missing. Every model file comes from a fixed revision on Hugging Face and is checked against its SHA-256. An interrupted download goes on from where it was when you open the installer again.

If you downloaded the project as a ZIP, macOS may refuse to open the `.command` files. With `git clone` this does not happen. From the Terminal the same installation is:

```sh
ORION_LANG=en zsh scripts/install.sh
```

## Models

| Name in the installer | Good for | Download | Writing speed on our M4, 24 GB |
|---|---|---:|---:|
| `smol` SmolLM2 135M | Only to try the installation | 0.3 GB | — |
| `llama8` Llama 3.1 8B | Chat | 4.5 GB | 13–18 tok/s in short chats |
| `qwen4` Qwen4 35B | Better answers, agents, very long conversations | 36.9 GB | 8–15 tok/s |
| `vision` | Images for Qwen4 | 0.6 GB | — |

To add one later: `ORION_LANG=en .venv/bin/python scripts/models.py`.

These also work, but have to be set up by hand, with notes in Italian: [Defiant 9B](../selezione.md), [Dory2.0 4B](../dory.md), [Muse-Glimmer 1.5 30B](../glimmer.md) and Qwen3 30B A3B. Gemma, Mistral, DeepSeek and other families need an adapter.

## What the launcher offers

1. **Chat in the Terminal.** One question per line, `exit` to close. Orion remembers the conversation while it stays open.
2. **OpenCode on a folder**, if it is installed. Your OpenCode configuration is not changed.
3. **Server for other apps.** It shows the address and the model name to enter in the app. Ctrl-C closes it.
4. **Hermes Agent on a folder**, or its desktop app, with Qwen4 and Defiant.

**Claude Code and Codex** work with the Orion server open: [the two commands](server.md#claude-code-and-codex).

**Start Hermes.command** opens the Hermes desktop app with no questions: you choose and change the model inside the app.

## Good to know

- **Memory.** Close heavy apps. More free memory means fewer reads from the SSD.
- **The first message of an agent takes longer.** Qwen4 reads the agent's instructions once, in about a minute, then finds them on the disk.
- **Very long texts.** Qwen4 reads 131,072 tokens in about 7 and a half minutes and 524,288 in about 38. It happens once per conversation.
- **Check the results.** In our tests Qwen4 gives a useful first version, with mistakes that need a review.
- **Long conversations with agents.** When the space runs out the agent asks for a summary, written by the model. Keep in a file whatever must not be lost.
- **Space.** Saved conversations and instructions are in `~/Library/Caches/Orion`, not encrypted. Each of the two kinds takes at most 24 GiB. You can delete the folder when Orion is closed.

## Remove Orion

Delete the project folder and `~/Library/Caches/Orion`. Nothing else is installed, except uv if you accepted it.
