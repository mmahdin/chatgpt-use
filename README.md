# chatgpt-use

A Rust CLI for using ChatGPT from your terminal through a signed-in Chrome browser. Ask questions, run a local coding agent, and continue conversations across terminal sessions. No API key is required.

This is an unofficial, experimental browser integration, based on [leeguooooo/chatgpt-use](https://github.com/leeguooooo/chatgpt-use).

## Setup (Linux)

Requires Rust/Cargo, Google Chrome signed in to ChatGPT, and the patched `chrome-use` build with its browser extension and native host configured. The upstream `chrome-use` build alone may duplicate long pasted text.

With both customized repositories checked out next to each other as `chatgpt-use/` and `chrome-use/`, run from their parent directory:

```bash
mkdir -p bin
(cd chrome-use/cli && cargo build --release --locked && install -m 0755 target/release/chrome-use ../../bin/chrome-use)
(cd chatgpt-use && cargo build --release --locked && install -m 0755 target/release/chatgpt-use ../bin/chatgpt-use)
export PATH="$PWD/bin:$PATH"
alias cgu=chatgpt-use
```

For headless screenshots (optional):

```bash
python3 -m venv ~/.local/share/cgu-visual/venv
~/.local/share/cgu-visual/venv/bin/pip install 'playwright>=1.48,<2'
export CGU_SCREENSHOT_CHROME="$(command -v google-chrome)"
```

## Usage

```bash
# Ask a question
cgu ask "What is 2 + 2?"

# Choose a model and thinking effort
cgu ask --model GPT-6.2 --effort high "Explain this algorithm"

# Run an agent in the current project directory
cgu run "Analyze this repository"

# Start an interactive coding session
cgu run -i --model GPT-6.2 --effort high

# Resume a previous interactive session
cgu run -i --resume-run CHECKPOINT_ID

# Attach an image to the initial task
cgu run --image ./design.png "Review this design"

# Capture and analyze a local web page (start the dev server first)
cgu run "Use screenshot_page to inspect http://localhost:5173 at 1440x900"
```

In interactive mode, enter a task at `cgu>`. Use `/status` to display the checkpoint ID, `/help` for help, and `/exit` to leave.

Tested model options: `GPT-6.2`, `GPT-6`, `Latest`. Thinking effort: `instant`, `medium`, `high`, `extra-high` (availability depends on your account and model). Omit both flags to use the current setting.

## How it works

`Terminal -> chatgpt-use -> chrome-use -> ChatGPT Web`

In `run` mode, the model requests local tools, the CLI executes them, and returns their results to the same conversation. Tools can read and modify files, run shell commands, view images, and capture headless screenshots of local web pages.

Open `cgu run -i` in multiple terminals to run independent agents with separate browser sessions, conversations, and checkpoints. Virtual Paste keeps prompt delivery separate from your system clipboard; shared browser input operations are briefly serialized.

## Notes

- Normal ChatGPT account limits still apply. The web interface can change and break automation.
- Agents can execute local commands with your permissions; use trusted workspaces and avoid concurrent edits to the same files.
- Checkpoint recovery supports completed turns and certain interrupted states. Ambiguous submissions and network interruptions are not fully recoverable yet.
- The CLI may refuse to send if a previous draft remains in the composer; inspect and clear the draft before retrying.

## License

MIT. See [LICENSE](LICENSE).
