"""
AI Agent from Scratch — following https://ethantroy.dev/posts/ai-agent-from-scratch/

Supports multiple LLM providers with a single codebase:
  - "openai"     → OpenAI-compatible (works for OpenAI, Gemini, Ollama, etc.)

Quick setup with uv:
  uv run main.py "What files are in the current directory?"

Required env vars:
  LLM_API_KEY        Your API key
  PROVIDER           "anthropic" or "openai"  (default: anthropic)
  LLM_MODEL          Model name               (default: claude-sonnet-4-5-20250514)
  LLM_SYSTEM_PROMPT  System prompt            (default: "You are a helpful assistant.")
  LLM_API_URL        Override the base URL    (optional — useful for Gemini/Ollama)
  LLM_MAX_TOKENS     Max tokens               (default: 1024)
"""

import json, os, pathlib, time, subprocess, sys
import urllib.request, urllib.error, urllib.parse
import dotenv

dotenv.load_dotenv()


# ---------------------------------------------------------------------------
# Config — read everything from env vars so no secrets live in code
# ---------------------------------------------------------------------------

PROVIDER = os.getenv("PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5-coder:1.5b")
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:11434/v1/chat/completions")
LLM_API_KEY = os.environ.get("LLM_API_KEY")

MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# # ---------------------------------------------------------------------------
# # Tools — the agent can call these functions
# # ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full text contents of a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List all files and subdirectories at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file. Creates the file if it doesn't exist, overwrites if it does.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                    },
                    "content": {
                        "type": "string",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command and return its stdout and stderr. Use for compiling, running scripts, git commands, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                    },
                    "cwd": {
                        "type": "string",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web and return a summary of the top results for a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
]


SYSTEM_PROMPT = f"""You are a helpful terminal agent that can call tools to asssist the user. You have access to the following tools:\n\n{TOOLS}\n\nWhen the user asks a question, determine if you need to call a tool to answer the question. If you do, return ONLY JSON in the following format:\n\n{{\n "tool":"tool_name",\n "arguments":{{}}\n}}\n\nReplace "tool_name" with the name of the tool you want to call, and include any necessary arguements in the arguements field. If you do not need to call a tool, answer the user\'s question directly without using JSON."""


def execute_tool(name: str, tool_input: dict) -> str:
    """Run a tool by name and return a string result."""

    # ------------------------------------------------------------------
    # read_file — return the text content of a file
    # ------------------------------------------------------------------
    if name == "read_file":
        path = tool_input.get("path", "")
        try:
            # Read the file content and return it as a string.
            return pathlib.Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            # If the file doesn't exist, return an error message instead.
            return f"Error: file not found — {path}"
        except Exception as e:
            return f"Error reading file: {e}"

    # ------------------------------------------------------------------
    # list_directory — return a sorted list of entries in a directory
    # ------------------------------------------------------------------
    elif name == "list_directory":
        path = tool_input.get("path", ".")
        try:
            # List entries in the directory, sort them, and join into a string.
            entries = sorted(p.name for p in pathlib.Path(path).iterdir())
            # If the directory is empty, return a message saying so.
            directories = "\n".join(entries) if entries else "(empty directory)"
            return directories
        except FileNotFoundError:
            return f"Error: directory not found — {path}"
        except Exception as e:
            return f"Error listing directory: {e}"

    # ------------------------------------------------------------------
    # write_file — write text to a file, creating parent dirs if needed
    # ------------------------------------------------------------------
    elif name == "write_file":
        path = tool_input.get("path", "")
        content = tool_input.get("content", "")
        try:
            # Ensure parent directories exist, then write the file
            p = pathlib.Path(path)

            # Create parent directories if they don't exist
            # Raise an error if the final path already exists as a directory
            p.parent.mkdir(parents=True, exist_ok=True)

            # Write the content to the file, overwriting if it already exists
            p.write_text(content, encoding="utf-8")

            return f"Successfully wrote {len(content)} characters to {path}"

        except Exception as e:
            return f"Error writing file: {e}"

    # ------------------------------------------------------------------
    # run_command — run a shell command, capture stdout + stderr
    # ------------------------------------------------------------------
    elif name == "run_command":
        command = tool_input.get("command", "")
        cwd = tool_input.get("cwd", None)  # optional working directory

        # Safety: warn the model what it's about to run
        print(f"  [run_command] $ {command}")

        try:
            # Run the command, capture stdout and stderr, and return them
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=30,  # safety timeout to prevent hanging
            )

            output = ""
            # Include stdout and stderr in the output, if they exist.
            # This way the model can see both the normal output and any error messages.
            if result.stdout:
                output += f"stdout: \n{result.stdout}\n"

            if result.stderr:
                output += f"stderr: \n{result.stderr}\n"

            if result.returncode != 0:
                output += f"Error: command exited with code {result.returncode}\n"

            return output.strip() or "(no output)"

        except subprocess.TimeoutExpired:
            return "Error: command timed out after 30 seconds"
        except Exception as e:
            return f"Error running command: {e}"

    # ------------------------------------------------------------------
    # web_search — query DuckDuckGo's free Instant Answer API
    # ------------------------------------------------------------------
    elif name == "web_search":
        query = tool_input.get("query", "")
        if not query:
            return "Error: no query provided for web_search"

        try:
            encoded_query = urllib.parse.quote(query)
            # url = f"https://api.duckduckgo.com/?q={encoded_query}&format=json&no_redirect=1"
            url = f"https://api.duckduckgo.com/?q={encoded_query}&format=json&no_html=1&skip_disambig=1"

            req = urllib.request.Request(
                url, headers={"User-Agent": "ai-agent-from-scratch/1.0"}
            )

            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode())

            # DuckDuckGo returns different result types depending on the query
            parts = []

            # The "AbstractText" field often contains a concise summary of the query topic, which is ideal for our purposes.
            if data.get("AbstractText"):
                parts.append(f"Summary: {data['AbstractText']}")
                if data.get("AbstractURL"):
                    parts.append(f"Source: {data['AbstractURL']}")

            # Some queries return a direct "Answer" instead of an "Abstract". Include that too if it's there.
            if data.get("Answer"):
                parts.append(f"Direct answer: {data['Answer']}")
                if data.get("AnswerURL"):
                    parts.append(f"Source: {data['AnswerURL']}")

            # Related topics give you extra context
            if data.get("RelatedTopics"):
                related = data["RelatedTopics"][:5]  # take top 5 related topics

                for topic in related:
                    if (
                        isinstance(topic, dict)
                        and topic.get("Text")
                        and topic.get("FirstURL")
                    ):
                        parts.append(f"- {topic['Text']} (source: {topic['FirstURL']})")

            if not parts:
                return (
                    f"No instant answer found for '{query}'. "
                    "Try a more specific query, or use a paid search API "
                    "(Serper, Tavily, Google Custom Search) for full web results."
                )

            return "\n".join(parts)

        except Exception as e:
            return f"Error searching the web: {e}"

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------
    return f"Unknown tool: {name}"


def _post(url: str, payload: dict) -> dict:
    """Make a POST request and return parsed JSON. Raises on HTTP errors."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise RuntimeError(f"HTTP {e.code}: {body}") from e


def call_llm(messages: list[dict]) -> dict:
    payload = {
        "model": LLM_MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "tools": TOOLS,
    }

    raw = _post(LLM_API_URL, payload)

    choice = raw["choices"][0]
    msg = choice["message"]
    blocks = []

    if msg.get("content"):
        blocks.append({"type": "text", "text": msg["content"]})

    for tc in msg.get("tool_calls", []):
        blocks.append(
            {
                "type": "tool_use",
                "id": tc["id"],
                "name": tc["function"]["name"],
                "input": json.loads(tc["function"]["arguments"]),
            }
        )

    finish = choice.get("finish_reason", "stop")
    stop_reason = "tool_use" if finish == "tool_calls" else "end_turn"

    return {"content": blocks, "stop_reason": stop_reason}


# ---------------------------------------------------------------------------
# Agent loop — this is the core of the article
# ---------------------------------------------------------------------------
def run_agent():
    """
    The agent loop:
      1. Get user input
      2. Call the LLM
      3. If stop_reason == "tool_use"  → execute tools, send results back, go to 2
      4. If stop_reason == "end_turn"  → print response, go to 1
    """
    messages: list[dict] = []

    print(f"\n\nAgent ready (provider = {PROVIDER}, model = {LLM_MODEL})")
    print("Type 'exit' to quit.\n")

    while True:
        # --- Get user input ---
        try:
            user_input = input("\n> You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if user_input.lower() in ("exit", "quit"):
            print("Bye!")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # --- Inner agent loop: keep calling until no more tool_use ---
        while True:
            # Call the llm
            try:
                resp = call_llm(messages)
            except RuntimeError as e:
                print(f"[error] {e}")
                break

            # Append the assistant's response to history
            messages.append({"role": "assistant", "content": resp["content"]})

            # If the model didn't ask to use a tool, we're done
            if resp["stop_reason"] != "tool_use":
                # No tool calls — print the text and return to user input
                for block in resp["content"]:
                    if block["type"] == "text":
                        print(f"\nAssistant: {block['text']}\n")
                break

            # Execute every tool the model asked for and send results back
            tool_results = []
            for block in resp["content"]:
                if block["type"] == "tool_use":
                    print(f"  [calling tool: {block['name']}({block['input']})]")
                    result = execute_tool(block["name"], block["input"])

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": result,
                        }
                    )

            # Send tool results back as a user message (this is how the protocol works)
            messages.append({"role": "user", "content": tool_results})


# ---------------------------------------------------------------------------
# One-shot mode — useful for quick tests from the command line
# ---------------------------------------------------------------------------
def run_oneshot(prompt: str):
    """Single question, single answer. No loop, no tools."""
    messages = [{"role": "user", "content": prompt}]
    try:
        resp = call_llm(messages)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    for block in resp["content"]:
        if block["type"] == "text":
            print(block["text"])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    if len(sys.argv) > 1:
        # If a prompt was passed on the command line, run in one-shot mode
        run_oneshot(" ".join(sys.argv[1:]))
    else:
        # Otherwise start the interactive agent loop
        run_agent()


if __name__ == "__main__":
    main()
