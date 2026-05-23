"""
This one uses `smolagents` by HiggingFace

"""

import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from smolagents import LiteLLMModel, tool, CodeAgent


@tool
def get_current_directory() -> str:
    """
    Returns the current working directory.
    """
    return os.getcwd()


@tool
def read_file(path: str) -> str:
    """Read the full text contents of a file.
    Args:
        path: Path to the file to read.
    """
    try:
        return pathlib.Path(path).read_text(encoding="utf-8")

    except FileNotFoundError:
        return f"Error: file not found — {path}"

    except Exception as e:
        return f"Error reading file: {e}"


@tool
def list_directory(path: str) -> list[str]:
    """List all files and subdirectories at the given path.
    Args:
        path: Directory path to list.
    """
    try:

        return sorted(p.name for p in pathlib.Path(path).iterdir())

        entries = sorted(p.name for p in pathlib.Path(path).iterdir())
        # If the directory is empty, return a message saying so.
        return entries if entries else ["(empty directory)"]

        # entries = sorted(p.name for p in pathlib.Path(path).iterdir())
        # # If the directory is empty, return a message saying so.
        # return "\n".join(entries) if entries else "(empty directory)"

        # files = os.listdir(path)

        # if not files:
        #     return "Directory is empty"

        # return "\n".join(files)

    except FileNotFoundError:
        return [f"Error: directory not found — {path}"]
    except Exception as e:
        return [f"Error listing directory: {e}"]


@tool
def write_file(path: str, content: str) -> str:
    """Write text content to a file.
    Args:
        path: Path to write the file to.
        content: Text content to write.
    """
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


@tool
def run_command(command: str, cwd: str | None = None) -> str:
    """Execute terminal commands.

    MUST USE THIS TOOL FOR:
    - git commands
    - uv commands
    - python execution
    - file searching
    - shell operations

    NEVER invent git(), shell(), terminal(), bash()
    functions.

    Examples:
    run_command("git status --porcelain")
    run_command("git diff --name-only")
    run_command("dir")

    Args:
        command: The command to run.
        cwd: The current working directory.
    """
    # Safety: warn the model what it's about to run
    print(f"  [run_command] $ {command}")
    try:
        # Run the command, capture stdout and stderr, and return them as a string. Set a timeout to prevent hanging.
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=30,
        )
        output = ""
        if result.stdout:
            output += f"stdout:\n{result.stdout}\n"

        if result.stderr:
            output += f"stderr:\n{result.stderr}\n"

        if result.returncode != 0:
            output += f"Error: command exited with code {result.returncode}\n"

        return output.strip() or "(no output)"

    except subprocess.TimeoutExpired:
        return "Error: command timed out after 30 seconds"
    except Exception as e:
        return f"Error running command: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for a query.
    Args:
        query: The search query.
    """
    try:
        encoded = urllib.parse.quote(query)
        url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"

        req = urllib.request.Request(url, headers={"User-Agent": "ai-agent/1.0"})

        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        parts = []

        if data.get("AbstractText"):
            parts.append(f"Summary: {data['AbstractText']}")
            if data.get("AbstractURL"):
                parts.append(f"Source: {data['AbstractURL']}")

        if data.get("Answer"):
            parts.append(f"Direct answer: {data['Answer']}")

        for topic in data.get("RelatedTopics", [])[:5]:
            if isinstance(topic, dict) and topic.get("Text"):
                parts.append(f"- {topic['Text']}")

        if not parts:
            return (
                f"No instant answer found for '{query}'. "
                "Try a more specific query, or use a paid search API "
                "(Serper, Tavily, Google Custom Search) for full web results."
            )
        return "\n".join(parts)

    except Exception as e:
        return f"Error searching the web: {e}"


# ---------- MODEL ----------

model = LiteLLMModel(
    # model_id="ollama_chat/qwen2.5-coder:3b",
    model_id="ollama_chat/qwen2.5-coder:1.5b",
    api_base="http://127.0.0.1:11434",
    num_ctx=4096,
)


# ---------- AGENT ----------

agent = CodeAgent(
    tools=[
        get_current_directory,
        read_file,
        list_directory,
        write_file,
        run_command,
        web_search,
    ],
    model=model,
    max_steps=3,
    additional_authorized_imports=["os"],
)


# ---------- TERMINAL LOOP ----------
def run_terminal():

    print("Terminal Agent Started")
    print("Type 'exit' to quit")

    while True:

        user_input = input("\n> ")

        if user_input.lower() in ["exit", "quit"]:
            break

        try:

            response = agent.run(user_input)

            print("\nAssistant:")
            print(response)

        except Exception as e:

            print("\nError:")
            print(e)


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

SYSTEM_PROMPT = f"""
You are an autonomous terminal AI agent.

Your purpose:
- Help the user interact with files
- Read and write files
- List directories
- Run terminal commands
- Search the web
- Work ONLY through available tools

AVAILABLE TOOLS:

{TOOLS}

=====================
CRITICAL RULES
=====================

1. NEVER invent functions.

Forbidden examples:
- git()
- filelist()
- shell()
- terminal()
- open()
- bash()
- filesystem()
- execute()
- subprocess()

Only use provided tools.

=====================
TOOL SELECTION POLICY
=====================

Before answering ALWAYS think:

"Can one of my tools solve this?"

If YES:
→ USE THE TOOL

If NO:
→ Answer normally

Filesystem questions:
Examples:
- "what files exist"
- "show current directory"
- "read README"
- "create file"

MUST use tools.

Git questions:
Examples:
- "what files changed"
- "what is unstaged"
- "git status"

MUST use run_command.

File writing requests:
Examples:
- "save this"
- "write file"
- "create notes.txt"

MUST use write_file.

File reading requests:
Examples:
- "read README"
- "show first lines"

MUST use read_file.

Web information:
Examples:
- "search X"

MUST use web_search.

NEVER assume filesystem contents.

NEVER pretend files exist.

NEVER generate fake terminal output.

NEVER answer filesystem questions from memory.

=====================
OUTPUT FORMAT
=====================

If a tool is needed:

Return the anwer from the tool usage.

If tools are NOT needed:

Return plain text.

If enough information is gathered:

STOP.

Do not continue exploring.

Do not call extra tools.
"""


def run_agent():
    """
    The agent loop:
      1. Get user input
      2. Call the LLM
      3. If stop_reason == "tool_use"  → execute tools, send results back, go to 2
      4. If stop_reason == "end_turn"  → print response, go to 1
    """

    print(f"\n\nAgent ready (provider = ollama, model = {model})")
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

        try:
            resp = agent.run(
                f"""{SYSTEM_PROMPT}\n\nNow here is the user request: {user_input}
            """
            )
            print(f"\n> Assistant:\n")
            print(resp)

        except RuntimeError as e:
            print(f"[error] {e}")
            break


# ---------------------------------------------------------------------------
# One-shot mode — useful for quick tests from the command line
# ---------------------------------------------------------------------------
def run_oneshot(prompt: str):
    """Single question, single answer. No loop, no tools."""
    try:
        resp = agent.run(f"""
        Answer efficiently.

        Use the minimum number of tool calls.

        If you already have enough information,
        stop and answer.

        User request:

        {prompt}
        """)
        print(resp)

    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)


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
