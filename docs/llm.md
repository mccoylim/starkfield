# starkfield with a language model

## The command line first

An assistant that can run commands (a coding agent, a notebook, a terminal) needs nothing more than
the package. Tell it to read `starkfield guide`. Every result has `--json`, and
`starkfield schema` describes the files. This is the faster and more complete way.

## The connector, for a chat app that cannot run commands

```sh
pip install "starkfield[mcp]"       # Python 3.11 or newer
```

The app starts the server itself. In its settings (here the form of Claude Desktop):

```json
{
  "mcpServers": {
    "starkfield": {
      "command": "starkfield",
      "args": ["mcp", "/home/you/crystal-data"]
    }
  }
}
```

Give the full path of the `starkfield` program if the app does not find it; on Windows write each
backslash of a path twice. Add `"--write"` to `args` to let it save files. It is an MCP server on
standard input and output with four tools: `guide`, `schema`, `files` and `run`, which runs one
command with `--json` and returns its document.

## What it reads and writes

- It reads files below the folder that you name, so choose one that holds only what the model may
  see. It also reads Python, the installed packages and the `.json` files of your folder of recipes
  (`starkfield guide files`).
- It writes only with `--write`, and only below that folder. An existing file needs `--overwrite`.
  The folder of recipes and what has a name that begins with a dot are never written. Only the font
  cache of matplotlib is made or updated outside, when a `report` needs it.
- Paths that lead out of the folder, also through a symbolic link, are refused. An error can still
  show that a file outside exists or how large it is, never what it holds.
- It opens no network connection and starts no program of yours.

This guards against wrong or misled arguments, not against hostile code in the process.

## Limits

One run at a time, each in a process of its own. `fit` and `report` without `--max-seconds` search
for at most 50 s, and `--workers` is refused. A run is stopped after one hour at the latest, and
earlier where it has a shorter limit; the answer says so. An answer above 1 MB is not sent. Memory
is not limited. A run that is ended while it writes can leave a folder `.tmp-*`. Add-ons installed
in editable mode are not loaded.
