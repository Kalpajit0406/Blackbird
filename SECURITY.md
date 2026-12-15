# Security Policy

## Supported Versions

Project Blackbird is currently in active `0.1.x` development on the `main` branch. Security fixes are applied to `main`.

| Version / Branch | Supported |
|---|---|
| `main` (`0.1.x`) | Yes |
| Older snapshots | No |

## Security Scope

In addition to general memory and parser safety, security-sensitive surfaces in Project Blackbird include:

- **Extension & Scripting Sandboxes** (`blackbird-ext-host`, `blackbird-ext-abi`, `blackbird-script`): sealed-target protections, Rune/Wasm instruction & memory budgets, and native/process capability enforcement.
- **MCP Server & Daemon Boundaries** (`blackbird-mcp`, `blackbird-daemon`): project-root path scoping (preventing `..` traversal) and job queue input validation.
- **CAD / Mesh / STEP Parsers** (`blackbird-cad`, `blackbird-core`): untrusted STL, PLY, OBJ, 3MF, STEP, `.msh`, and scene JSON inputs.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Report vulnerabilities privately using GitHub Security Advisories:

- `https://github.com/Kalpajit0406/Blackbird/security/advisories/new`

When reporting, please include:

1. A clear description of the vulnerability and affected crate(s) or binary (`blackbird`, `blackbird-mcp`, `blackbird-d`, `blackbird-ui`).
2. Step-by-step reproduction instructions, a minimal proof-of-concept scene/script/file, and the commit hash.
3. Potential impact (e.g., sandbox escape, path traversal, panic/DoS on malformed input).

## Disclosure & Response Process

- **Acknowledgment**: The maintainer (**Kalpajit Bepary**) will aim to acknowledge receipt within **72 hours**.
- **Assessment & Fix**: We will investigate, validate the issue, and prepare a fix on a private branch/advisory before public disclosure.
- **Credit**: Reporters who wish to be credited will be acknowledged in the advisory and release notes after the fix lands.
