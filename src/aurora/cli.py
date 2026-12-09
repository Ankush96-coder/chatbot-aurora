"""Command-line interface: ``aurora serve | check | init-db | chat``."""

from __future__ import annotations

import asyncio
import sys

import typer
from rich.console import Console
from rich.table import Table

from aurora import __version__
from aurora.config import get_settings

app = typer.Typer(help="Aurora chatbot (Claude Fable 5.1).", no_args_is_help=True, add_completion=False)
console = Console()


@app.command()
def serve(
    host: str = typer.Option(None, help="Bind host (default AURORA_HOST)."),
    port: int = typer.Option(None, help="Bind port (default AURORA_PORT)."),
    reload: bool = typer.Option(False, help="Auto-reload on code changes (development only)."),
    workers: int = typer.Option(1, help="Worker processes. Keep 1: rate limits and stream locks are in-process."),
) -> None:
    """Run the HTTP server (API + web UI)."""
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "aurora.api.app:create_app", factory=True, host=host or s.host, port=port or s.port,
        reload=reload, workers=workers, proxy_headers=s.trust_proxy_headers, log_config=None,
    )


@app.command()
def check() -> None:
    """Validate configuration, persona, knowledge base and database."""
    from aurora.db import Store
    from aurora.persona import load_persona
    from aurora.tools import KnowledgeBase

    s = get_settings()
    t = Table(title=f"Aurora {__version__} configuration check")
    t.add_column("Item")
    t.add_column("Status")
    ok = True
    t.add_row("Model", s.model)
    t.add_row("Backend", s.llm_backend)
    t.add_row("Effort", s.effort)
    t.add_row("API key", "[green]configured[/]" if s.llm_configured else f"[red]missing {s.missing_key_name}[/]")
    ok &= s.llm_configured
    try:
        p = load_persona(s.persona_path)
        t.add_row("Persona", f"[green]{p.name}[/] ({s.persona_path.name}, v{p.version})")
    except Exception as exc:
        ok = False
        t.add_row("Persona", f"[red]{exc}[/]")
    try:
        kb = KnowledgeBase.from_file(s.knowledge_base_path)
        t.add_row("Knowledge base", f"[green]{len(kb.entries)} articles[/]")
    except Exception as exc:
        ok = False
        t.add_row("Knowledge base", f"[red]{exc}[/]")
    try:
        st = Store(s.database_path)
        st.ping()
        st.close()
        t.add_row("Database", f"[green]ok[/] ({s.database_path})")
    except Exception as exc:
        ok = False
        t.add_row("Database", f"[red]{exc}[/]")
    t.add_row("Fallbacks", f"{s.enable_fallbacks} ({s.fallback_beta})")
    t.add_row("API auth", "enabled" if s.api_key_list else "disabled")
    console.print(t)
    raise typer.Exit(0 if ok else 1)


@app.command("init-db")
def init_db() -> None:
    """Create the SQLite schema (idempotent)."""
    from aurora.db import Store

    s = get_settings()
    Store(s.database_path).close()
    console.print(f"[green]Database ready:[/] {s.database_path}")


@app.command()
def chat(owner: str = typer.Option("cli-user-0001", help="Owner id used to store the conversation.")) -> None:
    """Interactive terminal chat using the same engine as the web app."""
    asyncio.run(_chat(owner))


async def _chat(owner: str) -> None:
    from aurora.db import Store
    from aurora.engine import ChatEngine
    from aurora.llm import make_client
    from aurora.metrics import Metrics
    from aurora.persona import load_persona
    from aurora.tools import KnowledgeBase, ToolRegistry

    s = get_settings()
    persona = load_persona(s.persona_path)
    store = Store(s.database_path)
    tools = ToolRegistry(KnowledgeBase.from_file(s.knowledge_base_path)) if s.enable_tools else None
    engine = ChatEngine(s, store, make_client(s), tools, Metrics())
    conv = store.create_conversation(owner, persona.build_system_prompt(tools is not None), persona.version)
    console.print(f"[bold magenta]{persona.name}[/] ({s.model}) - type 'exit' to quit.\n")
    console.print(persona.greeting)
    while True:
        try:
            text = console.input("[bold cyan]you> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        sys.stdout.write(f"{persona.name.lower()}> ")
        async for name, data in engine.stream_reply(conv, text[: s.max_input_chars]):
            if name == "delta":
                sys.stdout.write(data["text"])
                sys.stdout.flush()
            elif name == "tool" and data["status"] == "running":
                console.print(f"\n[dim]  (using {data['name']})[/]")
            elif name in {"error", "refusal", "notice"}:
                console.print(f"\n[yellow]{data.get('message')}[/]")
            elif name == "done":
                u = data["usage"]
                console.print(f"\n[dim]  tokens in={u.get('input_tokens')} out={u.get('output_tokens')} "
                              f"cache_read={u.get('cache_read_input_tokens')}[/]\n")
    store.close()


if __name__ == "__main__":  # pragma: no cover
    app()
