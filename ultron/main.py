"""Ultron CLI — Main entry point."""

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from pathlib import Path
from typing import Optional
import logging

app = typer.Typer(
    name="ultron",
    help="Ultron — AI Knowledge Agent. Ingest documents, ask questions, automate your desktop.",
    rich_markup_mode="rich",
)
console = Console()

# ── Sub-commands for tools ─────────────────────────────────────────
tools_app = typer.Typer(help="Desktop automation tools (keyboard, mouse, screen, etc.)")
app.add_typer(tools_app, name="tools")


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ═══════════════════════════════════════════════════════════════════
#  INGESTION COMMANDS
# ═══════════════════════════════════════════════════════════════════


@app.command()
def ingest(
    source: str = typer.Argument(..., help="File path, folder path, or URL to ingest"),
    collection: str = typer.Option("default", "--collection", "-c", help="Collection name"),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Recursively ingest a folder"),
    url_list: Optional[str] = typer.Option(None, "--url-list", help="File with one URL per line"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Ingest a file, folder, or URL into Ultron's knowledge base."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()

    from ultron.pipeline import IngestPipeline

    pipeline = IngestPipeline()

    if url_list:
        url_file = Path(url_list)
        if not url_file.exists():
            console.print(f"[red]Error:[/red] URL list file not found: {url_list}")
            raise typer.Exit(1)
        urls = [line.strip() for line in url_file.read_text().splitlines() if line.strip()]
        console.print(f"[cyan]Ingesting {len(urls)} URLs...[/cyan]")
        for url in urls:
            with console.status(f"Processing {url}..."):
                try:
                    result = pipeline.ingest(url, collection=collection)
                    console.print(f"  [green]✓[/green] {url} — {result.get('chunks', 0)} chunks")
                except Exception as e:
                    console.print(f"  [red]✗[/red] {url} — {e}")
        return

    source_path = Path(source)
    if source_path.is_dir():
        console.print(f"[cyan]Ingesting directory:[/cyan] {source}")
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
            task = progress.add_task("Processing files...", total=None)
            result = pipeline.ingest_directory(str(source_path), collection=collection, recursive=recursive)
            progress.update(task, completed=True)
        console.print(f"[green]Done![/green] Ingested {result.get('files', 0)} files, {result.get('total_chunks', 0)} chunks total.")
    else:
        console.print(f"[cyan]Ingesting:[/cyan] {source}")
        with console.status("Processing..."):
            result = pipeline.ingest(source, collection=collection)
        console.print(f"[green]Done![/green] {result.get('chunks', 0)} chunks stored in collection '{collection}'.")


@app.command()
def reingest(
    source: str = typer.Argument(..., help="File path or URL to re-ingest"),
    collection: str = typer.Option("default", "--collection", "-c"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Clear old data and re-ingest a source."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.pipeline import IngestPipeline

    pipeline = IngestPipeline()
    console.print(f"[yellow]Re-ingesting:[/yellow] {source}")
    with console.status("Processing..."):
        result = pipeline.reingest(source, collection=collection)
    console.print(f"[green]Done![/green] {result.get('chunks', 0)} chunks stored.")


# ═══════════════════════════════════════════════════════════════════
#  QUERY COMMANDS
# ═══════════════════════════════════════════════════════════════════


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask Ultron"),
    collection: str = typer.Option("default", "--collection", "-c"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of relevant chunks to retrieve"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Ask Ultron a question about your ingested knowledge."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.pipeline import QueryPipeline

    pipeline = QueryPipeline()

    with console.status("Thinking..."):
        result = pipeline.ask(question, collection=collection, top_k=top_k)

    console.print()
    console.print(Panel(result["answer"], title="[bold cyan]Ultron[/bold cyan]", border_style="cyan"))

    if result.get("sources"):
        console.print("\n[dim]Sources:[/dim]")
        for src in result["sources"]:
            page_info = f", page {src['page']}" if src.get("page") else ""
            console.print(f"  • {src['source']}{page_info} (relevance: {src['score']:.2f})")


@app.command()
def chat(
    collection: str = typer.Option("default", "--collection", "-c"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Start an interactive chat session with Ultron."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.pipeline import QueryPipeline

    pipeline = QueryPipeline()

    console.print(Panel(
        "[bold]Welcome to Ultron Chat[/bold]\nAsk questions about your ingested documents.\nType [cyan]exit[/cyan] or [cyan]quit[/cyan] to leave.",
        border_style="cyan",
    ))

    while True:
        try:
            question = console.input("\n[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("Thinking..."):
            result = pipeline.ask(question, collection=collection, top_k=top_k)

        console.print(f"\n[bold cyan]Ultron:[/bold cyan] {result['answer']}")

        if result.get("sources"):
            console.print("[dim]Sources:[/dim]", end=" ")
            src_parts = []
            for src in result["sources"]:
                page_info = f" p.{src['page']}" if src.get("page") else ""
                src_parts.append(f"{src['source']}{page_info}")
            console.print("[dim]" + " | ".join(src_parts) + "[/dim]")


# ═══════════════════════════════════════════════════════════════════
#  COLLECTION MANAGEMENT
# ═══════════════════════════════════════════════════════════════════


@app.command()
def collections(verbose: bool = typer.Option(False, "--verbose", "-v")):
    """List all ingested collections."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.vectorstore import ChromaVectorStore
    from ultron.embeddings import LocalEmbedder

    store = ChromaVectorStore(embedder=LocalEmbedder())
    cols = store.list_collections()

    if not cols:
        console.print("[yellow]No collections found.[/yellow] Use [cyan]ultron ingest[/cyan] to add documents.")
        return

    table = Table(title="Collections")
    table.add_column("Name", style="cyan")
    table.add_column("Documents", justify="right")
    for name in cols:
        stats = store.collection_stats(name)
        table.add_row(name, str(stats.get("count", "?")))

    console.print(table)


@app.command()
def stats(
    collection: str = typer.Option("default", "--collection", "-c"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Show stats for a collection."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.vectorstore import ChromaVectorStore
    from ultron.embeddings import LocalEmbedder

    store = ChromaVectorStore(embedder=LocalEmbedder())
    info = store.collection_stats(collection)

    table = Table(title=f"Stats: {collection}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    for k, v in info.items():
        table.add_row(str(k), str(v))

    console.print(table)


@app.command()
def delete(
    collection: str = typer.Option(..., "--collection", "-c", help="Collection to delete"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Delete a collection and all its data."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.vectorstore import ChromaVectorStore
    from ultron.embeddings import LocalEmbedder

    if not confirm:
        typer.confirm(f"Delete collection '{collection}' and all its data?", abort=True)

    store = ChromaVectorStore(embedder=LocalEmbedder())
    store.delete_collection(collection)
    console.print(f"[green]Deleted collection:[/green] {collection}")


# ═══════════════════════════════════════════════════════════════════
#  TOOLS COMMANDS (Desktop Automation)
# ═══════════════════════════════════════════════════════════════════


@tools_app.command("list")
def tools_list():
    """List all available desktop automation tools."""
    from ultron.tools import list_tools

    tools = list_tools()
    table = Table(title="Available Tools")
    table.add_column("Tool", style="cyan")
    table.add_column("Description")
    table.add_column("Capabilities", style="dim")
    for tool in tools:
        caps = ", ".join(tool["capabilities"][:4])
        if len(tool["capabilities"]) > 4:
            caps += f" (+{len(tool['capabilities']) - 4} more)"
        table.add_row(tool["name"], tool["description"], caps)

    console.print(table)


@tools_app.command("run")
def tools_run(
    tool_name: str = typer.Argument(..., help="Tool name (keyboard, mouse, screen, ocr, window, clipboard)"),
    action: str = typer.Argument(..., help="Action to perform"),
    args: Optional[list[str]] = typer.Argument(None, help="Additional arguments as key=value pairs"),
):
    """Run a desktop automation tool."""
    from ultron.tools import execute_tool

    kwargs = {"action": action}
    if args:
        for arg in args:
            if "=" in arg:
                key, value = arg.split("=", 1)
                # Try to parse as int/float/bool
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        if value.lower() in ("true", "false"):
                            value = value.lower() == "true"
                kwargs[key] = value

    result = execute_tool(tool_name, **kwargs)
    if result.success:
        console.print(f"[green]✓[/green] {result.output}")
    else:
        console.print(f"[red]✗[/red] {result.error}")


@tools_app.command("screenshot")
def tools_screenshot(
    save_path: Optional[str] = typer.Option(None, "--output", "-o", help="Save path"),
    region: Optional[str] = typer.Option(None, "--region", help="x,y,w,h"),
):
    """Take a screenshot."""
    from ultron.tools import execute_tool

    kwargs = {"action": "screenshot"}
    if save_path:
        kwargs["save_path"] = save_path
    if region:
        parts = [int(x) for x in region.split(",")]
        kwargs["region"] = tuple(parts)

    result = execute_tool("screen", **kwargs)
    if result.success:
        console.print(f"[green]Screenshot saved:[/green] {result.output}")
    else:
        console.print(f"[red]Error:[/red] {result.error}")


@tools_app.command("type")
def tools_type(text: str = typer.Argument(..., help="Text to type")):
    """Type text using the keyboard."""
    from ultron.tools import execute_tool

    result = execute_tool("keyboard", action="type_text", text=text)
    if result.success:
        console.print(f"[green]✓[/green] Typed text successfully")
    else:
        console.print(f"[red]✗[/red] {result.error}")


@tools_app.command("click")
def tools_click(
    x: int = typer.Argument(..., help="X coordinate"),
    y: int = typer.Argument(..., help="Y coordinate"),
    button: str = typer.Option("left", "--button", "-b"),
):
    """Click at a screen position."""
    from ultron.tools import execute_tool

    result = execute_tool("mouse", action="click", x=x, y=y, button=button)
    if result.success:
        console.print(f"[green]✓[/green] Clicked at ({x}, {y})")
    else:
        console.print(f"[red]✗[/red] {result.error}")


@tools_app.command("read-screen")
def tools_read_screen(
    region: Optional[str] = typer.Option(None, "--region", help="x,y,w,h"),
):
    """Read text from the screen using OCR."""
    from ultron.tools import execute_tool

    kwargs = {"action": "read_screen"}
    if region:
        parts = [int(x) for x in region.split(",")]
        kwargs["region"] = tuple(parts)

    result = execute_tool("ocr", **kwargs)
    if result.success:
        console.print(Panel(result.output, title="Screen Text", border_style="cyan"))
    else:
        console.print(f"[red]Error:[/red] {result.error}")


@tools_app.command("windows")
def tools_windows():
    """List all open windows."""
    from ultron.tools import execute_tool

    result = execute_tool("window", action="list_windows")
    if result.success and result.output:
        table = Table(title="Open Windows")
        table.add_column("Title", style="cyan")
        table.add_column("Position")
        table.add_column("Size")
        for win in result.output:
            table.add_row(
                win.get("title", "?"),
                f"({win.get('x', '?')}, {win.get('y', '?')})",
                f"{win.get('width', '?')}x{win.get('height', '?')}",
            )
        console.print(table)
    else:
        console.print(f"[red]Error:[/red] {result.error if result.error else 'No windows found'}")


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════


def run():
    app()


if __name__ == "__main__":
    run()
