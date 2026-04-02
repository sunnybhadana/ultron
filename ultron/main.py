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

# ── Sub-commands ───────────────────────────────────────────────────
tools_app = typer.Typer(help="Desktop automation tools (keyboard, mouse, screen, etc.)")
app.add_typer(tools_app, name="tools")

feedback_app = typer.Typer(help="Provide feedback to help Ultron learn and improve")
app.add_typer(feedback_app, name="feedback")

memory_app = typer.Typer(help="Manage Ultron's memory and learned patterns")
app.add_typer(memory_app, name="memory")

agent_app = typer.Typer(help="Vision Agent — autonomous desktop automation with skill memory")
app.add_typer(agent_app, name="agent")

agent_skills_app = typer.Typer(help="Manage learned skills in the skill library")
agent_app.add_typer(agent_skills_app, name="skills")


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ═══════════════════════════════════════════════════════════════════
#  CALIBRATE — Screen coordinate calibration
# ═══════════════════════════════════════════════════════════════════


@app.command()
def calibrate(
    show: bool = typer.Option(False, "--show", help="Print the current calibration and exit"),
    reset: bool = typer.Option(False, "--reset", help="Delete existing calibration"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Calibrate screen coordinates so Ultron clicks in exactly the right place.

    Opens a full-screen overlay with 3 crosshair targets.
    Click the centre of each crosshair when prompted.
    The calibration is saved and reused automatically by 'ultron run'.

    Run this once after setup, or any time clicks seem slightly off.
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig, DATA_DIR
    from pathlib import Path
    import json

    UltronConfig.ensure_dirs()
    cal_path = Path(DATA_DIR) / "screen_calibration.json"

    # ── --show: print current calibration ─────────────────────────
    if show:
        if not cal_path.exists():
            console.print("[yellow]No calibration saved yet.[/yellow] Run [bold]ultron calibrate[/bold] to create one.")
            return
        cal = json.loads(cal_path.read_text())
        from rich.table import Table
        ver = cal.get("version", 1)
        t = Table(title=f"Current Screen Calibration (v{ver})", border_style="cyan")
        t.add_column("Property", style="bold")
        t.add_column("Value")
        t.add_row("Version",            f"{ver}")
        t.add_row("Logical resolution", f"{cal['logical_width']} × {cal['logical_height']}")
        if ver >= 2:
            nodes = cal.get("grid", [])
            t.add_row("Grid",          f"{cal.get('grid_cols',3)} × {cal.get('grid_rows',3)}  ({len(nodes)} nodes)")
            t.add_row("Click MAE X",   f"{cal.get('click_consistency_mae_x','?')} px")
            t.add_row("Click MAE Y",   f"{cal.get('click_consistency_mae_y','?')} px")
        else:
            t.add_row("Scale X",       f"{cal.get('scale_x',1.0):.6f}")
            t.add_row("Scale Y",       f"{cal.get('scale_y',1.0):.6f}")
            t.add_row("Offset X",      f"{cal.get('offset_x',0.0):.2f} px")
            t.add_row("Offset Y",      f"{cal.get('offset_y',0.0):.2f} px")
            t.add_row("Error X (MAE)", f"{cal.get('mae_x','?')} px")
            t.add_row("Error Y (MAE)", f"{cal.get('mae_y','?')} px")
        t.add_row("Calibrated at", cal.get("calibrated_at", "unknown"))
        console.print(t)
        return

    # ── --reset: delete calibration ────────────────────────────────
    if reset:
        if cal_path.exists():
            cal_path.unlink()
            console.print("[green]✓[/green] Calibration deleted. Ultron will use raw coordinates.")
        else:
            console.print("[dim]No calibration file to delete.[/dim]")
        return

    # ── Check tkinter ──────────────────────────────────────────────
    try:
        import tkinter as _tk_test
        _r = _tk_test.Tk(); _r.withdraw(); _r.destroy()
    except ModuleNotFoundError:
        console.print(
            "[red]tkinter not available.[/red]\n"
            "Fix: [bold]brew install python-tk@3.12[/bold] (replace 3.12 with your Python version)"
        )
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]tkinter error:[/red] {e}")
        raise typer.Exit(1)

    # ── Run calibration window ─────────────────────────────────────
    console.print(Panel(
        "A full-screen calibration overlay will open.\n\n"
        "[bold cyan]Instructions:[/bold cyan]\n"
        "  • There are [bold]9 crosshair targets[/bold] in a 3 × 3 grid\n"
        "  • Click each [bold green]green crosshair[/bold green] centre [bold]3 times[/bold] in a row\n"
        "    (the 3 clicks are averaged — reduces jitter)\n"
        "  • Try to click the tiny 2-pixel dot at the exact centre\n"
        "  • [yellow]Yellow dots[/yellow] show where your clicks landed\n"
        "  • The window closes automatically after all 27 clicks\n\n"
        "[dim]Press Esc at any time to cancel.[/dim]",
        title="[bold]Ultron Screen Calibration v2 — 9-point grid[/bold]",
        border_style="cyan",
    ))
    console.print("[dim]Starting in 2 seconds — switch to your main display...[/dim]")

    import time; time.sleep(2)

    from ultron.ui.calibration import run_calibration
    cal = run_calibration()   # blocks on main thread — tkinter requirement

    if cal is None:
        console.print("[yellow]Calibration cancelled.[/yellow]")
        raise typer.Exit(0)

    # ── Print results ──────────────────────────────────────────────
    ver = cal.get("version", 1)
    if ver >= 2:
        mae_x = cal.get("click_consistency_mae_x", 0)
        mae_y = cal.get("click_consistency_mae_y", 0)
        nodes = len(cal.get("grid", []))
        quality = "✓ Excellent" if max(mae_x, mae_y) < 3 else \
                  "~ Good"      if max(mae_x, mae_y) < 8 else \
                  "⚠ Inconsistent clicks — try again more carefully"
        detail = (
            f"Grid:   {cal.get('grid_cols',3)} × {cal.get('grid_rows',3)}  ({nodes} nodes)\n"
            f"Method: Bilinear interpolation per cell\n"
            f"Click consistency MAE:  X={mae_x}px  Y={mae_y}px  →  {quality}\n\n"
            f"[dim]Saved to: {cal_path}[/dim]"
        )
    else:
        mae_x = cal.get("mae_x", 0)
        mae_y = cal.get("mae_y", 0)
        quality = "✓ Excellent" if max(mae_x, mae_y) < 3 else \
                  "~ Good"      if max(mae_x, mae_y) < 8 else \
                  "⚠ Fair — try again for better accuracy"
        detail = (
            f"Scale:  X={cal['scale_x']:.4f}  Y={cal['scale_y']:.4f}\n"
            f"Offset: X={cal['offset_x']:.1f}px  Y={cal['offset_y']:.1f}px\n"
            f"Error:  X={mae_x}px  Y={mae_y}px  →  {quality}\n\n"
            f"[dim]Saved to: {cal_path}[/dim]"
        )

    console.print(Panel(
        detail,
        title="[bold green]✓ Calibration Saved[/bold green]",
        border_style="green",
    ))
    console.print("[dim]All future 'ultron run' commands will use this calibration.[/dim]")


# ═══════════════════════════════════════════════════════════════════
#  UI — Native desktop dashboard
# ═══════════════════════════════════════════════════════════════════


@app.command()
def ui():
    """Open the Ultron native desktop dashboard (PyQt6).

    Shows skills, health checks, permissions, voice controls, and settings
    in a dark-themed native window. Requires PyQt6:

      pip install PyQt6\n

    Examples:\n
      ultron ui\n
    """
    try:
        from ultron.ui.dashboard import launch
        launch()
    except ImportError:
        console.print(
            "[red]PyQt6 not installed.[/red]\n"
            "Run: [bold cyan]pip install PyQt6[/bold cyan]"
        )
        raise typer.Exit(1)


# ═══════════════════════════════════════════════════════════════════
#  VOICE — Voice agent (CLI mode, no UI)
# ═══════════════════════════════════════════════════════════════════


@app.command()
def voice(
    language: Optional[str] = typer.Option(
        None, "--lang", "-l",
        help="Force response language: 'hi' (Hindi) | 'en' (English) | None = auto (Hinglish)"
    ),
    wake_word: str = typer.Option(
        "ultron", "--wake", "-w",
        help="Wake word to listen for (default: 'ultron')"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Start Ultron's voice agent in the terminal.

    Listens for the wake word, transcribes your command via Whisper (offline),
    processes it through the agent pipeline, and speaks the response back using
    the OS built-in voices (Hindi / English / Hinglish auto-switch).

    Requires:
      pip install faster-whisper sounddevice pyttsx3\n

    Examples:\n
      ultron voice                    # auto-detect language\n
      ultron voice --lang hi          # Hindi responses\n
      ultron voice --lang en          # English responses\n
      ultron voice --wake "jarvis"    # custom wake word\n
    """
    setup_logging(verbose)

    # Dependency check before starting
    missing = []
    for pkg, imp in [("faster-whisper", "faster_whisper"), ("sounddevice", "sounddevice"), ("pyttsx3", "pyttsx3")]:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)

    if missing:
        console.print(
            f"[red]Missing packages:[/red] {', '.join(missing)}\n"
            f"Run: [bold cyan]pip install {' '.join(missing)}[/bold cyan]"
        )
        raise typer.Exit(1)

    from ultron.voice.voice_agent import VoiceAgent

    console.print(Panel(
        f"[bold cyan]Ultron Voice Agent[/bold cyan]\n\n"
        f"  Wake word : [bold]{wake_word}[/bold]\n"
        f"  Language  : [bold]{language or 'auto (Hindi + English)'}[/bold]\n"
        f"  Shortcut  : [bold]{'Cmd' if __import__('platform').system() == 'Darwin' else 'Ctrl'}+Shift+U[/bold]\n\n"
        f"[dim]Say '{wake_word}' or press the shortcut to activate.[/dim]\n"
        f"[dim]Press Ctrl+C to quit.[/dim]",
        title="🎤 Voice Mode",
        border_style="cyan",
    ))

    agent = VoiceAgent(language=language, wake_word=wake_word)
    try:
        agent.start(block=True)
    except KeyboardInterrupt:
        agent.stop()
        console.print("\n[dim]Voice agent stopped.[/dim]")


# ═══════════════════════════════════════════════════════════════════
#  DOCTOR — System health check
# ═══════════════════════════════════════════════════════════════════


@app.command()
def doctor(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detail for every check"),
    fix: bool = typer.Option(False, "--fix", help="Auto-open System Settings panels for permission issues"),
):
    """Check that Ultron's dependencies, permissions, and configuration are all healthy.

    Verifies Python version, required packages, macOS permissions (Accessibility,
    Screen Recording), API keys, ChromaDB, the embedder, and the skill library.

    Examples:\n
      ultron doctor\n
      ultron doctor --verbose\n
      ultron doctor --fix        # opens relevant System Settings panels automatically\n
    """
    from ultron.doctor import run_doctor
    import sys
    report = run_doctor(verbose=verbose, fix=fix)
    raise typer.Exit(0 if report.passed else 1)


# ═══════════════════════════════════════════════════════════════════
#  RUN — Orchestrator entry point (natural language → tool dispatch)
# ═══════════════════════════════════════════════════════════════════


@app.command()
def run(
    goal: str = typer.Argument(..., help="Natural language goal for Ultron to accomplish"),
    max_steps: int = typer.Option(30, "--max-steps", "-m", help="Maximum tool calls before stopping"),
    no_overlay: bool = typer.Option(False, "--no-overlay", help="Disable the floating progress overlay"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Give Ultron a goal and let it figure out everything — desktop, knowledge, files.

    A floating HUD overlay shows live progress while Ultron works.
    Use --no-overlay to disable it and show progress only in the terminal.

    Examples:\n
      ultron run "search for python tutorials on google"\n
      ultron run "open finder and create a folder called Projects"\n
      ultron run "what does my ingested PHP PDF say about loops?"\n
      ultron run "ingest https://docs.python.org/3/ then answer: what is a generator"
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()

    import os
    os.environ.setdefault("ORCHESTRATOR_MAX_STEPS", str(max_steps))

    from ultron.pipeline.orchestrator import Orchestrator

    console.print(Panel(
        f"[bold cyan]Goal:[/bold cyan] {goal}\n"
        f"[dim]Max steps: {max_steps} | Press Ctrl+C to abort[/dim]",
        title="[bold]Ultron Orchestrator[/bold]",
        border_style="cyan",
    ))

    # ── Decide whether to use the overlay ─────────────────────────
    use_overlay = not no_overlay
    if use_overlay:
        try:
            import tkinter as _tk_test
            _root = _tk_test.Tk()
            _root.withdraw()   # hide test window immediately
            _root.destroy()
        except ModuleNotFoundError:
            use_overlay = False
            console.print(
                "[yellow]Overlay disabled:[/yellow] tkinter is not installed.\n"
                "[dim]On macOS with Homebrew Python, fix with:[/dim]\n"
                "[bold]  brew install python-tk@3.12[/bold]\n"
                "[dim](replace 3.12 with your Python version: python3 --version)[/dim]"
            )
        except Exception as err:
            use_overlay = False
            console.print(f"[yellow]Overlay disabled:[/yellow] {err}\n[dim]Using terminal output.[/dim]")

    # ── Terminal on_step callback (always active) ──────────────────
    step_count = 0

    def _terminal_step(step: dict):
        nonlocal step_count
        step_count += 1
        tool = step["tool"]
        inp  = step.get("input", {})
        out  = step.get("output") or step.get("error") or ""

        if tool == "screenshot":
            inp_str = ""
        elif isinstance(inp, dict):
            inp_str = ", ".join(f"{k}={v}" for k, v in inp.items())[:55]
        else:
            inp_str = str(inp)[:55]

        out_str = str(out)[:75].replace("\n", " ") if out else ""
        color   = "red" if step.get("error") else "green"
        console.print(
            f"  [{color}]Step {step_count:>2}[/{color}] "
            f"[bold]{tool}[/bold]"
            + (f"({inp_str})" if inp_str else "")
            + (f" → {out_str}" if out_str and tool != "screenshot" else "")
        )

    try:
        if use_overlay:
            from ultron.ui.overlay import ProgressOverlay

            overlay = ProgressOverlay(goal=goal, max_steps=max_steps)

            def _run_with_overlay():
                def _combined_step(step):
                    _terminal_step(step)
                    overlay.push_step(step)

                orchestrator = Orchestrator()
                return orchestrator.run(goal, on_step=_combined_step)

            # tkinter on main thread, orchestrator in background thread
            overlay.run_blocking(_run_with_overlay)
            result = overlay.get_result()

        else:
            orchestrator = Orchestrator()
            result = orchestrator.run(goal, on_step=_terminal_step)

        # ── Final summary ──────────────────────────────────────────
        console.print()
        if result.success:
            console.print(Panel(
                result.summary,
                title="[bold green]✓ Done[/bold green]",
                border_style="green",
            ))
        else:
            console.print(Panel(
                f"{result.summary}\n[dim]Error: {result.error}[/dim]",
                title="[bold red]✗ Incomplete[/bold red]",
                border_style="red",
            ))
        console.print(f"[dim]Completed in {result.iterations} step(s).[/dim]")

        # ── Persist last run for supervised feedback ───────────────
        # This lets `ultron feedback teach` know which goal to annotate.
        _store_last_run(goal, result.summary, result.success)
        if result.success:
            console.print(
                "[dim]Tip: run [bold]ultron feedback teach[/bold] to "
                "correct any mistakes and help Ultron learn.[/dim]"
            )

    except KeyboardInterrupt:
        console.print("\n[yellow]Aborted.[/yellow]")
        raise typer.Exit(0)
    except Exception as e:
        console.print(f"\n[red]Orchestrator error:[/red] {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        raise typer.Exit(1)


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
                    console.print(f"  [green]✓[/green] {url} — {result.get('num_chunks', 0)} chunks")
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
        console.print(f"[green]Done![/green] Ingested {result.get('files_processed', 0)} files, {result.get('total_chunks', 0)} chunks total.")
    else:
        console.print(f"[cyan]Ingesting:[/cyan] {source}")
        with console.status("Processing..."):
            result = pipeline.ingest(source, collection=collection)
        if result.get("status") == "error":
            console.print(f"[red]Error:[/red] {result.get('error', 'Unknown error')}")
        else:
            console.print(f"[green]Done![/green] {result.get('num_chunks', 0)} chunks stored in collection '{collection}'.")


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
    if result.get("status") == "error":
        console.print(f"[red]Error:[/red] {result.get('error', 'Unknown error')}")
    else:
        console.print(f"[green]Done![/green] {result.get('num_chunks', 0)} chunks stored.")


# ═══════════════════════════════════════════════════════════════════
#  QUERY COMMANDS
# ═══════════════════════════════════════════════════════════════════


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask Ultron"),
    collection: str = typer.Option("default", "--collection", "-c"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of relevant chunks to retrieve"),
    simple: bool = typer.Option(False, "--simple", "-s", help="Use simple RAG (no agent loop)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Ask Ultron a question about your ingested knowledge."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()

    if simple or not UltronConfig.AGENT_ENABLED:
        # Simple RAG path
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
    else:
        # Agent pipeline path (intelligent, with memory)
        from ultron.pipeline import AgentPipeline
        agent = AgentPipeline()
        with console.status("[cyan]Thinking (agent mode)...[/cyan]"):
            result = agent.ask(question, collection=collection, top_k=top_k)

        # Store the interaction for feedback
        _store_last_interaction(question, result.answer, result.domain_detected)

        console.print()
        if result.domain_detected and result.domain_detected != "general":
            console.print(f"[dim]Domain: {result.domain_detected}[/dim]")
        console.print(Panel(result.answer, title="[bold cyan]Ultron[/bold cyan]", border_style="cyan"))

        if result.sources:
            console.print("\n[dim]Sources:[/dim]")
            for src in result.sources:
                page_info = f", page {src['page']}" if src.get("page") else ""
                console.print(f"  • {src['source']}{page_info} (relevance: {src['score']:.2f})")

        if verbose and result.steps:
            console.print("\n[dim]Agent steps:[/dim]")
            for step in result.steps:
                status = "[green]✓[/green]" if step.success else "[red]✗[/red]"
                ms = f" ({step.duration_ms}ms)" if step.duration_ms else ""
                console.print(f"  {status} {step.step_type}{ms}")

        console.print("\n[dim]Tip: Run 'ultron feedback good' or 'ultron feedback bad \"reason\"' to help Ultron learn.[/dim]")


@app.command()
def chat(
    collection: str = typer.Option("default", "--collection", "-c"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    simple: bool = typer.Option(False, "--simple", "-s", help="Use simple RAG (no agent loop)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Start an interactive chat session with Ultron."""
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.pipeline import AgentPipeline, QueryPipeline
    from ultron.memory import FeedbackManager, MemoryStore

    if simple or not UltronConfig.AGENT_ENABLED:
        pipeline = QueryPipeline()
        agent = None
        feedback_mgr = None
    else:
        agent = AgentPipeline()
        pipeline = None
        if agent.memory_store:
            feedback_mgr = FeedbackManager(agent.memory_store)
        else:
            feedback_mgr = None

    console.print(Panel(
        "[bold]Welcome to Ultron Chat[/bold]\n"
        "Ask questions about your ingested documents.\n"
        "Special commands:\n"
        "  [cyan]/good[/cyan] — mark last answer as good\n"
        "  [cyan]/bad <reason>[/cyan] — mark last answer as bad\n"
        "  [cyan]/correct <correction>[/cyan] — provide the right answer\n"
        "  [cyan]/expertise <domain>[/cyan] — check expertise level\n"
        "  [cyan]exit[/cyan] or [cyan]quit[/cyan] — leave",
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

        # ── Handle feedback commands in chat ───────────────────────
        if question.startswith("/good"):
            if feedback_mgr and feedback_mgr.has_pending_interaction:
                fid = feedback_mgr.submit_positive()
                console.print(f"[green]✓ Positive feedback recorded ({fid}). Thanks![/green]")
            else:
                console.print("[yellow]No recent interaction to give feedback on.[/yellow]")
            continue

        if question.startswith("/bad"):
            reason = question[4:].strip() or None
            if feedback_mgr and feedback_mgr.has_pending_interaction:
                fid = feedback_mgr.submit_negative(reason=reason)
                console.print(f"[green]✓ Negative feedback recorded ({fid}).[/green]")
            else:
                console.print("[yellow]No recent interaction to give feedback on.[/yellow]")
            continue

        if question.startswith("/correct"):
            correction = question[8:].strip()
            if not correction:
                console.print("[yellow]Usage: /correct <the right answer>[/yellow]")
                continue
            if feedback_mgr and feedback_mgr.has_pending_interaction:
                fid = feedback_mgr.submit_correction(correction)
                console.print(f"[green]✓ Correction recorded ({fid}). Ultron will learn from this![/green]")
            else:
                console.print("[yellow]No recent interaction to correct.[/yellow]")
            continue

        if question.startswith("/expertise"):
            domain = question[10:].strip()
            if not domain:
                console.print("[yellow]Usage: /expertise <domain> (e.g., /expertise java)[/yellow]")
                continue
            if agent:
                info = agent.get_expertise(domain)
                console.print(Panel(
                    f"Domain: [cyan]{info['domain']}[/cyan]\n"
                    f"Level: [bold]{info['level']}[/bold]\n"
                    f"Patterns learned: {info['pattern_count']}\n"
                    f"Feedback entries: {info.get('feedback_count', 0)}\n"
                    f"Avg confidence: {info.get('avg_confidence', 0):.2f}",
                    title=f"Expertise: {domain}",
                    border_style="cyan",
                ))
            else:
                console.print("[yellow]Agent mode required for expertise tracking.[/yellow]")
            continue

        # ── Normal question ────────────────────────────────────────
        if agent:
            with console.status("[cyan]Thinking...[/cyan]"):
                result = agent.ask(question, collection=collection, top_k=top_k)
            if feedback_mgr:
                feedback_mgr.record_interaction(
                    question, result.answer, result.domain_detected
                )
            console.print(f"\n[bold cyan]Ultron:[/bold cyan] {result.answer}")
            if result.sources:
                console.print("[dim]Sources:[/dim]", end=" ")
                src_parts = []
                for src in result.sources:
                    page_info = f" p.{src['page']}" if src.get("page") else ""
                    src_parts.append(f"{src['source']}{page_info}")
                console.print("[dim]" + " | ".join(src_parts) + "[/dim]")
        else:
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
#  SESSION STATE (for feedback flow)
#  Persisted to disk so `ultron feedback` works across processes.
# ═══════════════════════════════════════════════════════════════════

import json as _json

def _interaction_file() -> Path:
    """Path to the persisted last-interaction JSON file."""
    from ultron.config import DATA_DIR
    return Path(DATA_DIR) / "last_interaction.json"


def _store_last_interaction(query: str, response: str, domain: Optional[str] = None):
    """Persist the last interaction to disk for cross-process feedback."""
    data = {"query": query, "response": response, "domain": domain}
    ifile = _interaction_file()
    ifile.parent.mkdir(parents=True, exist_ok=True)
    ifile.write_text(_json.dumps(data))


def _last_run_file() -> Path:
    """Path to the persisted last orchestrator-run JSON file."""
    from ultron.config import DATA_DIR
    return Path(DATA_DIR) / "last_run.json"


def _store_last_run(goal: str, summary: str, success: bool):
    """Persist the last orchestrator run so feedback can reference it."""
    data = {"goal": goal, "summary": summary, "success": success}
    p = _last_run_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_json.dumps(data))


def _load_last_run() -> Optional[dict]:
    """Load the last orchestrator run, or None if absent."""
    p = _last_run_file()
    if p.exists():
        try:
            return _json.loads(p.read_text())
        except Exception:
            return None
    return None


def _load_last_interaction() -> Optional[dict]:
    """Load the persisted last interaction, or None if absent."""
    ifile = _interaction_file()
    if ifile.exists():
        try:
            return _json.loads(ifile.read_text())
        except Exception:
            return None
    return None


def _get_agent_and_memory():
    """Helper to initialize agent pipeline and memory components."""
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.pipeline import AgentPipeline
    from ultron.memory import FeedbackManager

    agent = AgentPipeline()
    feedback_mgr = FeedbackManager(agent.memory_store) if agent.memory_store else None
    return agent, feedback_mgr


# ═══════════════════════════════════════════════════════════════════
#  FEEDBACK COMMANDS
# ═══════════════════════════════════════════════════════════════════


@feedback_app.command("good")
def feedback_good(verbose: bool = typer.Option(False, "--verbose", "-v")):
    """Mark the last response as good — reinforces Ultron's behavior."""
    setup_logging(verbose)
    last = _load_last_interaction()
    if not last:
        console.print("[yellow]No recent interaction to give feedback on.[/yellow]")
        console.print("[dim]Run 'ultron ask' first, then 'ultron feedback good'.[/dim]")
        return

    _, feedback_mgr = _get_agent_and_memory()
    if not feedback_mgr:
        console.print("[red]Memory system not available.[/red]")
        return

    feedback_mgr.record_interaction(
        last["query"],
        last["response"],
        last.get("domain"),
    )
    fid = feedback_mgr.submit_positive()
    console.print(f"[green]✓ Positive feedback recorded ({fid}). Thanks![/green]")


@feedback_app.command("bad")
def feedback_bad(
    reason: Optional[str] = typer.Argument(None, help="Why the response was bad"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Mark the last response as bad — helps Ultron avoid this pattern."""
    setup_logging(verbose)
    last = _load_last_interaction()
    if not last:
        console.print("[yellow]No recent interaction to give feedback on.[/yellow]")
        console.print("[dim]Run 'ultron ask' first, then 'ultron feedback bad'.[/dim]")
        return

    _, feedback_mgr = _get_agent_and_memory()
    if not feedback_mgr:
        console.print("[red]Memory system not available.[/red]")
        return

    feedback_mgr.record_interaction(
        last["query"],
        last["response"],
        last.get("domain"),
    )
    fid = feedback_mgr.submit_negative(reason=reason)
    console.print(f"[green]✓ Negative feedback recorded ({fid}).[/green]")


@feedback_app.command("correct")
def feedback_correct(
    correction: str = typer.Argument(..., help="The correct answer or approach"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Provide a correction — most valuable feedback type."""
    setup_logging(verbose)
    last = _load_last_interaction()
    if not last:
        console.print("[yellow]No recent interaction to correct.[/yellow]")
        console.print("[dim]Run 'ultron ask' first, then 'ultron feedback correct \"...\"`.[/dim]")
        return

    _, feedback_mgr = _get_agent_and_memory()
    if not feedback_mgr:
        console.print("[red]Memory system not available.[/red]")
        return

    feedback_mgr.record_interaction(
        last["query"],
        last["response"],
        last.get("domain"),
    )
    fid = feedback_mgr.submit_correction(correction)
    console.print(f"[green]✓ Correction recorded ({fid}). Ultron will learn from this![/green]")


@feedback_app.command("teach")
def feedback_teach(
    what_went_wrong: Optional[str] = typer.Option(
        None, "--wrong", "-w",
        help="What Ultron did wrong (e.g. 'kept clicking PHP top nav instead of sidebar')",
    ),
    what_to_do: Optional[str] = typer.Option(
        None, "--do", "-d",
        help="What Ultron should do instead (e.g. 'click PHP Intro in left sidebar')",
    ),
    goal_override: Optional[str] = typer.Option(
        None, "--goal", "-g",
        help="Override the goal (default: uses last ultron run goal)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Teach Ultron from a completed automation run — most valuable feedback type.

    Reads the last 'ultron run' goal automatically.  Tell it what went wrong
    and what the correct approach is, and Ultron stores this as a high-priority
    experience that overrides any auto-learned patterns.

    Examples:\n
      ultron feedback teach --wrong "kept clicking PHP top nav" --do "click PHP Intro in sidebar"\n
      ultron feedback teach --do "navigate directly to /php/php_intro.asp"\n
      ultron feedback teach  # interactive mode — prompts for both values
    """
    setup_logging(verbose)

    # ── Load or prompt for goal ────────────────────────────────────
    if goal_override:
        goal = goal_override
    else:
        last = _load_last_run()
        if not last:
            console.print(
                "[yellow]No recent automation run found.[/yellow]\n"
                "[dim]Run 'ultron run \"...\"' first, or pass --goal to specify one.[/dim]"
            )
            raise typer.Exit(1)
        goal = last["goal"]
        console.print(f"[dim]Annotating last run:[/dim] [bold]{goal}[/bold]")

    # ── Interactive prompts if flags not provided ──────────────────
    if what_went_wrong is None:
        what_went_wrong = typer.prompt(
            "What went wrong? (describe the mistake, or press Enter to skip)",
            default="",
        )
    if what_to_do is None:
        what_to_do = typer.prompt(
            "What should Ultron do instead? (the correct approach)",
        )

    if not what_to_do.strip():
        console.print("[red]Error:[/red] --do (correct approach) is required.")
        raise typer.Exit(1)

    # ── Save to ExperienceStore ────────────────────────────────────
    try:
        from ultron.config import UltronConfig
        from ultron.embeddings import LocalEmbedder
        from ultron.vectorstore.chroma_store import ChromaVectorStore
        from ultron.memory.experience_store import ExperienceStore

        store = ChromaVectorStore(
            embedder=LocalEmbedder(),
            persist_dir=UltronConfig.CHROMA_PERSIST_DIR,
        )
        exp_store = ExperienceStore(store)
        exp_id = exp_store.save_user_feedback(
            goal=goal,
            feedback=what_went_wrong.strip() if what_went_wrong else "no details given",
            correction=what_to_do.strip(),
        )
        console.print(
            f"\n[green]✓ Teaching saved[/green] ({exp_id})\n"
            f"[dim]Ultron will use this on the next similar run.[/dim]"
        )
        if what_went_wrong:
            console.print(f"  [red]✗ Mistake:[/red] {what_went_wrong}")
        console.print(f"  [green]✓ Correct:[/green] {what_to_do}")

    except Exception as e:
        console.print(f"[red]Error saving feedback:[/red] {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        raise typer.Exit(1)


# ═══════════════════════════════════════════════════════════════════
#  MEMORY COMMANDS
# ═══════════════════════════════════════════════════════════════════


@memory_app.command("expertise")
def memory_expertise(
    domain: str = typer.Argument(..., help="Domain to check (e.g., java, python, spring-boot)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Check Ultron's expertise level for a domain."""
    setup_logging(verbose)
    agent, _ = _get_agent_and_memory()
    info = agent.get_expertise(domain)

    level_colors = {
        "expert": "green",
        "proficient": "cyan",
        "intermediate": "yellow",
        "beginner": "red",
        "novice": "dim",
    }
    color = level_colors.get(info["level"], "white")

    console.print(Panel(
        f"Domain: [cyan]{info['domain']}[/cyan]\n"
        f"Level: [{color}][bold]{info['level'].upper()}[/bold][/{color}]\n"
        f"Patterns learned: {info['pattern_count']}\n"
        f"Feedback entries: {info.get('feedback_count', 0)}\n"
        f"Avg confidence: {info.get('avg_confidence', 0):.2f}",
        title=f"Expertise: {domain}",
        border_style="cyan",
    ))


@memory_app.command("learn")
def memory_learn(
    domain: str = typer.Argument(..., help="Domain to trigger learning for"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Manually trigger pattern learning for a domain."""
    setup_logging(verbose)
    agent, _ = _get_agent_and_memory()

    console.print(f"[cyan]Analyzing feedback for domain '{domain}'...[/cyan]")
    with console.status("Learning..."):
        pattern_ids = agent.trigger_learning(domain)

    if pattern_ids:
        console.print(f"[green]✓ Learned {len(pattern_ids)} new pattern(s)![/green]")
        for pid in pattern_ids:
            console.print(f"  • {pid}")
    else:
        console.print(f"[yellow]Not enough feedback to learn patterns for '{domain}' yet.[/yellow]")
        console.print("[dim]Keep using Ultron and providing feedback — patterns emerge over time.[/dim]")


@memory_app.command("domains")
def memory_domains(verbose: bool = typer.Option(False, "--verbose", "-v")):
    """List all known domains and your expertise in each."""
    setup_logging(verbose)
    agent, _ = _get_agent_and_memory()

    from ultron.memory import DomainDetector
    detector = DomainDetector()

    table = Table(title="Domain Expertise")
    table.add_column("Domain", style="cyan")
    table.add_column("Level")
    table.add_column("Patterns", justify="right")
    table.add_column("Feedback", justify="right")

    for domain in detector.known_domains:
        info = agent.get_expertise(domain)
        if info["pattern_count"] > 0 or info.get("feedback_count", 0) > 0:
            table.add_row(
                domain,
                info["level"],
                str(info["pattern_count"]),
                str(info.get("feedback_count", 0)),
            )

    if table.row_count > 0:
        console.print(table)
    else:
        console.print("[yellow]No domain expertise yet.[/yellow] Start ingesting documents and asking questions!")


# ═══════════════════════════════════════════════════════════════════
#  AGENT COMMANDS (Vision Agent + Skill Memory)
# ═══════════════════════════════════════════════════════════════════


@agent_app.command("run")
def agent_run(
    task: str = typer.Argument(..., help="Natural language task to perform (e.g., 'open linkedin in chrome')"),
    force_discover: bool = typer.Option(
        False, "--discover", "-d",
        help="Skip skill cache and always run discovery (LLM vision loop)"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", "-n",
        help="Preview steps without executing"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Run a desktop task autonomously using the Vision Agent.

    Ultron will check its skill library first — if a similar task has been
    done before, it replays the cached steps instantly (no LLM calls).
    For new tasks, it uses LLM vision to discover the steps and saves them
    for future use.

    Examples:

        ultron agent run "open google chrome"

        ultron agent run "search for python tutorials on google"

        ultron agent run "open linkedin.com in chrome"
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.agent import VisionAgent

    agent = VisionAgent()

    mode = "DRY RUN" if dry_run else ("DISCOVERY" if force_discover else "AUTO")
    console.print(f"\n[bold cyan]Ultron Agent[/bold cyan] — running task [{mode}]")
    console.print(f"  Task: [italic]{task}[/italic]\n")

    with console.status("[cyan]Executing...[/cyan]"):
        result = agent.run(task, force_discover=force_discover, dry_run=dry_run)

    if result.success:
        skill_info = f" (skill: [cyan]{result.skill_used}[/cyan])" if result.skill_used else " (newly discovered)"
        console.print(f"[green]✓ Task completed[/green]{skill_info}")
        console.print(f"  Steps taken: {result.steps_taken} | Time: {result.duration_ms}ms")
        if result.newly_learned:
            console.print("  [green]★ New skill saved![/green] Future runs will be instant.")
        if result.screenshot_path:
            console.print(f"  Screenshot: {result.screenshot_path}")
    else:
        console.print(f"[red]✗ Task failed[/red]")
        if result.error:
            console.print(f"  Error: {result.error}")
        if not force_discover:
            console.print("\n[dim]Tip: Try --discover to force a full vision discovery run.[/dim]")


@agent_app.command("preview")
def agent_preview(
    task: str = typer.Argument(..., help="Task to preview"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Preview the steps Ultron would take for a task (without executing).

    If a matching skill is found, shows its exact steps.
    If no skill exists yet, prompts you to run it once to discover.

    Example:

        ultron agent preview "open google chrome"
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.agent import VisionAgent

    agent = VisionAgent()
    steps = agent.preview(task)

    console.print(f"\n[bold cyan]Preview:[/bold cyan] [italic]{task}[/italic]")
    for step in steps:
        console.print(f"  {step}")


# ── Agent Skills Sub-commands ──────────────────────────────────────


@agent_skills_app.command("list")
def agent_skills_list(
    domain: Optional[str] = typer.Option(None, "--domain", help="Filter by domain"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """List all learned skills in the skill library.

    Example:

        ultron agent skills list

        ultron agent skills list --domain browser
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.agent import SkillLibrary

    library = SkillLibrary()
    skills = library.list_skills(domain=domain)

    if not skills:
        msg = f"No skills found" + (f" for domain '{domain}'" if domain else "")
        console.print(f"[yellow]{msg}.[/yellow]")
        console.print("[dim]Run 'ultron agent run <task>' to discover and save new skills.[/dim]")
        return

    table = Table(title=f"Skill Library{' — ' + domain if domain else ''}")
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Domain", style="dim")
    table.add_column("Steps", justify="right")
    table.add_column("Reliability", justify="right")
    table.add_column("Uses", justify="right")

    for skill in skills:
        reliability_pct = f"{skill.reliability * 100:.0f}%"
        reliability_color = "green" if skill.reliability >= 0.8 else ("yellow" if skill.reliability >= 0.5 else "red")
        table.add_row(
            skill.skill_id[:12] + "...",
            skill.name,
            skill.description[:45] + ("..." if len(skill.description) > 45 else ""),
            skill.domain,
            str(len(skill.steps)),
            f"[{reliability_color}]{reliability_pct}[/{reliability_color}]",
            str(skill.success_count),
        )

    console.print(table)
    console.print(f"\n[dim]{len(skills)} skill(s) total.[/dim]")


@agent_skills_app.command("show")
def agent_skills_show(
    skill_id: str = typer.Argument(..., help="Skill ID (from 'ultron agent skills list')"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Show detailed steps for a specific skill.

    Example:

        ultron agent skills show skill_abc123
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.agent import SkillLibrary

    library = SkillLibrary()

    # Support partial ID match
    all_skills = library.list_skills()
    skill = None
    for s in all_skills:
        if s.skill_id == skill_id or s.skill_id.startswith(skill_id):
            skill = s
            break

    if not skill:
        console.print(f"[red]Skill not found:[/red] {skill_id}")
        console.print("[dim]Run 'ultron agent skills list' to see all skill IDs.[/dim]")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold]Name:[/bold] {skill.name}\n"
        f"[bold]Description:[/bold] {skill.description}\n"
        f"[bold]Domain:[/bold] {skill.domain}\n"
        f"[bold]Parameters:[/bold] {', '.join(skill.parameters) or 'none'}\n"
        f"[bold]Tags:[/bold] {', '.join(skill.tags) or 'none'}\n"
        f"[bold]Reliability:[/bold] {skill.reliability * 100:.0f}% "
        f"({skill.success_count} successes / {skill.failure_count} failures)\n"
        f"[bold]Avg time:[/bold] {skill.avg_duration_ms}ms\n"
        f"[bold]Created:[/bold] {skill.created_at}\n"
        f"[bold]Last used:[/bold] {skill.last_used_at or 'never'}",
        title=f"[cyan]Skill: {skill.skill_id}[/cyan]",
        border_style="cyan",
    ))

    console.print(f"\n[bold]Steps ({len(skill.steps)}):[/bold]")
    for i, step in enumerate(skill.steps, 1):
        checkpoint_mark = " [📸 checkpoint]" if step.checkpoint else ""
        wait_mark = f" [wait {step.wait_after_ms}ms]" if step.wait_after_ms > 500 else ""
        params_str = ", ".join(f"{k}={v!r}" for k, v in step.params.items()) if step.params else ""
        desc = step.description or f"{step.tool}.{step.action}({params_str})"
        console.print(f"  [dim]{i:2}.[/dim] {desc}{checkpoint_mark}{wait_mark}")
        if verbose and step.params:
            for k, v in step.params.items():
                console.print(f"       [dim]{k}:[/dim] {v!r}")


@agent_skills_app.command("delete")
def agent_skills_delete(
    skill_id: str = typer.Argument(..., help="Skill ID to delete"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Delete a skill from the library.

    Example:

        ultron agent skills delete skill_abc123 --yes
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.agent import SkillLibrary

    library = SkillLibrary()

    # Support partial ID match
    all_skills = library.list_skills()
    skill = None
    for s in all_skills:
        if s.skill_id == skill_id or s.skill_id.startswith(skill_id):
            skill = s
            break

    if not skill:
        console.print(f"[red]Skill not found:[/red] {skill_id}")
        raise typer.Exit(1)

    if not confirm:
        typer.confirm(
            f"Delete skill '{skill.name}' ({skill.skill_id})? This cannot be undone.",
            abort=True,
        )

    deleted = library.delete_skill(skill.skill_id)
    if deleted:
        console.print(f"[green]✓ Deleted skill:[/green] {skill.name} ({skill.skill_id})")
    else:
        console.print(f"[red]Failed to delete skill.[/red]")


@agent_app.command("teach")
def agent_teach(
    name: str = typer.Option(..., "--name", "-n", help="Skill name (e.g., open_chrome)"),
    description: str = typer.Option(..., "--description", "-d", help="Natural language trigger"),
    domain: str = typer.Option("general", "--domain", help="Skill domain"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Interactively teach Ultron a new skill by defining its steps.

    Steps are entered interactively. Each step has a tool, action, and parameters.

    Example:

        ultron agent teach --name open_spotlight --description "open spotlight search"

    Available tools: keyboard, mouse, screen, wait

    Keyboard actions: hotkey, type_text, press_key

    Mouse actions: click, double_click, right_click, move, scroll

    Screen actions: screenshot
    """
    setup_logging(verbose)
    from ultron.config import UltronConfig
    UltronConfig.ensure_dirs()
    from ultron.agent import VisionAgent

    console.print(Panel(
        f"[bold]Teaching skill:[/bold] {name}\n"
        f"[bold]Trigger:[/bold] {description}\n"
        f"[bold]Domain:[/bold] {domain}\n\n"
        "Enter steps one by one. Press [cyan]Enter[/cyan] with empty tool name to finish.\n"
        "Format: [cyan]tool action key=value key=value ...[/cyan]\n\n"
        "Examples:\n"
        "  [dim]keyboard hotkey keys=cmd+space[/dim]\n"
        "  [dim]keyboard type_text text=google chrome[/dim]\n"
        "  [dim]keyboard press_key key=return[/dim]\n"
        "  [dim]mouse click x=500 y=300[/dim]\n"
        "  [dim]wait pause ms=1000[/dim]",
        title="[cyan]Teach a Skill[/cyan]",
        border_style="cyan",
    ))

    steps = []
    step_num = 1

    while True:
        try:
            raw = console.input(f"\n[bold]Step {step_num}[/bold] (or Enter to finish): ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not raw:
            break

        parts = raw.split()
        if len(parts) < 2:
            console.print("[yellow]Need at least: tool action[/yellow]")
            continue

        tool = parts[0]
        action = parts[1]
        params = {}
        for part in parts[2:]:
            if "=" in part:
                k, v = part.split("=", 1)
                # Try to coerce numeric values
                try:
                    params[k] = int(v)
                except ValueError:
                    try:
                        params[k] = float(v)
                    except ValueError:
                        params[k] = v

        try:
            wait_raw = console.input(f"  Wait after (ms, default 300): ").strip()
            wait_ms = int(wait_raw) if wait_raw else 300
        except (ValueError, KeyboardInterrupt):
            wait_ms = 300

        try:
            chk_raw = console.input(f"  Checkpoint screenshot? (y/N): ").strip().lower()
            checkpoint = chk_raw in ("y", "yes")
        except (KeyboardInterrupt, EOFError):
            checkpoint = False

        try:
            desc_raw = console.input(f"  Description (optional): ").strip()
        except (KeyboardInterrupt, EOFError):
            desc_raw = ""

        steps.append({
            "tool": tool,
            "action": action,
            "params": params,
            "wait_after_ms": wait_ms,
            "checkpoint": checkpoint,
            "description": desc_raw or f"{tool}.{action}({params})",
        })
        console.print(f"  [green]✓[/green] Step {step_num} added: {tool}.{action} {params}")
        step_num += 1

    if not steps:
        console.print("[yellow]No steps entered. Skill not saved.[/yellow]")
        return

    console.print(f"\n[cyan]Saving skill with {len(steps)} step(s)...[/cyan]")
    agent = VisionAgent()
    skill_id = agent.teach(
        name=name,
        description=description,
        steps=steps,
        domain=domain,
    )
    console.print(f"[green]✓ Skill saved![/green] ID: {skill_id}")
    console.print(f"[dim]Run it with: ultron agent run \"{description}\"[/dim]")


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════


def run():
    app()


if __name__ == "__main__":
    run()
