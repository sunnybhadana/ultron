"""
Allow `python -m ultron` to work.
Delegates straight to the Typer CLI entry point in main.py.
"""

from ultron.main import run

run()
