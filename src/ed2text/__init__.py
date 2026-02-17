# SPDX-License-Identifier: AGPL-3.0-or-later
"""ed2text — convert Excalidraw JSON diagrams to structured, LLM-friendly text."""

from .core import format_scene, main

__all__ = ["format_scene", "main"]
