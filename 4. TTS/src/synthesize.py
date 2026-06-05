#!/usr/bin/env python3
"""
Convierte un archivo de texto en español (.txt) en audio mediante síntesis de voz (TTS).
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import edge_tts

DEFAULT_VOICE = "es-MX-DaliaNeural"


async def _list_spanish_voices() -> None:
    voices = await edge_tts.list_voices()
    for voice in sorted(voices, key=lambda item: item["ShortName"]):
        if voice["Locale"].startswith("es-"):
            print(f"{voice['ShortName']}: {voice['Gender']} ({voice['Locale']})")


async def _synthesize(text: str, voice: str, output_path: Path) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(output_path))


def read_text_file(txt_path: Path) -> str:
    text = txt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"El archivo está vacío: {txt_path}")
    return text


def text_file_to_speech(
    txt_path: Path | str,
    output_path: Path | str | None = None,
    voice: str = DEFAULT_VOICE,
) -> Path:
    """Lee un .txt en español y genera un archivo de audio (.mp3)."""
    txt_path = Path(txt_path).resolve()
    if not txt_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {txt_path}")
    if txt_path.suffix.lower() != ".txt":
        raise ValueError(f"Se esperaba un archivo .txt, recibido: {txt_path.suffix}")

    if output_path is None:
        output_path = txt_path.parent.parent / "output" / f"{txt_path.stem}.mp3"
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = read_text_file(txt_path)
    asyncio.run(_synthesize(text, voice, output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera audio en español a partir de un archivo de texto (.txt)."
    )
    parser.add_argument("txt_path", type=str, nargs="?", help="Archivo de texto de entrada (.txt)")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Archivo de audio de salida (.mp3). Por defecto: output/<nombre>.mp3",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=DEFAULT_VOICE,
        help=f"Voz edge-tts en español (por defecto: {DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="Listar voces en español disponibles y salir",
    )
    args = parser.parse_args()

    if args.list_voices:
        asyncio.run(_list_spanish_voices())
        return

    if not args.txt_path:
        parser.error("se requiere txt_path (o use --list-voices)")

    txt_path = Path(args.txt_path).resolve()
    output_path = text_file_to_speech(txt_path, args.out, args.voice)
    text = read_text_file(txt_path)

    print(f"Entrada: {txt_path} ({len(text)} caracteres)")
    print(f"Salida: {output_path}")
    print(f"Voz: {args.voice}")


if __name__ == "__main__":
    main()
