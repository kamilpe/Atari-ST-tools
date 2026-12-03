#!/usr/bin/env python3
"""
st2msa.py - Konwerter surowych obrazów dyskietek Atari ST (.ST) do formatu Magic Shadow Archiver (.MSA).
Automatycznie wykrywa geometrię dyskietki (liczbę stron, ścieżek i sektorów na ścieżkę) na podstawie
rozmiaru pliku .ST oraz kompresuje ścieżki metodą RLE zgodnie ze specyfikacją MSA.
"""

import argparse
import os
import struct
import sys
from pathlib import Path
from typing import Optional, Tuple


# Słownik znanych standardowych i niestandardowych rozmiarów plików .ST (w bajtach)
# Format: rozmiar -> (sides, tracks, sectors_per_track)
KNOWN_ST_GEOMETRIES = {
    368_640: (1, 80, 9),    # 360 KB: 1 strona, 80 ścieżek, 9 sektorów
    409_600: (1, 80, 10),   # 400 KB: 1 strona, 80 ścieżek, 10 sektorów
    450_560: (1, 80, 11),   # 440 KB: 1 strona, 80 ścieżek, 11 sektorów
    737_280: (2, 80, 9),    # 720 KB: 2 strony, 80 ścieżek, 9 sektorów (standard DD)
    746_496: (2, 81, 9),    # 729 KB: 2 strony, 81 ścieżek, 9 sektorów
    755_712: (2, 82, 9),    # 738 KB: 2 strony, 82 ścieżki, 9 sektorów
    819_200: (2, 80, 10),   # 800 KB: 2 strony, 80 ścieżek, 10 sektorów
    829_440: (2, 81, 10),   # 810 KB: 2 strony, 81 ścieżek, 10 sektorów
    839_680: (2, 82, 10),   # 820 KB: 2 strony, 82 ścieżki, 10 sektorów
    901_120: (2, 80, 11),   # 880 KB: 2 strony, 80 ścieżek, 11 sektorów
    912_384: (2, 81, 11),   # 891 KB: 2 strony, 81 ścieżek, 11 sektorów
    923_648: (2, 82, 11),   # 902 KB: 2 strony, 82 ścieżki, 11 sektorów
    1_474_560: (2, 80, 18), # 1.44 MB: 2 strony, 80 ścieżek, 18 sektorów (HD)
}


def detect_geometry(
    file_size: int,
    boot_sector: Optional[bytes] = None,
    sides_override: Optional[int] = None,
    tracks_override: Optional[int] = None,
    sectors_override: Optional[int] = None,
) -> Tuple[int, int, int]:
    """
    Wykrywa geometrię dyskietki (sides, tracks, sectors_per_track) na podstawie rozmiaru pliku .ST
    oraz opcjonalnie nagłówka BPB (BIOS Parameter Block) w boot sektorze.
    """
    if file_size <= 0 or file_size % 512 != 0:
        raise ValueError(
            f"Nieprawidłowy rozmiar pliku .ST ({file_size} B). Rozmiar musi być wielokrotnością 512 bajtów."
        )

    total_sectors = file_size // 512

    # 1. Jeśli podano wszystkie parametry ręcznie
    if sides_override and tracks_override and sectors_override:
        expected_size = sides_override * tracks_override * sectors_override * 512
        if expected_size != file_size:
            raise ValueError(
                f"Podane parametry ({sides_override} stron, {tracks_override} ścieżek, {sectors_override} sektorów) "
                f"dają {expected_size} B, co nie zgadza się z rozmiarem pliku ({file_size} B)."
            )
        return sides_override, tracks_override, sectors_override

    # 2. Sprawdzenie znanych geometrii na podstawie rozmiaru pliku
    if file_size in KNOWN_ST_GEOMETRIES and not (sides_override or tracks_override or sectors_override):
        return KNOWN_ST_GEOMETRIES[file_size]

    # 3. Próba odczytu geometrii z BPB (boot sector), jeśli rozmiar jest niestandardowy
    if boot_sector and len(boot_sector) >= 28:
        bpb_bytes_per_sec = struct.unpack_from("<H", boot_sector, 11)[0]
        bpb_total_sec = struct.unpack_from("<H", boot_sector, 19)[0]
        bpb_sec_per_track = struct.unpack_from("<H", boot_sector, 24)[0]
        bpb_sides = struct.unpack_from("<H", boot_sector, 26)[0]

        if (
            bpb_bytes_per_sec == 512
            and bpb_sides in (1, 2)
            and 1 <= bpb_sec_per_track <= 24
            and bpb_total_sec * 512 == file_size
            and total_sectors % (bpb_sides * bpb_sec_per_track) == 0
        ):
            bpb_tracks = total_sectors // (bpb_sides * bpb_sec_per_track)
            if 1 <= bpb_tracks <= 86:
                return bpb_sides, bpb_tracks, bpb_sec_per_track

    # 4. Heurystyka dla niestandardowej liczby ścieżek (np. 78–85 ścieżek przy 2 stronach i 9–11 sektorach)
    candidate_sides = [sides_override] if sides_override else [2, 1]
    candidate_sectors = [sectors_override] if sectors_override else [9, 10, 11, 18, 8]

    for sides in candidate_sides:
        for spt in candidate_sectors:
            if total_sectors % (sides * spt) == 0:
                tracks = total_sectors // (sides * spt)
                if tracks_override and tracks != tracks_override:
                    continue
                if 40 <= tracks <= 85:
                    return sides, tracks, spt

    raise ValueError(
        f"Nie udało się automatycznie ustalić geometrii dla pliku o rozmiarze {file_size} bajtów "
        f"({total_sectors} sektorów). Użyj opcji --sides, --tracks oraz --sectors."
    )


def rle_compress_track(track_data: bytes) -> bytes:
    """
    Kompresuje pojedynczą ścieżkę zgodnie ze specyfikacją MSA (Run-Length Encoding):
    - Znacznik powtórzenia to bajt 0xE5.
    - Sekwencja 4 lub więcej identycznych bajtów (lub dowolna liczba wystąpień samego 0xE5)
      zostaje zakodowana jako: [0xE5] [wartość_bajtu] [liczba_powtórzeń (big-endian uint16)].
    """
    out = bytearray()
    n = len(track_data)
    i = 0

    while i < n:
        byte_val = track_data[i]
        run_len = 1
        while i + run_len < n and track_data[i + run_len] == byte_val and run_len < 0xFFFF:
            run_len += 1

        if byte_val == 0xE5 or run_len >= 4:
            out.append(0xE5)
            out.append(byte_val)
            out.extend(struct.pack(">H", run_len))
        else:
            out.extend(track_data[i : i + run_len])

        i += run_len

    return bytes(out)


def convert_st_to_msa(
    input_path: Path,
    output_path: Optional[Path] = None,
    compress: bool = True,
    sides_override: Optional[int] = None,
    tracks_override: Optional[int] = None,
    sectors_override: Optional[int] = None,
) -> Path:
    """Konwertuje plik .ST na .MSA i zwraca ścieżkę do pliku wynikowego."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wejściowego: {input_path}")

    st_data = input_path.read_bytes()
    file_size = len(st_data)

    sides, tracks, sectors_per_track = detect_geometry(
        file_size=file_size,
        boot_sector=st_data[:512],
        sides_override=sides_override,
        tracks_override=tracks_override,
        sectors_override=sectors_override,
    )

    if output_path is None:
        output_path = input_path.with_suffix(".msa")

    # Nagłówek MSA (10 bajtów, Big-Endian):
    # - ID: 0x0E0F (uint16)
    # - Sectors per track: uint16
    # - Sides: 0 (1 strona) lub 1 (2 strony) (uint16)
    # - Starting track: 0 (uint16)
    # - Ending track: tracks - 1 (uint16)
    msa_header = struct.pack(
        ">HHHHH",
        0x0E0F,
        sectors_per_track,
        sides - 1,
        0,
        tracks - 1,
    )

    track_size = sectors_per_track * 512
    total_track_blocks = tracks * sides
    msa_body = bytearray()

    for idx in range(total_track_blocks):
        offset = idx * track_size
        raw_track = st_data[offset : offset + track_size]

        if compress:
            compressed = rle_compress_track(raw_track)
            # Zgodnie ze specyfikacją MSA: zapisujemy wersję skompresowaną tylko wtedy,
            # gdy jest ściśle mniejsza niż surowa ścieżka.
            if len(compressed) < track_size:
                msa_body.extend(struct.pack(">H", len(compressed)))
                msa_body.extend(compressed)
            else:
                msa_body.extend(struct.pack(">H", track_size))
                msa_body.extend(raw_track)
        else:
            msa_body.extend(struct.pack(">H", track_size))
            msa_body.extend(raw_track)

    output_path.write_bytes(msa_header + msa_body)

    out_size = output_path.stat().st_size
    ratio = (1.0 - out_size / file_size) * 100
    print(f"Plik wejściowy : {input_path} ({file_size:,} B)")
    print(f"Geometria      : {sides} str., {tracks} ścieżek (0..{tracks - 1}), {sectors_per_track} sekt./ścieżkę")
    print(f"Plik wyjściowy : {output_path} ({out_size:,} B, oszczędność: {ratio:.1f}%)")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Konwerter obrazów dyskietek Atari ST (.ST) -> Magic Shadow Archiver (.MSA)"
    )
    parser.add_argument("input", type=Path, help="Ścieżka do pliku .ST (lub katalogu przy użyciu --batch)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Ścieżka wyjściowego pliku .MSA")
    parser.add_argument("--no-compress", action="store_true", help="Wyłącz kompresję RLE ścieżek")
    parser.add_argument("--sides", type=int, choices=[1, 2], help="Wymuś liczbę stron (1 lub 2)")
    parser.add_argument("--tracks", type=int, help="Wymuś liczbę ścieżek (np. 80, 81, 82)")
    parser.add_argument("--sectors", type=int, help="Wymuś liczbę sektorów na ścieżkę (np. 9, 10, 11)")
    parser.add_argument("--batch", action="store_true", help="Przekonwertuj wszystkie pliki .st w podanym katalogu")

    args = parser.parse_args()

    try:
        if args.batch:
            if not args.input.is_dir():
                raise NotADirectoryError(f"Opcja --batch wymaga podania katalogu: {args.input}")
            st_files = sorted(
                p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() == ".st"
            )
            if not st_files:
                print("Nie znaleziono plików .st w podanym katalogu.")
                return
            for st_file in st_files:
                out_file = (args.output / st_file.with_suffix(".msa").name) if args.output else None
                if args.output:
                    args.output.mkdir(parents=True, exist_ok=True)
                convert_st_to_msa(
                    input_path=st_file,
                    output_path=out_file,
                    compress=not args.no_compress,
                    sides_override=args.sides,
                    tracks_override=args.tracks,
                    sectors_override=args.sectors,
                )
                print("-" * 50)
        else:
            convert_st_to_msa(
                input_path=args.input,
                output_path=args.output,
                compress=not args.no_compress,
                sides_override=args.sides,
                tracks_override=args.tracks,
                sectors_override=args.sectors,
            )
    except Exception as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
