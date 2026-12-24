"""Read selected FASTA records without loading the whole reference."""

import hashlib
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

DNA_IUPAC = b"ACGTRYSWKMBDHVN"


@dataclass(frozen=True, slots=True)
class FastaRecord:
    """Location of one record in the open FASTA file."""

    start: int
    stop: int
    line: int
    length: int


def _header_name(header: bytes, path: Path, line: int) -> str:
    try:
        fields = header[1:].decode("utf-8").split(maxsplit=1)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}:{line}: FASTA header must be UTF-8") from exc
    if not fields or "\0" in fields[0]:
        raise ValueError(f"{path}:{line}: empty or invalid FASTA identifier")
    return fields[0]


def _sequence_line(line: bytes, path: Path, line_no: int, name: str) -> bytes:
    bases = line.upper()
    if bases.translate(None, DNA_IUPAC):
        raise ValueError(f"{path}:{line_no}: invalid DNA sequence in FASTA record {name!r}")
    return bases


def scan_fasta(
    handle: BinaryIO, path: Path, selected: Collection[str],
) -> tuple[dict[str, FastaRecord], str]:
    """Scan raw input bytes once for record bounds, lengths and a file digest."""
    digest = hashlib.sha256()
    records: dict[str, FastaRecord] = {}
    name: str | None = None
    record_start = header_line = length = offset = 0
    for line_no, raw in enumerate(handle, start=1):
        digest.update(raw)
        line = raw.strip()
        if line.startswith(b">"):
            if name is not None:
                if length == 0:
                    raise ValueError(f"{path}:{header_line}: empty FASTA record {name!r}")
                records[name] = FastaRecord(record_start, offset, header_line, length)
            name = _header_name(line, path, line_no)
            if name in records:
                raise ValueError(f"{path}:{line_no}: duplicate FASTA identifier {name!r}")
            record_start, header_line, length = offset, line_no, 0
        elif line:
            if name is None:
                raise ValueError(f"{path}:{line_no}: sequence before the first FASTA header")
            if name in selected:
                _sequence_line(line, path, line_no, name)
            length += len(line)
        offset += len(raw)

    if name is None:
        raise ValueError(f"{path}: FASTA contains no records")
    if length == 0:
        raise ValueError(f"{path}:{header_line}: empty FASTA record {name!r}")
    records[name] = FastaRecord(record_start, offset, header_line, length)
    return records, digest.hexdigest()


def read_chromosome(handle: BinaryIO, path: Path, name: str, record: FastaRecord) -> bytearray:
    """Read one previously scanned record and check that its name and length match."""
    handle.seek(record.start)
    header_raw = handle.readline()
    header = header_raw.strip()
    if not header.startswith(b">") or _header_name(header, path, record.line) != name:
        raise ValueError(f"{path}:{record.line}: FASTA record {name!r} changed since scanning")

    remaining = record.stop - record.start - len(header_raw)
    sequence = bytearray()
    line_no = record.line
    while remaining > 0:
        raw = handle.readline()
        remaining -= len(raw)
        line_no += 1
        if not raw or remaining < 0 or raw.strip().startswith(b">"):
            raise ValueError(f"{path}:{line_no}: FASTA record {name!r} changed since scanning")
        sequence.extend(_sequence_line(raw.strip(), path, line_no, name))
    if remaining < 0 or len(sequence) != record.length:
        raise ValueError(f"{path}:{record.line}: FASTA length for {name!r} changed since scanning")
    return sequence


def write_fasta_record(handle: BinaryIO, name: str, sequence: bytearray) -> None:
    """Write a complete chromosome as LF-delimited FASTA with 80-base lines."""
    handle.write(f">{name}\n".encode())
    handle.writelines(sequence[start:start + 80] + b"\n" for start in range(0, len(sequence), 80))
