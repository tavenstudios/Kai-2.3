"""Dataset ingestion, validation, cleaning and tokenisation.

A training run refuses to start on a dataset that fails validation. Every check is
recorded so the run is reproducible and auditable after the fact.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..util import get_logger, now_iso

log = get_logger("kairo.lab.dataset")

SECRET_RE = re.compile(
    r"(?i)(sk-[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|password\s*[:=]\s*\S{6,})")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass
class DatasetReport:
    path: str
    sha256: str = ""
    documents: int = 0
    raw_segments: int = 0
    chars: int = 0
    tokens: int = 0
    duplicates: int = 0
    rejected: int = 0
    secrets_removed: int = 0
    control_chars_removed: int = 0
    min_doc_chars: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    created_at: str = field(default_factory=now_iso)

    @property
    def valid(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {**self.__dict__, "valid": self.valid}


def ingest(path: Path, min_chars: int = 64, max_docs: int = 200_000) -> tuple[list[str], DatasetReport]:
    path = Path(path)
    rep = DatasetReport(path=str(path))
    if not path.exists():
        rep.errors.append(f"dataset not found: {path}")
        return [], rep
    raw_bytes = path.read_bytes()
    rep.sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        rep.errors.append(f"not valid UTF-8: {e}")
        return [], rep

    docs = [d.strip() for d in re.split(r"\n{2,}", raw)]
    rep.raw_segments = len(docs)
    if rep.raw_segments == 0:
        rep.errors.append("dataset contains no documents")
    if rep.raw_segments > max_docs:
        rep.warnings.append(f"truncated to first {max_docs} documents")

    cleaned: list[str] = []
    seen: set[str] = set()
    for i, doc in enumerate(docs[:max_docs]):
        if SECRET_RE.search(doc):
            doc = SECRET_RE.sub("***REDACTED***", doc)
            rep.secrets_removed += 1
        if CTRL_RE.search(doc):
            doc = CTRL_RE.sub("", doc)
            rep.control_chars_removed += 1
        if len(doc) < min_chars:
            rep.rejected += 1
            continue
        key = hashlib.blake2b(doc.lower().encode(), digest_size=12).hexdigest()
        if key in seen:
            rep.duplicates += 1
            continue
        seen.add(key)
        cleaned.append(doc)

    rep.documents = len(cleaned)
    rep.chars = sum(len(d) for d in cleaned)
    rep.min_doc_chars = min((len(d) for d in cleaned), default=0)
    rep.checks = {
        "non_empty": len(cleaned) > 0,
        "enough_documents": len(cleaned) >= 20,
        "enough_characters": rep.chars >= 20_000,
        "no_unredacted_secrets": rep.secrets_removed == 0,
        "duplicate_ratio_ok": (rep.duplicates / max(1, rep.raw_segments)) < 0.6,
    }
    if not rep.checks["enough_documents"]:
        rep.errors.append(f"only {len(cleaned)} usable documents; need at least 20")
    if not rep.checks["enough_characters"]:
        rep.errors.append(f"only {rep.chars} characters; need at least 20,000")
    if not rep.checks["duplicate_ratio_ok"]:
        rep.warnings.append("high duplicate ratio — consider cleaning the source")
    log.info("dataset %s: %d docs, %d chars, valid=%s", path.name, len(cleaned),
             rep.chars, rep.valid)
    return cleaned, rep


def tokenize(tokenizer, docs: list[str], report: DatasetReport) -> list[int]:
    ids: list[int] = []
    for doc in docs:
        ids.extend(tokenizer.encode(doc))
        ids.append(tokenizer.specials["<|eos|>"])
    report.tokens = len(ids)
    if report.tokens < 2000:
        report.errors.append(f"only {report.tokens} tokens after tokenisation")
    return ids


def split(ids: list[int], val_frac: float = 0.08) -> tuple[list[int], list[int]]:
    cut = int(len(ids) * (1 - val_frac))
    return ids[:cut], ids[cut:]


def write_report(rep: DatasetReport, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep.as_dict(), indent=2))
