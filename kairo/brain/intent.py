"""Intent + requirement extraction.

Deterministic, testable classification that works with zero model support, plus an
optional model-assisted path for nuance when a capable model is attached. The
deterministic layer is the floor: KAIRO must still route work correctly even when
its strongest model is unavailable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# intent -> (verb patterns, object patterns, weight)
INTENT_PATTERNS: dict[str, list[str]] = {
    "build_project": [
        r"\b(build|create|make|generate|scaffold|start|develop|code up)\b.{0,40}\b"
        r"(website|site|page|app|application|api|service|game|dashboard|tool|cli|script|project|report|portfolio|landing|calculator)\b",
        r"\b(build|create|make) me\b", r"\bi (want|need) (a|an)\b.{0,30}\b(app|site|website|game|tool|api)\b",
    ],
    "modify_code": [
        r"\b(fix|change|update|refactor|improve|optimi[sz]e|rename|add|remove|repair|debug|"
        r"make .{0,20}(faster|better|professional|responsive|cleaner))\b",
        r"\bwhy (is|does) .{0,30}(fail|break|error)\b",
    ],
    "preview_control": [
        r"\b(start|launch|open|run|restart|stop|kill)\b.{0,26}\bpreview\b",
        r"\b(start|restart|stop)\b.{0,20}\b(dev )?server\b",
    ],
    "inspect_code": [
        r"\b(read|open|show|inspect|explain|look at|tell me about)\b.{0,30}\b[\w\-/]+\.(py|js|ts|html|css|json|md|txt)\b",
        r"\bwhat does\b.{0,30}\.(py|js|ts)\b.{0,20}\bdo\b",
    ],
    "run_tests": [
        r"\b(run|execute|rerun)\b.{0,26}\b(tests?|pytest|suite)\b",
        r"\b(tests?|suite)\b.{0,16}\b(pass|fail|run)\b",
    ],
    "run_command": [
        r"^\s*(run|execute|start)\b.{0,30}\b(command|script|tests?|server|python)\b",
        r"^\s*(pip|npm|python|node|bash|ls|cat|git)\s+\S+",
    ],
    "research": [
        r"\b(research|investigate|find out|look up|compare|summari[sz]e .{0,20}(sources|articles|papers)|"
        r"what is the latest|gather information|cite)\b",
        r"\bhttps?://\S+",
    ],
    "analyze_data": [
        r"\b(analy[sz]e|crunch|statistics|trend|dataset|csv|chart|insight|forecast)\b",
    ],
    "train_model": [
        r"\b(train|fine-?tune|lora|qlora|retrain)\b.{0,30}\b(model|adapter|weights|kairo)\b",
    ],
    "evaluate": [
        r"\b(benchmark|evaluate|score|test .{0,20}(model|capabilit)|measure)\b",
    ],
    "memory": [
        r"\b(remember|don'?t forget|note that|my preference|store this)\b",
        r"\b(forget|delete .{0,20}memory)\b",
    ],
    "explain": [
        r"^\s*(what|why|how|who|when|explain|describe|tell me)\b",
    ],
}

KIND_HINTS = [
    (r"\b(game|playable|arcade|puzzle|platformer)\b", "html5_game"),
    (r"\b(api|backend|rest|endpoint|microservice|fastapi)\b", "fastapi_service"),
    (r"\b(dashboard|report|analytics|chart|visuali[sz]ation|metrics)\b", "data_report"),
    (r"\b(cli|command[- ]line|script|automation|tool)\b", "python_cli"),
    (r"\b(website|landing|portfolio|page|site|blog|storefront)\b", "static_web"),
]

CONSTRAINT_HINTS = {
    "responsive": r"\b(mobile|responsive|phone)\b",
    "no_dependencies": r"\b(no|without) (external )?(dependencies|packages|libs)\b",
    "tests_required": r"\b(with )?tests?\b",
    "preview_required": r"\b(preview|playable|run it|show me)\b",
    "dark_theme": r"\b(dark|premium|professional)\b",
}


@dataclass
class Intent:
    kind: str
    confidence: float
    goal: str
    project_kind: str = ""
    constraints: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str = ""
    title: str = ""

    def as_dict(self) -> dict:
        return {"kind": self.kind, "confidence": round(self.confidence, 2),
                "goal": self.goal, "project_kind": self.project_kind,
                "constraints": self.constraints, "targets": self.targets,
                "needs_clarification": self.needs_clarification,
                "title": self.title}


def _title_from(text: str) -> str:
    """Derive a human project title from the request."""
    cleaned = re.sub(r"^\s*(please\s+)?(can you\s+)?(kairo[,\s]+)?", "", text.strip(),
                     flags=re.I)
    m = re.search(r"\b(?:build|create|make|generate|develop)\b\s+(?:me\s+)?(?:an|a|the)?\s*"
                  r"([\w\s\-']{3,60}?)(?:\s+(?:that|which|with|for|using|in)\b|[.!?]|$)",
                  cleaned, re.I)
    if m:
        candidate = m.group(1).strip(" .'\"")
        # A request often keeps going ("... and start the preview"); keep the noun phrase.
        candidate = re.split(r"\s+(?:and|then|so that|plus)\s+", candidate, maxsplit=1)[0]
        candidate = re.sub(r"^(?:a|an|the)\s+", "", candidate, flags=re.I)
        candidate = re.sub(r"\b(please|now|quickly|asap)\b", "", candidate, flags=re.I).strip()
        if candidate:
            return candidate[:60].title()
    words = [w for w in re.findall(r"[A-Za-z0-9']+", text) if len(w) > 2][:5]
    return (" ".join(words).title() or "KAIRO Project")[:60]


def detect(text: str) -> Intent:
    t = (text or "").strip()
    low = t.lower()
    if not t:
        return Intent("chat", 0.0, t, title="Empty request")

    scores: dict[str, float] = {}
    for kind, patterns in INTENT_PATTERNS.items():
        hits = 0
        for pat in patterns:
            for m in re.finditer(pat, low, re.I | re.M):
                hits += 1 + min(len(m.group(0)) / 120.0, 0.5)
        if hits:
            scores[kind] = hits

    # A URL alone is research; a bare question is explain; otherwise chat.
    if re.fullmatch(r"\s*https?://\S+\s*", low):
        scores = {"research": 2.0}
    if not scores:
        scores = {"explain": 1.0} if low.endswith("?") else {"chat": 0.6}

    # Precedence: build > modify > train/evaluate > research > analyze > run > memory > explain
    precedence = ["build_project", "train_model", "modify_code", "evaluate", "preview_control",
                  "run_tests", "inspect_code", "research", "analyze_data", "run_command",
                  "memory", "explain", "chat"]
    best = max(scores.items(), key=lambda kv: (kv[1], -precedence.index(kv[0])
                                               if kv[0] in precedence else -99))
    kind, score = best
    confidence = min(1.0, score / 3.0)

    project_kind = ""
    for pat, k in KIND_HINTS:
        if re.search(pat, low):
            project_kind = k
            break
    if kind == "build_project" and not project_kind:
        project_kind = "static_web"

    constraints = [name for name, pat in CONSTRAINT_HINTS.items() if re.search(pat, low)]
    targets = re.findall(r"[\w\-/]+\.(?:py|js|ts|html|css|json|md|txt|csv)", t)

    # A bare "build / make / create" is a building request that lacks an object:
    # route it to build_project and ask one focused question instead of chatting.
    if kind in ("chat", "explain") and re.match(
            r"^\s*(please\s+)?(build|create|make|generate|develop)\b", low) \
            and len(re.findall(r"[A-Za-z']+", t)) <= 4:
        kind, confidence = "build_project", 0.6
        project_kind = project_kind or "static_web"

    intent = Intent(kind=kind, confidence=confidence, goal=t, project_kind=project_kind,
                    constraints=constraints, targets=targets, title=_title_from(t))

    # Ask for clarification only when the request is genuinely under-specified.
    if kind == "build_project":
        vague = len(re.findall(r"[A-Za-z']+", t)) <= 3 and not re.search(
            r"\b(website|site|game|api|app|cli|report|dashboard)\b", low)
        if vague:
            intent.needs_clarification = True
            intent.clarification_question = (
                "I can build that — what should it be? For example a website, a Python CLI "
                "tool, an API service, a playable game, or a data report.")
    return intent
