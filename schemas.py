"""Input and output contracts for vulnerability detection.

INPUT JSON (what we send to the detector):
    {
      "file": "app/db.py",
      "functions": [
        {
          "name": "get_user",
          "start_line": 10,
          "end_line": 14,
          "code": "def get_user(conn, uid):\\n    q = 'SELECT * FROM users WHERE id=' + uid\\n    ..."
        }
      ]
    }

OUTPUT JSON (what the detector must return):
    {
      "findings": [
        {
          "function": "get_user",
          "vulnerabilities": [
            {"type": "sql_injection", "line_numbers": [11, 12]}
          ]
        }
      ]
    }

A function with no issues has an empty "vulnerabilities" list. Line numbers are
absolute (file-level) and must fall inside the function's start_line..end_line.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SchemaError(ValueError):
    """Raised when JSON does not match the contract."""


class VulnerabilityType(str, Enum):
    SQL_INJECTION = "sql_injection"
    COMMAND_INJECTION = "command_injection"
    XSS = "xss"
    PATH_TRAVERSAL = "path_traversal"
    SSRF = "ssrf"
    INSECURE_DESERIALIZATION = "insecure_deserialization"
    HARDCODED_SECRET = "hardcoded_secret"
    WEAK_CRYPTO = "weak_crypto"
    BROKEN_AUTH = "broken_auth"
    BUFFER_OVERFLOW = "buffer_overflow"
    RACE_CONDITION = "race_condition"
    OTHER = "other"


def _require(d: Any, key: str, typ: type | tuple, ctx: str) -> Any:
    if not isinstance(d, dict):
        raise SchemaError(f"{ctx}: expected object, got {type(d).__name__}")
    if key not in d:
        raise SchemaError(f"{ctx}: missing required field '{key}'")
    v = d[key]
    # bool is a subclass of int; never accept it as a number
    if isinstance(v, bool) or not isinstance(v, typ):
        raise SchemaError(f"{ctx}.{key}: expected {typ}, got {type(v).__name__}")
    return v


# ---------------------------------------------------------------- input ----

@dataclass
class FunctionInput:
    name: str
    start_line: int
    end_line: int
    code: str

    def __post_init__(self) -> None:
        if self.start_line < 1 or self.end_line < self.start_line:
            raise SchemaError(
                f"function '{self.name}': invalid line range {self.start_line}-{self.end_line}"
            )

    @classmethod
    def from_dict(cls, d: dict) -> "FunctionInput":
        ctx = "function"
        return cls(
            name=_require(d, "name", str, ctx),
            start_line=_require(d, "start_line", int, ctx),
            end_line=_require(d, "end_line", int, ctx),
            code=_require(d, "code", str, ctx),
        )


@dataclass
class AnalysisRequest:
    file: str
    functions: list[FunctionInput] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisRequest":
        funcs = _require(d, "functions", list, "request")
        return cls(
            file=_require(d, "file", str, "request"),
            functions=[FunctionInput.from_dict(f) for f in funcs],
        )

    @classmethod
    def from_json(cls, s: str) -> "AnalysisRequest":
        try:
            return cls.from_dict(json.loads(s))
        except json.JSONDecodeError as e:
            raise SchemaError(f"invalid JSON: {e}") from e

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# --------------------------------------------------------------- output ----

@dataclass
class Vulnerability:
    type: VulnerabilityType
    line_numbers: list[int]

    @classmethod
    def from_dict(cls, d: dict) -> "Vulnerability":
        ctx = "vulnerability"
        raw_type = _require(d, "type", str, ctx)
        try:
            vtype = VulnerabilityType(raw_type)
        except ValueError:
            # Unknown kinds from the model degrade to OTHER instead of failing the run.
            vtype = VulnerabilityType.OTHER
        lines = _require(d, "line_numbers", list, ctx)
        if not lines:
            raise SchemaError(f"{ctx}.line_numbers: must not be empty")
        for n in lines:
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise SchemaError(f"{ctx}.line_numbers: invalid line number {n!r}")
        return cls(type=vtype, line_numbers=sorted(set(lines)))


@dataclass
class FunctionFinding:
    function: str
    vulnerabilities: list[Vulnerability] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "FunctionFinding":
        vulns = _require(d, "vulnerabilities", list, "finding")
        return cls(
            function=_require(d, "function", str, "finding"),
            vulnerabilities=[Vulnerability.from_dict(v) for v in vulns],
        )


@dataclass
class AnalysisResult:
    findings: list[FunctionFinding] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisResult":
        items = _require(d, "findings", list, "result")
        return cls(findings=[FunctionFinding.from_dict(f) for f in items])

    @classmethod
    def from_json(cls, s: str) -> "AnalysisResult":
        try:
            return cls.from_dict(json.loads(s))
        except json.JSONDecodeError as e:
            raise SchemaError(f"invalid JSON: {e}") from e

    def to_dict(self) -> dict:
        # asdict keeps Enum members; convert to plain values for JSON.
        return json.loads(json.dumps(asdict(self), default=lambda o: o.value))

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def validate_against(self, request: AnalysisRequest) -> None:
        """Check findings refer to real functions and in-range lines."""
        ranges = {f.name: (f.start_line, f.end_line) for f in request.functions}
        for finding in self.findings:
            if finding.function not in ranges:
                raise SchemaError(f"finding refers to unknown function '{finding.function}'")
            lo, hi = ranges[finding.function]
            for v in finding.vulnerabilities:
                for n in v.line_numbers:
                    if not lo <= n <= hi:
                        raise SchemaError(
                            f"'{finding.function}': line {n} outside function range {lo}-{hi}"
                        )


if __name__ == "__main__":
    req = AnalysisRequest(
        file="app/db.py",
        functions=[
            FunctionInput(
                "get_user", 10, 13,
                "def get_user(conn, uid):\n    q = 'SELECT * FROM users WHERE id=' + uid\n"
                "    cur = conn.execute(q)\n    return cur.fetchone()",
            )
        ],
    )
    print("INPUT:\n" + req.to_json())
    assert AnalysisRequest.from_json(req.to_json()) == req

    out = AnalysisResult.from_json(
        '{"findings":[{"function":"get_user","vulnerabilities":'
        '[{"type":"sql_injection","line_numbers":[11,12]}]}]}'
    )
    out.validate_against(req)
    print("\nOUTPUT:\n" + out.to_json())

    for bad in (
        '{"findings":[{"function":"get_user","vulnerabilities":[{"type":"xss","line_numbers":[99]}]}]}',
        '{"findings":[{"function":"nope","vulnerabilities":[]}]}',
    ):
        try:
            AnalysisResult.from_json(bad).validate_against(req)
        except SchemaError as e:
            print(f"\nrejected as expected: {e}")
