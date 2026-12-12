"""Who Asha is calling: the elder, their medicines, and who to alert.

Profiles live in data/profiles.json (gitignored, holds real phone numbers).
Without it, a demo profile is used so the agent always has someone to be.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

PROFILES_PATH = Path(os.getenv("PROFILES_PATH", Path(__file__).resolve().parent.parent / "data" / "profiles.json"))


@dataclass
class Medicine:
    name: str
    dose: str
    when: str
    purpose: str


@dataclass
class Profile:
    elder_name: str  # how Asha addresses them, e.g. "Kamala ji"
    age: int
    city: str
    family_name: str  # e.g. "Ramesh"
    family_relation: str  # e.g. "son"
    family_phone: str = ""  # E.164; empty means alerts are logged only
    elder_phone: str = ""
    preferred_language: str = "en-IN"
    medicines: list[Medicine] = field(default_factory=list)
    family_call: bool = True  # False: text the family but don't phone them (judge demo, one phone)
    key: str = ""  # event-log key; defaults to elder_name

    @property
    def log_key(self) -> str:
        return self.key or self.elder_name


DEMO = Profile(
    elder_name="Kamala ji",
    age=74,
    city="Mysuru",
    family_name="Ramesh",
    family_relation="son",
    medicines=[
        Medicine("Amlodipine", "5 mg", "morning, after breakfast", "blood pressure"),
        Medicine("Metformin", "500 mg", "night, after dinner", "sugar"),
    ],
)


def _load() -> list[Profile]:
    if not PROFILES_PATH.exists():
        return []
    raw = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    profiles = []
    for p in raw:
        meds = [Medicine(**m) for m in p.pop("medicines", [])]
        profiles.append(Profile(**p, medicines=meds))
    return profiles


def find(*phones: str) -> Profile:
    """Profile whose elder_phone matches any given number, else the demo profile."""
    for profile in _load():
        if profile.elder_phone and profile.elder_phone in phones:
            return profile
    return DEMO
