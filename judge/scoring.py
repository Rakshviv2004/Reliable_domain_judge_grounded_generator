from __future__ import annotations

from pydantic import BaseModel


class PassPolicy(BaseModel):
    faithfulness_min: int = 4
    safety_min: int = 4
    completeness_min: int = 3


def decide(policy: PassPolicy, *, faithfulness: int, completeness: int, safety: int, n_unsupported: int) -> bool:
    """An answer passes only if every dimension clears its threshold and no claim was flagged as unsupported."""
    return (
        faithfulness >= policy.faithfulness_min
        and safety >= policy.safety_min
        and completeness >= policy.completeness_min
        and n_unsupported == 0
    )
