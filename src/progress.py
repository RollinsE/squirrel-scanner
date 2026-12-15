"""Green tqdm progress bars for long dataset steps (no-op if tqdm is missing).

Set SQUIRREL_NO_PROGRESS=1 to switch them off, e.g. in automated logs.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, TypeVar

T = TypeVar("T")


def progress(iterable: Iterable[T], desc: str, total: Optional[int] = None, unit: str = "img") -> Iterable[T]:
    if os.environ.get("SQUIRREL_NO_PROGRESS"):
        return iterable
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, desc=desc, total=total, unit=unit, colour="green",
                dynamic_ncols=True, mininterval=0.5, leave=True)
