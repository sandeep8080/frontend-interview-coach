import time
from contextlib import contextmanager

LINE = "=" * 100


def banner(title: str) -> None:
    print("\n" + LINE)
    print(f"🚀 {title}")
    print(LINE)


def progress(current: int, total: int, label: str) -> None:
    print(f"   [{current}/{total}] {label}")


class Status:
    """Set `detail` inside the with-block to add a short result to the success line"""

    def __init__(self):
        self.detail = ""


@contextmanager
def status(label: str):
    """Prints ⏳ when a step starts, then ✅ or ❌ with the time it took.
    Errors are re-raised after the ❌ line, so tracebacks still show.

        with status("Embedding chunks") as step:
            ...
            step.detail = "281 vectors"
    """
    print(f"⏳ {label}...")
    step = Status()
    started = time.perf_counter()
    try:
        yield step
    except BaseException as error:
        elapsed = time.perf_counter() - started
        print(
            f"❌ {label} failed after {elapsed:.1f}s: {type(error).__name__}: {error}"
        )
        raise
    elapsed = time.perf_counter() - started
    detail = f" - {step.detail}" if step.detail else ""
    print(f"✅ {label} ({elapsed:.1f}s){detail}")
