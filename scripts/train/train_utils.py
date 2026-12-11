from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import time
from typing import Any, Iterator


class _Tee:
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)

    def fileno(self) -> int:
        return self.streams[0].fileno()


@contextmanager
def tee_to_log(path: Path, *, append: bool = False) -> Iterator[None]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8", buffering=1) as log:
        original_stdout, original_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(original_stdout, log), _Tee(original_stderr, log)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = original_stdout, original_stderr


class EpochProgress:
    def __init__(self, total_epochs: int, label: str) -> None:
        from tqdm.auto import tqdm

        self.total_epochs = max(1, int(total_epochs))
        self.label = label
        self.started = time.perf_counter()
        self.bar = tqdm(total=self.total_epochs, desc="Epoch", unit="epoch", dynamic_ncols=True)

    def on_yolo_epoch_end(self, trainer: Any) -> None:
        metrics = getattr(trainer, "metrics", {}) or {}
        loss = getattr(trainer, "loss_items", None)
        if loss is not None and hasattr(loss, "detach"):
            loss = loss.detach().float().mean().cpu().item()

        def metric(*names: str) -> float | None:
            for name in names:
                value = metrics.get(name)
                if value is not None:
                    try:
                        return float(value)
                    except (ValueError, TypeError):
                        continue
            return None

        optimizer = getattr(trainer, "optimizer", None)
        learning_rate = optimizer.param_groups[0]["lr"] if optimizer and optimizer.param_groups else None
        epoch = min(self.total_epochs, int(getattr(trainer, "epoch", 0)) + 1)
        self.update(epoch, loss=loss, metrics={
            "mAP50": metric("metrics/mAP50(B)", "metrics/mAP50"),
            "mAP50-95": metric("metrics/mAP50-95(B)", "metrics/mAP50-95"),
        }, lr=learning_rate)

    def update(
        self, epoch: int, *, loss: float | None, metrics: dict[str, float | None],
        lr: float | None,
    ) -> None:
        elapsed = max(0.0, time.perf_counter() - self.started)
        eta = elapsed / max(1, epoch) * max(0, self.total_epochs - epoch)
        values = {"loss": loss, **metrics, "lr": lr, "ETA_min": eta / 60}
        compact = " ".join(f"{key}={value:.4g}" for key, value in values.items() if value is not None)
        if epoch > int(self.bar.n):
            self.bar.update(epoch - int(self.bar.n))
        self.bar.set_postfix({key: f"{value:.3g}" for key, value in values.items() if value is not None})
        print(f"{self.label} Epoch {epoch}/{self.total_epochs} | {compact}", flush=True)

    def close(self) -> None:
        self.bar.close()


def resolve_output_dir(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(__file__).resolve().parents[2] / path).resolve()
