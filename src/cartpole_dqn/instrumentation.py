"""Non-invasive training diagnostics (Phase 10B).

Design goals:
- No change to Bellman math, optimizer, replay sampling, epsilon schedule, or architecture.
- No RNG consumption.
- No model/optimizer/replay mutation by diagnostic reads.
- Configurable; default off in trainer.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cartpole_dqn.utils import ensure_dir, utc_now_iso


@dataclass
class InstrumentationConfig:
    enabled: bool = False
    output_dir: str = "experiments/raw/phase10"
    run_name: str = "instrumented_run"
    log_interval_updates: int = 1  # record every Nth optimizer update
    log_interval_episodes: int = 1
    save_update_records: bool = True
    save_episode_summaries: bool = True
    save_target_sync_events: bool = True
    save_eval_episode_records: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> InstrumentationConfig:
        if not data:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass
class InstrumentationWriter:
    config: InstrumentationConfig
    run_dir: Path
    update_records_path: Path
    episode_summaries_path: Path
    target_sync_events_path: Path
    eval_episode_records_path: Path
    manifest_path: Path
    _update_count_written: int = 0
    _episode_count_written: int = 0
    _sync_count_written: int = 0
    _eval_count_written: int = 0

    @classmethod
    def create(cls, config: InstrumentationConfig) -> InstrumentationWriter:
        run_dir = ensure_dir(Path(config.output_dir) / config.run_name)
        writer = cls(
            config=config,
            run_dir=run_dir,
            update_records_path=run_dir / "update_records.jsonl",
            episode_summaries_path=run_dir / "episode_summaries.jsonl",
            target_sync_events_path=run_dir / "target_sync_events.jsonl",
            eval_episode_records_path=run_dir / "eval_episode_records.jsonl",
            manifest_path=run_dir / "instrumentation_manifest.json",
        )
        writer._write_manifest()
        return writer

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        ensure_dir(path.parent)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _write_manifest(self) -> None:
        manifest = {
            "schema_version": 1,
            "created_at_utc": utc_now_iso(),
            "config": asdict(self.config),
            "files": {
                "update_records": self.update_records_path.name,
                "episode_summaries": self.episode_summaries_path.name,
                "target_sync_events": self.target_sync_events_path.name,
                "eval_episode_records": self.eval_episode_records_path.name,
            },
            "metric_sampling": {
                "update_records": f"every {self.config.log_interval_updates} optimizer update(s) when enabled",
                "episode_summaries": f"every {self.config.log_interval_episodes} episode(s) when enabled",
                "target_sync_events": "every target-network synchronization event when enabled",
                "eval_episode_records": "every evaluation episode when evaluation runs and enabled",
            },
            "notes": [
                "Diagnostics are observational only; they do not alter learning math/RNG/sampling order.",
                "Per-update diagnostics are computed from tensors already produced by the update unless explicitly stated.",
                "Online-target parameter distance is computed as L2 distance over parameter tensors (read-only).",
            ],
        }
        ensure_dir(self.manifest_path.parent)
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
            f.write("\n")

    def maybe_write_update(self, update_index: int, record: dict[str, Any]) -> None:
        if not (self.config.enabled and self.config.save_update_records):
            return
        interval = max(1, int(self.config.log_interval_updates))
        if update_index % interval != 0:
            return
        self._append_jsonl(self.update_records_path, record)
        self._update_count_written += 1

    def maybe_write_episode(self, episode: int, record: dict[str, Any]) -> None:
        if not (self.config.enabled and self.config.save_episode_summaries):
            return
        interval = max(1, int(self.config.log_interval_episodes))
        if episode % interval != 0:
            return
        self._append_jsonl(self.episode_summaries_path, record)
        self._episode_count_written += 1

    def write_target_sync(self, record: dict[str, Any]) -> None:
        if not (self.config.enabled and self.config.save_target_sync_events):
            return
        self._append_jsonl(self.target_sync_events_path, record)
        self._sync_count_written += 1

    def write_eval_episodes(self, records: list[dict[str, Any]]) -> None:
        if not (self.config.enabled and self.config.save_eval_episode_records):
            return
        for record in records:
            self._append_jsonl(self.eval_episode_records_path, record)
            self._eval_count_written += 1

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "run_dir": str(self.run_dir),
            "update_records_written": self._update_count_written,
            "episode_summaries_written": self._episode_count_written,
            "target_sync_events_written": self._sync_count_written,
            "eval_episode_records_written": self._eval_count_written,
            "manifest_path": str(self.manifest_path),
        }
