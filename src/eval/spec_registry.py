"""시도한 모든 백테스트 스펙 자동 기록 레지스트리 (`spec_registry`).

연구 설계서 p.8~9, p.12 원칙:
- Deflated Sharpe Ratio(DSR) 계산에 총 시도 횟수 N이 필수이며, 발표장에서
  "몇 가지 스펙을 돌렸는가"는 반드시 나오는 질문이므로 처음부터 자동 기록.
- 통제변수 세트, 타깃, 기간, 비용 배수, Reddit 포함 여부, 변종(raw/masked), 샤프를 영구 저장.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class SpecRegistry:
    """`spec_registry.parquet` 및 `spec_registry.jsonl` 영구 자동 로거."""

    def __init__(self, registry_dir: Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.registry_dir / "spec_registry.jsonl"
        self.parquet_path = self.registry_dir / "spec_registry.parquet"

    def load(self) -> pd.DataFrame:
        if self.parquet_path.exists():
            return pd.read_parquet(self.parquet_path)
        if self.jsonl_path.exists():
            records = [
                json.loads(line)
                for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return pd.DataFrame(records)
        return pd.DataFrame()

    def count_trials(
        self,
        *,
        strategy: str | None = None,
        stage: str | None = None,
    ) -> int:
        """DSR 계산에 투입할 누적 시도 횟수 N을 반환합니다."""
        df = self.load()
        if df.empty:
            return 0
        if strategy is not None and "strategy" in df.columns:
            df = df[df["strategy"] == strategy]
        if stage is not None and "stage" in df.columns:
            df = df[df["stage"] == stage]
        return int(len(df))

    def log_spec(
        self,
        *,
        stage: str,
        strategy: str,
        model_version: str,
        variant: str,
        section: str,
        include_reddit: bool,
        target: str,
        period_start: str,
        period_end: str,
        cost_mult: float,
        controls: list[str] | tuple[str, ...],
        params: dict[str, Any],
        n_events: int,
        gross_sharpe: float,
        net_sharpe: float,
        dsr_z: float,
        dsr_prob: float,
        net_mean_ret: float,
        t_stat: float | None = None,
        p_value: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """백테스트 1회 시도를 스펙 레지스트리에 기록하고 생성된 레코드를 반환합니다."""
        ts = datetime.now(timezone.utc).isoformat()
        payload_for_hash = {
            "stage": stage,
            "strategy": strategy,
            "model_version": model_version,
            "variant": variant,
            "section": section,
            "include_reddit": bool(include_reddit),
            "target": target,
            "period_start": period_start,
            "period_end": period_end,
            "cost_mult": float(cost_mult),
            "controls": list(controls),
            "params": params,
        }
        spec_hash = hashlib.sha256(
            json.dumps(payload_for_hash, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:12]

        prev_n = self.count_trials()
        record: dict[str, Any] = {
            "trial_num": prev_n + 1,
            "spec_hash": spec_hash,
            "recorded_at_utc": ts,
            "stage": stage,
            "strategy": strategy,
            "model_version": model_version,
            "variant": variant,
            "section": section,
            "include_reddit": bool(include_reddit),
            "target": target,
            "period_start": period_start,
            "period_end": period_end,
            "cost_mult": float(cost_mult),
            "controls_json": json.dumps(list(controls), ensure_ascii=False),
            "params_json": json.dumps(params, sort_keys=True, ensure_ascii=False),
            "n_events": int(n_events),
            "gross_sharpe": float(gross_sharpe) if pd.notna(gross_sharpe) else None,
            "net_sharpe": float(net_sharpe) if pd.notna(net_sharpe) else None,
            "dsr_z": float(dsr_z) if pd.notna(dsr_z) else None,
            "dsr_prob": float(dsr_prob) if pd.notna(dsr_prob) else None,
            "net_mean_ret": float(net_mean_ret) if pd.notna(net_mean_ret) else None,
            "t_stat": float(t_stat) if (t_stat is not None and pd.notna(t_stat)) else None,
            "p_value": float(p_value) if (p_value is not None and pd.notna(p_value)) else None,
            "notes": notes,
        }

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # jsonl이 단일 진실 원천(SSOT)이므로 jsonl에서 전체를 읽어 parquet 동기화
        records = [
            json.loads(line)
            for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pd.DataFrame(records).to_parquet(self.parquet_path, index=False)
        return record
