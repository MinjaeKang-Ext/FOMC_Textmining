"""로컬 Ollama LLM provider 및 배치 추출기 단위·통합 테스트."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from config import PROJECT_ROOT
from extract_llm_features import (
    TEXT_FEATURES_COLUMNS,
    append_checkpoint_row,
    extract_single_document,
    load_checkpoint,
    pack_paragraphs_into_chunks,
    parse_chunk_response,
    select_target_sections,
    write_llm_features_parquet,
)
from src.label.llm_runner import (
    LLMRunConfig,
    PromptRegistry,
    call_llm_json,
    get_ollama_model_digest,
    make_pinned_ollama_version,
)


class TestOllamaLLMIntegration(unittest.TestCase):
    def test_prompt_registry_allows_ollama_chunk_prompt(self) -> None:
        reg = PromptRegistry(PROJECT_ROOT / "prompts")
        text, digest = reg.load("ollama_chunk_extract_v1.txt")
        self.assertEqual(len(digest), 8)
        self.assertIn("l1_label", text)
        self.assertIn("rate_path", text)

        panel_txt, panel_digest = reg.load("agent_dispersion_panel_v1.txt")
        self.assertEqual(len(panel_digest), 8)
        self.assertIn("ANALYTICAL LENSES", panel_txt)

    def test_call_llm_json_ollama_payload_and_response(self) -> None:
        cfg = LLMRunConfig(
            provider="ollama",
            model_version="qwen2.5:7b-instruct",
            temperature=0.0,
            seed_n=1,
            base_seed=42,
            ollama_base_url="http://localhost:11434",
            num_ctx=4096,
            keep_alive="30m",
        )
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "message": {
                "content": json.dumps(
                    {
                        "l1_label": 1,
                        "l2_score": 0.5,
                        "channels": {
                            "rate_path": 0.6,
                            "growth": 0.0,
                            "inflation": 0.8,
                            "liquidity": 0.0,
                            "dollar": 0.0,
                            "fin_stability": 0.0,
                        },
                        "disagree_l3": 0.25,
                        "qshare_l4": 0.4,
                    }
                )
            }
        }
        fake_resp.raise_for_status.return_value = None

        with patch("src.label.llm_runner.requests.post", return_value=fake_resp) as mock_post:
            res = call_llm_json("Test prompt", cfg, seed=42)
            self.assertEqual(res["l1_label"], 1)
            self.assertEqual(res["l2_score"], 0.5)
            called_url = mock_post.call_args.args[0]
            called_json = mock_post.call_args.kwargs["json"]
            self.assertEqual(called_url, "http://localhost:11434/api/chat")
            self.assertEqual(called_json["model"], "qwen2.5:7b-instruct")
            self.assertEqual(called_json["format"], "json")
            self.assertFalse(called_json["stream"])
            self.assertEqual(called_json["options"]["temperature"], 0.0)
            self.assertEqual(called_json["options"]["seed"], 42)
            self.assertEqual(called_json["options"]["num_ctx"], 4096)
            self.assertEqual(called_json["keep_alive"], "30m")

    def test_get_ollama_model_digest_and_pinned_version(self) -> None:
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "models": [
                {"name": "qwen2.5:7b-instruct", "digest": "845dbda0ea48abcdef123456"},
            ]
        }
        fake_resp.raise_for_status.return_value = None
        with patch("src.label.llm_runner.requests.get", return_value=fake_resp):
            digest = get_ollama_model_digest("qwen2.5:7b-instruct")
        self.assertEqual(digest, "845dbda0ea48")
        self.assertEqual(
            make_pinned_ollama_version("qwen2.5:7b-instruct", digest),
            "ollama_qwen2.5-7b-instruct_845dbda0",
        )

    def test_pack_chunks_and_parse_clamping(self) -> None:
        paras = [f"Paragraph {i} " + ("x" * 100) for i in range(15)]
        chunks = pack_paragraphs_into_chunks(paras, max_chars=300, max_chunks=4)
        self.assertEqual(len(chunks), 4)

        parsed = parse_chunk_response(
            {
                "l1_label": 99,  # invalid -> fallback to l2_score (+1.0 => 1)
                "l2_score": 2.5,  # clamped to 1.0
                "channels": {"rate_path": -2.0, "inflation": 0.7},
                "disagree_l3": 1.5,
                "qshare_l4": None,
            }
        )
        self.assertEqual(parsed["l1_label"], 1)
        self.assertEqual(parsed["l2_score"], 1.0)
        self.assertEqual(parsed["channels"]["rate_path"], -1.0)
        self.assertEqual(parsed["channels"]["inflation"], 0.7)
        self.assertEqual(parsed["channels"]["growth"], 0.0)
        self.assertEqual(parsed["disagree_l3"], 1.0)
        self.assertIsNone(parsed["qshare_l4"])

    def test_extract_single_document_schema_checkpoint_and_parquet(self) -> None:
        reg = PromptRegistry(PROJECT_ROOT / "prompts")
        cfg = LLMRunConfig(provider="custom", model_version="qwen2.5:7b-instruct", temperature=0.0, seed_n=1)

        def mock_llm(prompt: str, config: LLMRunConfig, seed: int) -> str:
            if "ANALYTICAL LENSES" in prompt:
                return json.dumps(
                    {
                        "scores": {
                            "inflation_hawk": 0.7,
                            "labor_dove": -0.3,
                            "rate_path_strategist": 0.2,
                        }
                    }
                )
            if "stance_score" in prompt:
                return json.dumps({"agent_id": "a", "stance_score": 0.6 if "inflation_hawk" in prompt else -0.2})
            return json.dumps(
                {
                    "l1_label": 1,
                    "l2_score": 0.5,
                    "channels": {
                        "rate_path": 0.5,
                        "growth": 0.1,
                        "inflation": 0.8,
                        "liquidity": 0.0,
                        "dollar": 0.0,
                        "fin_stability": 0.0,
                    },
                    "disagree_l3": 0.4,
                    "qshare_l4": 0.5,
                }
            )

        row_minutes = extract_single_document(
            event_id="20240918_MINUTES",
            legacy_event_id="2024-09-18_minutes",
            event_type="MINUTES",
            event_date="2024-09-18",
            variant="masked",
            section="all",
            paragraphs=["Most participants noted inflation risks; however, some participants favored patience."],
            n_sent=12,
            registry=reg,
            config=cfg,
            model_version_tag="ollama_qwen2.5-7b-instruct_845dbda0",
            agent_personas=3,
            custom_fn=mock_llm,
        )
        row_stmt = extract_single_document(
            event_id="20240918_STMT",
            legacy_event_id="2024-09-18_decision",
            event_type="STMT",
            event_date="2024-09-18",
            variant="raw",
            section="all",
            paragraphs=["The Committee decided to maintain the target range."],
            n_sent=5,
            registry=reg,
            config=cfg,
            model_version_tag="ollama_qwen2.5-7b-instruct_845dbda0",
            agent_personas=0,
            custom_fn=mock_llm,
        )

        self.assertEqual(tuple(row_minutes.keys()), TEXT_FEATURES_COLUMNS)
        self.assertAlmostEqual(row_minutes["disagree_l3"], 0.4)
        self.assertAlmostEqual(row_minutes["qshare_l4"], 0.5)
        self.assertGreater(row_minutes["agent_disp"], 0.0)
        self.assertTrue(np.isnan(row_stmt["disagree_l3"]))
        self.assertTrue(np.isnan(row_stmt["qshare_l4"]))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.jsonl"
            out_pq = Path(tmp) / "llm_text_features.parquet"
            append_checkpoint_row(ckpt, row_minutes)
            append_checkpoint_row(ckpt, row_stmt)

            loaded = load_checkpoint(ckpt, "ollama_qwen2.5-7b-instruct_845dbda0")
            self.assertEqual(len(loaded), 2)
            self.assertIn(("20240918_MINUTES", "masked", "all"), loaded)

            df = write_llm_features_parquet(
                list(loaded.values()),
                out_pq,
                model_version_tag="ollama_qwen2.5-7b-instruct_845dbda0",
            )
            self.assertEqual(tuple(df.columns), TEXT_FEATURES_COLUMNS)
            self.assertEqual(len(df), 2)

    def test_select_target_sections_pilot_stratification(self) -> None:
        rows = [
            {
                "event_id": f"202001{i:02d}_STMT",
                "event_type": "STMT" if i % 2 == 0 else "SPEECH",
                "event_date": f"2020-01-{i+1:02d}",
                "section": "all",
                "text": "sample",
            }
            for i in range(20)
        ]
        sel = select_target_sections(pd.DataFrame(rows), scope="pilot", pilot_size=5)
        self.assertTrue((sel["event_type"] == "STMT").all())
        self.assertEqual(len(sel), 5)


if __name__ == "__main__":
    unittest.main()
