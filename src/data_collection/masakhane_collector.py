"""Masakhane benchmark datasets collector."""

import json
import logging
from pathlib import Path
from typing import Any

from datasets import load_dataset

logger = logging.getLogger(__name__)


class MasakhaneCollector:
    """Collects Masakhane benchmark datasets with Kinyarwanda subsets."""

    def __init__(self, output_dir: str, config: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config

    def collect_dataset(self, name: str, split: str = "train", language: str | None = None) -> dict[str, Any]:
        """Download and save a Masakhane dataset."""
        logger.info(f"Collecting Masakhane dataset: {name}")

        try:
            kwargs = {"split": split, "trust_remote_code": True}
            if language:
                kwargs["name"] = language

            dataset = load_dataset(name, **kwargs)

            safe_name = name.replace("/", "_")
            output_path = self.output_dir / f"{safe_name}.jsonl"

            count = 0
            with open(output_path, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1

            return {
                "name": name,
                "split": split,
                "rows": count,
                "output_path": str(output_path),
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Failed to collect {name}: {e}")
            return {"name": name, "status": "failed", "error": str(e)}

    def collect_all(self) -> list[dict[str, Any]]:
        """Collect all Masakhane benchmarks."""
        datasets_to_collect = [
            ("masakhane/afrixnli", "train", None),
            ("masakhane/afrimmlu", "test", None),
            ("masakhane/InjongoIntent", "train", None),
            ("masakhane/afrimgsm", "train", None),
            ("masakhane/AfriADR", "train", None),
            ("masakhane/uhura-arc-easy", "test", None),
            ("masakhane/uhura-truthfulqa", "test", None),
            ("masakhane/mafand", "train", None),
            ("masakhane/afrisenti", "train", None),
            ("facebook/flores", "dev", None),
            ("openlanguagedata/flores_plus", "dev", None),
        ]

        results = []
        for name, split, lang in datasets_to_collect:
            result = self.collect_dataset(name, split, lang)
            results.append(result)

        summary = {
            "total": len(results),
            "successful": sum(1 for r in results if r["status"] == "success"),
            "total_rows": sum(r.get("rows", 0) for r in results if r["status"] == "success"),
        }

        summary_path = self.output_dir / "masakhane_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Masakhane collection: {summary}")
        return results
