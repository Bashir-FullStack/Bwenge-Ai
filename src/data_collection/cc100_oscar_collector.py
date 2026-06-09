"""CC-100 and OSCAR massive monolingual corpus collector."""

import json
import logging
from pathlib import Path
from typing import Any

from datasets import load_dataset

logger = logging.getLogger(__name__)


class CC100OSCARCollector:
    """Collects massive monolingual corpora from CC-100 and OSCAR."""

    def __init__(self, output_dir: str, config: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config

    def collect_cc100(self, language: str = "rw", max_rows: int | None = None) -> dict[str, Any]:
        """Collect CC-100 data for a specific language."""
        logger.info(f"Collecting CC-100 for language: {language}")

        try:
            dataset = load_dataset("statmt/cc100", language, split="train", trust_remote_code=True, streaming=True)

            output_path = self.output_dir / f"cc100_{language}.jsonl"

            count = 0
            with open(output_path, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1
                    if max_rows and count >= max_rows:
                        break
                    if count % 100000 == 0:
                        logger.info(f"  CC-100 {language}: {count} rows...")

            return {
                "name": f"cc100_{language}",
                "language": language,
                "rows": count,
                "output_path": str(output_path),
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Failed to collect CC-100 {language}: {e}")
            return {"name": f"cc100_{language}", "status": "failed", "error": str(e)}

    def collect_oscar(self, language: str = "rw", max_rows: int | None = None) -> dict[str, Any]:
        """Collect OSCAR data for a specific language."""
        logger.info(f"Collecting OSCAR for language: {language}")

        try:
            dataset = load_dataset("oscar-corpus/OSCAR-2201", language, split="train", trust_remote_code=True, streaming=True)

            output_path = self.output_dir / f"oscar_{language}.jsonl"

            count = 0
            with open(output_path, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1
                    if max_rows and count >= max_rows:
                        break
                    if count % 100000 == 0:
                        logger.info(f"  OSCAR {language}: {count} rows...")

            return {
                "name": f"oscar_{language}",
                "language": language,
                "rows": count,
                "output_path": str(output_path),
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Failed to collect OSCAR {language}: {e}")
            return {"name": f"oscar_{language}", "status": "failed", "error": str(e)}

    def collect_all(self, languages: list[str] | None = None) -> list[dict[str, Any]]:
        """Collect all configured monolingual corpora."""
        if languages is None:
            languages = ["rw"]

        results = []

        for lang in languages:
            results.append(self.collect_cc100(lang))
            results.append(self.collect_oscar(lang))

        summary = {
            "total": len(results),
            "successful": sum(1 for r in results if r["status"] == "success"),
            "total_rows": sum(r.get("rows", 0) for r in results if r["status"] == "success"),
        }

        summary_path = self.output_dir / "cc100_oscar_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"CC-100/OSCAR collection: {summary}")
        return results
