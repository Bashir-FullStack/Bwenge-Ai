"""Parallel corpus collector for massive multilingual datasets."""

import json
import logging
from pathlib import Path
from typing import Any

from datasets import load_dataset

logger = logging.getLogger(__name__)


class ParallelCorpusCollector:
    """Collects parallel translation corpora from HuggingFace."""

    def __init__(self, output_dir: str, config: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config

    def collect_dataset(self, name: str, split: str = "train") -> dict[str, Any]:
        """Download and save a parallel dataset."""
        logger.info(f"Collecting parallel corpus: {name} (split: {split})")

        try:
            dataset = load_dataset(name, split=split, trust_remote_code=True, streaming=True)

            safe_name = name.replace("/", "_")
            output_path = self.output_dir / f"{safe_name}.jsonl"

            count = 0
            with open(output_path, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1
                    if count % 100000 == 0:
                        logger.info(f"  {name}: {count} rows collected...")

            return {
                "name": name,
                "split": split,
                "rows": count,
                "output_path": str(output_path),
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Failed to collect {name}: {e}")
            return {"name": name, "split": split, "status": "failed", "error": str(e)}

    def collect_all(self) -> list[dict[str, Any]]:
        """Collect all parallel corpora."""
        parallel_datasets = [
            "michsethowusu/french-kinyarwanda_sentence-pairs",
            "michsethowusu/afrikaans-kinyarwanda_sentence-pairs",
            "michsethowusu/kinyarwanda-zulu_sentence-pairs",
            "michsethowusu/amharic-kinyarwanda_sentence-pairs",
            "michsethowusu/kinyarwanda-tswana_sentence-pairs",
            "michsethowusu/ewe-kinyarwanda_sentence-pairs",
            "michsethowusu/bemba-kinyarwanda_sentence-pairs",
            "michsethowusu/dyula-kinyarwanda_sentence-pairs",
            "michsethowusu/akan-kinyarwanda_sentence-pairs",
            "michsethowusu/bambara-kinyarwanda_sentence-pairs",
            "michsethowusu/dinka-kinyarwanda_sentence-pairs",
            "michsethowusu/swahili-kinyarwanda_sentence-pairs",
            "michsethowusu/swahili-zulu_sentence-pairs",
            "michsethowusu/shona-zulu_sentence-pairs",
            "michsethowusu/xhosa-zulu_sentence-pairs",
            "michsethowusu/chichewa-zulu_sentence-pairs",
            "michsethowusu/igbo-zulu_sentence-pairs",
            "michsethowusu/hausa-chichewa_sentence-pairs",
            "michsethowusu/rundi-zulu_sentence-pairs",
        ]

        results = []
        for name in parallel_datasets:
            result = self.collect_dataset(name)
            results.append(result)

        summary = {
            "total_datasets": len(results),
            "successful": sum(1 for r in results if r["status"] == "success"),
            "total_rows": sum(r.get("rows", 0) for r in results if r["status"] == "success"),
        }

        summary_path = self.output_dir / "parallel_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Parallel corpus collection: {summary}")
        return results
