"""Huggingface dataset collector for Kinyarwanda data."""

import json
import logging
from pathlib import Path
from typing import Any

from datasets import load_dataset

logger = logging.getLogger(__name__)


class HuggingfaceCollector:
    """Collects Kinyarwanda datasets from Huggingface."""

    def __init__(self, output_dir: str, config: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.datasets_info: list[dict[str, Any]] = []

    def collect_dataset(self, dataset_config: dict[str, str]) -> dict[str, Any]:
        """Download and save a single dataset."""
        name = dataset_config["name"]
        split = dataset_config.get("split", "train")
        
        logger.info(f"Collecting dataset: {name} (split: {split})")
        
        try:
            dataset = load_dataset(name, split=split, trust_remote_code=True)
            
            safe_name = name.replace("/", "_")
            output_path = self.output_dir / f"{safe_name}.jsonl"
            
            with open(output_path, "w", encoding="utf-8") as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
            info = {
                "name": name,
                "split": split,
                "rows": len(dataset),
                "columns": list(dataset.column_names),
                "output_path": str(output_path),
                "description": dataset_config.get("description", ""),
                "status": "success",
            }
            
            logger.info(f"  Saved {len(dataset)} rows to {output_path}")
            self.datasets_info.append(info)
            return info
            
        except Exception as e:
            logger.error(f"  Failed to collect {name}: {e}")
            info = {
                "name": name,
                "split": split,
                "status": "failed",
                "error": str(e),
                "description": dataset_config.get("description", ""),
            }
            self.datasets_info.append(info)
            return info

    def collect_all(self) -> list[dict[str, Any]]:
        """Collect all configured datasets."""
        datasets_config = self.config.get("huggingface", {}).get("datasets", [])
        
        logger.info(f"Collecting {len(datasets_config)} datasets from Huggingface...")
        
        for dataset_config in datasets_config:
            self.collect_dataset(dataset_config)
        
        summary_path = self.output_dir / "huggingface_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(self.datasets_info, f, indent=2, ensure_ascii=False)
        
        successful = sum(1 for d in self.datasets_info if d["status"] == "success")
        failed = sum(1 for d in self.datasets_info if d["status"] == "failed")
        total_rows = sum(d.get("rows", 0) for d in self.datasets_info if d["status"] == "success")
        
        logger.info(f"Collection complete: {successful} succeeded, {failed} failed, {total_rows} total rows")
        
        return self.datasets_info

    def get_text_samples(self, max_samples: int = 1000) -> list[str]:
        """Extract text samples from all collected datasets."""
        texts = []
        
        for info in self.datasets_info:
            if info["status"] != "success":
                continue
            
            output_path = Path(info["output_path"])
            if not output_path.exists():
                continue
            
            with open(output_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= max_samples:
                        break
                    
                    item = json.loads(line)
                    
                    text = self._extract_text(item)
                    if text:
                        texts.append(text)
        
        return texts

    def _extract_text(self, item: dict[str, Any]) -> str | None:
        """Extract text content from a dataset item."""
        text_keys = ["text", "content", "sentence", "document", "paragraph", "translation"]
        
        for key in text_keys:
            if key in item:
                value = item[key]
                if isinstance(value, str):
                    return value
                elif isinstance(value, dict):
                    for subkey in ["rw", "rwanda", "kinyarwanda"]:
                        if subkey in value:
                            return value[subkey]
        
        for key in item:
            if isinstance(item[key], str) and len(item[key]) > 50:
                return item[key]
        
        return None
