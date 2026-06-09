"""Data processor for combining and cleaning collected Kinyarwanda data."""

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class DataProcessor:
    """Processes and cleans collected Kinyarwanda data for training."""

    def __init__(self, raw_dir: str, processed_dir: str):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_jsonl(self, filepath: Path) -> list[dict[str, Any]]:
        """Load a JSONL file."""
        data = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    def clean_text(self, text: str) -> str:
        """Clean and normalize Kinyarwanda text."""
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"http\S+|www\.\S+", "", text)
        text = re.sub(r"\S+@\S+\.\S+", "", text)
        text = re.sub(r"[^\w\s.,;:!?'\-àáâãäåèéêëìíîïòóôõöùúûüýÿçñœæ]", " ", text)
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        
        if len(text) < 20:
            return ""
        
        return text

    def deduplicate(self, texts: list[str]) -> list[str]:
        """Remove duplicate texts."""
        seen = set()
        unique = []
        
        for text in texts:
            normalized = text.lower().strip()
            if normalized not in seen:
                seen.add(normalized)
                unique.append(text)
        
        return unique

    def create_training_format(self, texts: list[str]) -> list[dict[str, str]]:
        """Create training format for language modeling."""
        training_data = []
        
        for text in texts:
            if text and len(text) > 50:
                training_data.append({"text": text})
        
        return training_data

    def create_instruction_format(self, data: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Create instruction-following format."""
        formatted = []
        
        for item in data:
            if "instruction" in item and "output" in item:
                formatted.append({
                    "instruction": item["instruction"],
                    "input": item.get("input", ""),
                    "output": item["output"],
                })
            elif "question" in item and "answer" in item:
                formatted.append({
                    "instruction": item["question"],
                    "input": "",
                    "output": item["answer"],
                })
            elif "prompt" in item and "response" in item:
                formatted.append({
                    "instruction": item["prompt"],
                    "input": "",
                    "output": item["response"],
                })
        
        return formatted

    def create_chat_format(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Create chat/conversation format."""
        formatted = []
        
        for item in data:
            if "messages" in item:
                formatted.append({"messages": item["messages"]})
            elif "conversation" in item:
                formatted.append({"messages": item["conversation"]})
            elif "input" in item and "output" in item:
                messages = [
                    {"role": "user", "content": item["input"]},
                    {"role": "assistant", "content": item["output"]},
                ]
                formatted.append({"messages": messages})
        
        return formatted

    def process_all(self) -> dict[str, Any]:
        """Process all collected data."""
        logger.info("Processing collected data...")
        
        all_texts = []
        all_instruction_data = []
        all_chat_data = []
        
        for jsonl_file in self.raw_dir.glob("*.jsonl"):
            logger.info(f"Processing {jsonl_file.name}...")
            
            data = self.load_jsonl(jsonl_file)
            
            for item in data:
                text = self._extract_text(item)
                if text:
                    cleaned = self.clean_text(text)
                    if cleaned:
                        all_texts.append(cleaned)
                
                if self._is_instruction(item):
                    all_instruction_data.append(item)
                
                if self._is_chat(item):
                    all_chat_data.append(item)
        
        logger.info(f"Raw texts: {len(all_texts)}")
        all_texts = self.deduplicate(all_texts)
        logger.info(f"After deduplication: {len(all_texts)}")
        
        training_data = self.create_training_format(all_texts)
        training_path = self.processed_dir / "training_data.jsonl"
        with open(training_path, "w", encoding="utf-8") as f:
            for item in training_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        
        instruction_data = self.create_instruction_format(all_instruction_data)
        instruction_path = self.processed_dir / "instruction_data.jsonl"
        with open(instruction_path, "w", encoding="utf-8") as f:
            for item in instruction_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        
        chat_data = self.create_chat_format(all_chat_data)
        chat_path = self.processed_dir / "chat_data.jsonl"
        with open(chat_path, "w", encoding="utf-8") as f:
            for item in chat_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        
        summary = {
            "total_texts": len(all_texts),
            "total_instruction": len(instruction_data),
            "total_chat": len(chat_data),
            "output_files": {
                "training": str(training_path),
                "instruction": str(instruction_path),
                "chat": str(chat_path),
            },
        }
        
        summary_path = self.processed_dir / "processing_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Processing complete: {summary}")
        return summary

    def _extract_text(self, item: dict[str, Any]) -> str | None:
        """Extract text from a data item."""
        for key in ["text", "content", "article", "document", "body"]:
            if key in item and isinstance(item[key], str):
                return item[key]
        
        for key in item:
            if isinstance(item[key], str) and len(item[key]) > 100:
                return item[key]
        
        return None

    def _is_instruction(self, item: dict[str, Any]) -> bool:
        """Check if item is instruction-following data."""
        instruction_keys = ["instruction", "question", "prompt", "input"]
        return any(key in item for key in instruction_keys)

    def _is_chat(self, item: dict[str, Any]) -> bool:
        """Check if item is chat/conversation data."""
        chat_keys = ["messages", "conversation", "chat", "dialogue"]
        return any(key in item for key in chat_keys)
