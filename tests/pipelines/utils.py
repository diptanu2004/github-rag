import json
import os
import time
import requests
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BenchmarkLoader:
    def __init__(self, filepath: str):
        self.filepath = filepath

    def load(self) -> Dict[str, Any]:
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"Benchmark file {self.filepath} not found.")
        with open(self.filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data

class CheckpointManager:
    def __init__(self, filepath: str):
        self.filepath = filepath

    def load(self) -> Optional[Dict[str, Any]]:
        if not os.path.exists(self.filepath):
            return None
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning("Checkpoint file corrupted. Starting fresh.")
            return None

    def save(self, current_question: str, completed: int, total: int, status: str):
        data = {
            "current_question": current_question,
            "completed": completed,
            "total": total,
            "status": status
        }
        with open(self.filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)

class ResultWriter:
    def __init__(self, filepath: str):
        self.filepath = filepath
        # Ensure it exists and is an array
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump([], f)

    def append(self, result: Dict[str, Any]):
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            data = []
            
        data.append(result)
        
        with open(self.filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)

    def get_completed_ids(self) -> List[str]:
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [item["question_id"] for item in data]
        except (json.JSONDecodeError, FileNotFoundError):
            return []

class ChatClient:
    def __init__(self, base_url: str, timeout: int = 60, retry_count: int = 3):
        self.base_url = base_url
        self.timeout = timeout
        self.retry_count = retry_count

    def ask(self, query: str, chat_id: str) -> Dict[str, Any]:
        payload = {
            "query": query,
            "chat_id": chat_id,
            "repo_ids": []
        }
        
        for attempt in range(self.retry_count):
            try:
                start_time = time.time()
                response = requests.post(f"{self.base_url.rstrip('/')}/chat/", json=payload, timeout=self.timeout)
                latency = time.time() - start_time
                
                resp_json = {}
                if response.status_code == 200:
                    resp_json = response.json()
                    
                return {
                    "http_status": response.status_code,
                    "latency": latency,
                    "response": resp_json.get("answer", response.text),
                    "retrieved_files": resp_json.get("selected_repos", []),  # Backend API currently doesn't return retrieved files in the response body outside of the state, but we capture what we can
                    "error": None if response.status_code == 200 else response.text
                }
            except requests.exceptions.RequestException as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt == self.retry_count - 1:
                    return {
                        "http_status": 500,
                        "latency": 0,
                        "response": "",
                        "error": str(e)
                    }
                time.sleep(2 ** attempt)  # Exponential backoff
