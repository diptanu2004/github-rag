import argparse
import os
import time
import logging
from datetime import datetime
from utils import BenchmarkLoader, CheckpointManager, ResultWriter, ChatClient

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Runner:
    def __init__(self, benchmark_path: str, backend_url: str, output_dir: str, delay: float = 2.0):
        self.benchmark_loader = BenchmarkLoader(benchmark_path)
        
        os.makedirs(output_dir, exist_ok=True)
        self.checkpoint_manager = CheckpointManager(os.path.join(output_dir, "checkpoint.json"))
        self.result_writer = ResultWriter(os.path.join(output_dir, "results.json"))
        
        self.chat_client = ChatClient(base_url=backend_url)
        self.delay = delay
        self.chat_id = f"eval-{int(time.time())}"

    def run(self):
        logger.info("Loading benchmark...")
        benchmark_data = self.benchmark_loader.load()
        questions = benchmark_data.get("questions", [])
        total_questions = len(questions)
        
        if total_questions == 0:
            logger.info("No questions found in benchmark.")
            return

        completed_ids = self.result_writer.get_completed_ids()
        pending_questions = [q for q in questions if q["id"] not in completed_ids]

        logger.info(f"Total questions: {total_questions}. Completed: {len(completed_ids)}. Pending: {len(pending_questions)}.")

        if not pending_questions:
            logger.info("Benchmark already completed!")
            self.checkpoint_manager.save("None", total_questions, total_questions, "completed")
            return

        for idx, q in enumerate(pending_questions, start=len(completed_ids) + 1):
            q_id = q["id"]
            question_text = q["question"]
            
            logger.info(f"[{idx}/{total_questions}] Executing Question ID: {q_id}")
            self.checkpoint_manager.save(q_id, idx - 1, total_questions, "in_progress")
            
            api_result = self.chat_client.ask(question_text, chat_id=self.chat_id)
            
            result_record = {
                "question_id": q_id,
                "question": question_text,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "response": api_result["response"],
                "http_status": api_result["http_status"],
                "latency": api_result["latency"],
                "retrieved_files": api_result.get("retrieved_files", []),
                "status": "success" if api_result["http_status"] == 200 else "failed"
            }
            
            if api_result.get("error"):
                result_record["error"] = api_result["error"]
                logger.error(f"Error on question {q_id}: {api_result['error']}")
            
            self.result_writer.append(result_record)
            self.checkpoint_manager.save(q_id, idx, total_questions, "in_progress")
            
            if idx < total_questions:
                logger.info(f"Sleeping for {self.delay} seconds before next request...")
                time.sleep(self.delay)

        self.checkpoint_manager.save("None", total_questions, total_questions, "completed")
        logger.info("Benchmark execution finished successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG automated benchmark")
    parser.add_argument("--benchmark", type=str, required=True, help="Path to benchmark.json")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="Backend API URL")
    parser.add_argument("--outdir", type=str, default="../artifacts", help="Output directory for results and checkpoints")
    parser.add_argument("--delay", type=float, default=5.0, help="Delay between requests to prevent rate limiting (seconds)")
    
    args = parser.parse_args()
    
    # Resolve absolute paths properly since this script is inside tests/pipelines/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outdir_path = os.path.normpath(os.path.join(script_dir, args.outdir))
    
    runner = Runner(
        benchmark_path=args.benchmark,
        backend_url=args.url,
        output_dir=outdir_path,
        delay=args.delay
    )
    runner.run()
