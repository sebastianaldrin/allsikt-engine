import os
# Limit thread spawning before PyTorch/numpy is imported via tasks.py.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datetime import datetime, timedelta
import pytz
from redis import Redis
from rq import Worker, Queue
import sys
from llm_client import make_client as _make_llm
from config import config

class CustomWorker(Worker):
    def __init__(self, *args, **kwargs):
        self.together_client = kwargs.pop('together_client', None)
        self.worker_number = kwargs.pop('worker_number', None)
        super().__init__(*args, **kwargs)

def create_fetch_worker(queue_num):
    try:
        redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))
        print(f"Connected to Redis successfully for fetch worker {queue_num}")

        # Create Together client with worker-specific API key
        together_client = _make_llm(config.TOGETHER_API_KEYS[queue_num])
        print(f"Created Together client for worker {queue_num}")

        queue = Queue(f'fetch_queue_{queue_num}', connection=redis_conn)

        worker = CustomWorker(
            queues=[queue],
            connection=redis_conn,
            together_client=together_client,
            worker_number=queue_num
        )

        return worker

    except Exception as e:
        print(f"Error creating fetch worker {queue_num}: {e}")
        raise

if __name__ == '__main__':
    print("Starting fetch worker process...")
    try:
        if len(sys.argv) != 2:
            print("Please provide queue number (1-4)")
            sys.exit(1)

        queue_num = int(sys.argv[1])
        if queue_num not in [1, 2, 3, 4]:
            print("Queue number must be 1-4")
            sys.exit(1)

        worker = create_fetch_worker(queue_num)
        print(f"Fetch worker {queue_num} initialized, starting work...")
        worker.work(with_scheduler=True)
    except Exception as e:
        print(f"Error in main fetch worker process: {e}")