import os
import sys
import subprocess
import time

# Load .env so child subprocesses inherit SBERT_PORT, DATABASE_URL etc.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Use the same Python that's running start_system.py (= the venv python).
# Otherwise "python" resolves via PATH to system python which has broken
# user-level installs (huggingface-hub etc.).
PY = sys.executable
from logging.handlers import RotatingFileHandler
import psutil
import signal
import threading
import logging
from pathlib import Path
import json
from datetime import datetime, timedelta
import pytz
import requests

# Anchor for cwd-aware kill matching (see kill_existing_workers).
# Resolves to the directory this file lives in (allsikt-tech root).
_ALLSIKT_ROOT = str(Path(__file__).resolve().parent)

from queue_handler import redis_conn
from redis import Redis
from rq import Queue
from queue_handler import queue_monitor
from constants import (
    MAX_QUEUE_SIZE,
    QUEUE_HIGH_WATER_MARK,
    MAIN_CATEGORY_TAGS,
    CATEGORY_ID_TO_NAME
)

def initialize_rag():
    """Initialize RAG components with better error handling and logging"""
    # Declare global variable at the beginning of the function
    global _rag_engine
    
    try:
        from core.rag_engine import RAGEngine
        from core.vector_store import VectorStore
        from core.embedding import EmbeddingService
        import os
        import time
        
        # Ensure necessary directories exist
        vector_db_path = "./vector_db"
        os.makedirs(vector_db_path, exist_ok=True)
        
        # First, check embedding service availability
        print("Checking embedding service availability...")
        embedding_service = EmbeddingService()
        health_status, health_info = embedding_service.check_health()
        
        if health_status:
            print(f"Embedding service health check passed")
            if 'device' in health_info:
                print(f"Using device: {health_info['device']}")
            # Test embedding generation
            test_result = embedding_service.embed_text("Test embedding for the RAG service")
            if test_result is not None:
                print(f"Embedding service test successful, dimension: {len(test_result)}")
            else:
                print("Warning: Embedding test failed, but service appears available")
        else:
            print(f"Warning: Embedding service health check failed: {health_info.get('error', 'Unknown error')}")
            print("RAG will operate in degraded mode (no embeddings)")
        
        # Initialize vector store (will work even without embeddings)
        print("Initializing vector store...")
        vector_store = VectorStore()
        article_count = vector_store.articles_collection.count()
        print(f"Vector store initialized with {article_count} articles")
        
        # Initialize RAG engine
        print("Initializing RAG engine...")
        rag_engine = RAGEngine(use_pinecone=True)
        print("RAG engine initialized successfully with Pinecone")
        
        # Register in global registry
        _rag_engine = rag_engine
        
        # Perform basic validation
        if article_count > 0:
            # Try a simple search to validate functionality
            try:
                test_embedding = embedding_service.embed_text("Test search")
                if test_embedding:
                    results = vector_store.search(test_embedding, limit=1)
                    if results and 'ids' in results and results['ids']:
                        print(f"Vector search test successful, found {len(results['ids'][0])} results")
                    else:
                        print("Vector search test returned no results, but executed without errors")
            except Exception as e:
                print(f"Vector search test failed: {e}")
        else:
            print("No articles in vector store yet, skipping search test")
        
        print(f"RAG system initialization complete with {article_count} indexed articles")
        return True
        
    except Exception as e:
        print(f"Error initializing RAG components: {e}")
        # Try to load minimal components if possible
        try:
            from core.rag_engine import RAGEngine
            minimal_rag = RAGEngine()
            _rag_engine = minimal_rag
            print("Minimal RAG initialized in fallback mode")
            return True
        except:
            print("Unable to initialize even minimal RAG components")
            return False

class SystemManager:
    def __init__(self):
        self.processes = {}
        self.running = True
        self.setup_logging()
        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)
        self.system_ready = False

        # Set application timezone (used by stats logging)
        self.timezone = pytz.timezone('Europe/Stockholm')

        # CONTINUOUS_MODE=1 (default) → run 24/7 without scheduled windows
        # CONTINUOUS_MODE=0           → run only during schedule_times windows (1h at a time)
        self.continuous_mode = os.getenv("CONTINUOUS_MODE", "1") == "1"

        # Scheduled windows — USED ONLY when continuous_mode=False
        self.schedule_times = [
            (6, 0), (9, 0), (12, 0), (15, 0),
            (18, 0), (21, 0), (0, 0), (3, 0)
        ]
        self.runtime_hours = 1

    def check_and_process_queues(self):
        """Check queue status and process if needed"""
        try:
            # Check queue status
            for worker_num in range(1, 5):
                queue = Queue(f'news_queue_{worker_num}', connection=redis_conn)
                fetch_queue = Queue(f'fetch_queue_{worker_num}', connection=redis_conn)

                if queue.count > 0 or fetch_queue.count > 0:
                    logging.info(f"Queue {worker_num} has items - Worker: {queue.count}, Fetch: {fetch_queue.count}")

        except Exception as e:
            logging.error(f"Error in queue check: {e}")

    def setup_logging(self):
        # Create logs directory if it doesn't exist
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        # Get root logger and remove any existing handlers
        root_logger = logging.getLogger()
        root_logger.handlers = []  # Clear existing handlers
        root_logger.setLevel(logging.INFO)

        # Main system log with rotation. 10MB × 3 = 30MB max disk usage.
        # Was previously 100MB × 5 = 500MB which filled the disk in 24h.
        system_handler = RotatingFileHandler(
            log_dir / 'system.log',
            maxBytes=10*1024*1024,  # 10 MB
            backupCount=3,
            encoding='utf-8'
        )
        system_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
        system_handler.setFormatter(system_formatter)
        root_logger.addHandler(system_handler)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(system_formatter)
        root_logger.addHandler(console_handler)

        # Stats logger setup
        self.stats_logger = logging.getLogger('system_stats')
        self.stats_logger.handlers = []  # Clear existing handlers
        self.stats_logger.setLevel(logging.INFO)

        stats_handler = RotatingFileHandler(
            log_dir / "system_stats.log",
            maxBytes=5*1024*1024,  # 5 MB × 3 = 15 MB max
            backupCount=3,
            encoding='utf-8'
        )
        stats_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        self.stats_logger.addHandler(stats_handler)

        logging.info("Logging system initialized")
        self.stats_logger.info("Stats logging initialized")

    def get_current_time(self):
        """Get current time in application timezone"""
        return datetime.now(self.timezone)

    def get_next_run_time(self):
        """Calculate the next scheduled run time in application timezone"""
        now = self.get_current_time()
        current_time = now.time()

        # Convert schedule times to datetime.time objects for today
        schedule_times = [
            now.replace(hour=h, minute=m, second=0, microsecond=0).time()
            for h, m in self.schedule_times
        ]

        # Find the next run time
        next_time = None
        next_datetime = None

        for schedule_time in schedule_times:
            if schedule_time > current_time:
                next_time = schedule_time
                next_datetime = now.replace(
                    hour=next_time.hour,
                    minute=next_time.minute,
                    second=0,
                    microsecond=0
                )
                break

        # If no times left today, get first time tomorrow
        if next_datetime is None:
            next_time = schedule_times[0]
            tomorrow = now + timedelta(days=1)
            next_datetime = tomorrow.replace(
                hour=next_time.hour,
                minute=next_time.minute,
                second=0,
                microsecond=0
            )

        return next_datetime

    def should_be_running(self):
        """Determine if the system should be running.

        In continuous_mode (default): always True.
        Otherwise: only within scheduled windows (06-07, 09-10, 12-13 etc.).
        """
        if self.continuous_mode:
            return True

        now = self.get_current_time()
        for hour, minute in self.schedule_times:
            schedule_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            end_time = schedule_time + timedelta(hours=self.runtime_hours)
            if schedule_time <= now <= end_time:
                return True
        return False

    def log_stats(self):
        """Enhanced system stats logging"""
        while self.running:
            try:
                current_time = self.get_current_time()

                # System stats
                cpu = psutil.cpu_percent(interval=1)
                mem = psutil.virtual_memory()
                disk = psutil.disk_usage('/')

                system_stats = {
                    'timestamp': current_time.isoformat(),
                    'system': {
                        'cpu_percent': cpu,
                        'memory_percent': mem.percent,
                        'memory_used': mem.used,
                        'memory_total': mem.total,
                        'disk_percent': disk.percent,
                        'disk_free': disk.free,
                        'disk_total': disk.total
                    },
                    'queues': {},
                    'processes': {}
                }

                # Add queue monitoring
                self.check_and_process_queues()

                # Queue stats using queue_monitor
                redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))
                for i in range(1, 5):
                    queue = Queue(f'news_queue_{i}', connection=redis_conn)
                    fetch_queue = Queue(f'fetch_queue_{i}', connection=redis_conn)

                    system_stats['queues'][f'worker_{i}'] = {
                        'processing_queue_size': queue.count,
                        'fetch_queue_size': fetch_queue.count,
                        'high_water_mark': QUEUE_HIGH_WATER_MARK,
                        'max_size': MAX_QUEUE_SIZE
                    }
                    
                    if hasattr(queue_monitor, 'category_counters'):
                        categories = {}
                        for category_id, count in queue_monitor.category_counters[i].items():
                            category_name = CATEGORY_ID_TO_NAME.get(category_id, 'Unknown')
                            categories[category_name] = count
                        system_stats['queues'][f'worker_{i}']['categories'] = categories

                # Process stats
                for name, process in list(self.processes.items()):
                    if process and process.poll() is None:  # Process is running
                        try:
                            p = psutil.Process(process.pid)
                            system_stats['processes'][name] = {
                                'pid': process.pid,
                                'cpu_percent': p.cpu_percent(),
                                'memory_percent': p.memory_percent(),
                                'memory_rss': p.memory_info().rss,
                                'status': 'running'
                            }
                        except:
                            system_stats['processes'][name] = {
                                'status': 'error_reading_stats'
                            }
                    else:
                        system_stats['processes'][name] = {
                            'status': 'not_running'
                        }

                # Log complete stats
                self.stats_logger.info(json.dumps(system_stats))

                # Print summary to console with SBERT status
                print("\nSystem Status Report:")
                print(f"Time: {current_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
                print(f"CPU: {cpu}% | Memory: {mem.percent}% | Disk: {disk.percent}%")

                print("\nQueue Status:")
                for worker_num in range(1, 5):
                    queue_stats = system_stats['queues'][f'worker_{worker_num}']
                    print(f"\nWorker {worker_num}:")
                    print(f"Processing Queue: {queue_stats['processing_queue_size']}/{MAX_QUEUE_SIZE}")
                    print(f"Fetch Queue: {queue_stats['fetch_queue_size']}/{MAX_QUEUE_SIZE}")

                    if 'categories' in queue_stats:
                        print("Category Distribution:")
                        for category, count in queue_stats['categories'].items():
                            print(f"  {category}: {count}")

            except Exception as e:
                logging.error(f"Stats logging error: {e}")

            # Stats every 5 min (was every 30s) — drops disk IO by 90% without losing visibility
            time.sleep(300)

    def log_stream(self, stream, name, is_error=False):
        """Log process output streams"""
        for line in iter(stream.readline, ''):
            level = logging.ERROR if is_error else logging.INFO
            logging.log(level, f"{name}: {line.strip()}")
            print(f"[{'ERROR' if is_error else 'INFO'}] {name}: {line.strip()}")

    def kill_existing_workers(self):
        """Kill stale engine processes (workers, services, app, merger, chroma).

        Only terminates processes whose working directory is THIS engine's
        directory. A bare substring match on cmdline (e.g. just "app.py") would
        also kill unrelated processes of the same name in other projects, so we
        scope by cwd to stay surgical.
        """
        targets = [
            'worker.py', 'fetch_worker.py', 'news_aggregator.py',
            'sbert_service.py', 'ner_api.py', 'article_merger_runner.py',
            'app.py',
        ]
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                cmdline = proc.cmdline()
                if not cmdline:
                    continue
                joined = ' '.join(cmdline)
                # CWD gate — only proceed for processes actually rooted in allsikt-tech.
                # psutil.Process.cwd() can raise AccessDenied for processes owned by
                # other users; in that case we conservatively skip (don't kill).
                try:
                    pcwd = proc.cwd()
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    continue
                if pcwd != _ALLSIKT_ROOT and not pcwd.startswith(_ALLSIKT_ROOT + os.sep):
                    continue
                # Python-based services
                if 'python' in cmdline[0] and len(cmdline) >= 2:
                    if any(t in joined for t in targets):
                        proc.terminate()
                        logging.info(f"Terminated existing process (cwd={pcwd}): {joined}")
                # Chroma server (entrypoint = chroma binary)
                if 'chroma' in os.path.basename(cmdline[0]) and 'run' in cmdline:
                    proc.terminate()
                    logging.info(f"Terminated existing chroma server (cwd={pcwd}): {joined}")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def wait_for_health(self, name, url, timeout=60, interval=2):
        """Poll a /health endpoint until 200 or timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(url, timeout=3)
                if r.status_code == 200:
                    logging.info(f"{name} is healthy at {url}")
                    return True
            except Exception:
                pass
            time.sleep(interval)
        logging.error(f"{name} did not become healthy within {timeout}s ({url})")
        return False

    def wait_for_port(self, name, host, port, timeout=60, interval=2):
        """Poll a TCP port until it accepts connections or timeout."""
        import socket
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with socket.create_connection((host, port), timeout=2):
                    logging.info(f"{name} is listening on {host}:{port}")
                    return True
            except Exception:
                pass
            time.sleep(interval)
        logging.error(f"{name} did not open port {host}:{port} within {timeout}s")
        return False

    def start_process(self, name, command):
        """Start a new process with logging"""
        try:
            # Check if process already exists
            if name in self.processes:
                old_process = self.processes[name]
                if old_process and old_process.poll() is None:
                    logging.warning(f"Process {name} already running, killing old instance")
                    self.stop_process(name)

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                bufsize=1
            )

            threading.Thread(
                target=self.log_stream,
                args=(process.stdout, name),
                daemon=True
            ).start()

            threading.Thread(
                target=self.log_stream,
                args=(process.stderr, name, True),
                daemon=True
            ).start()

            self.processes[name] = process
            logging.info(f"Started {name} (PID: {process.pid})")
            return process

        except Exception as e:
            logging.error(f"Error starting {name}: {e}")
            return None

    def stop_process(self, name):
        """Stop a specific process and its children safely"""
        if name in self.processes and self.processes[name]:
            try:
                process = self.processes[name]
                if process.poll() is None:  # Check if process is still running
                    parent = psutil.Process(process.pid)

                    # Terminate children
                    try:
                        children = parent.children(recursive=True)
                        for child in children:
                            try:
                                child.terminate()
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                pass
                        psutil.wait_procs(children, timeout=3)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                    # Terminate parent
                    parent.terminate()
                    try:
                        parent.wait(3)
                    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
                        pass

                    logging.info(f"Stopped {name} (PID: {process.pid})")
                else:
                    logging.info(f"Process {name} already stopped")

            except Exception as e:
                logging.error(f"Error stopping {name}: {e}")
                try:
                    if self.processes[name] and self.processes[name].poll() is None:
                        self.processes[name].kill()
                except:
                    pass
            finally:
                # Always clean up the processes dictionary
                self.processes[name] = None

    def start_all(self):
        """Start all required processes with proper synchronization.

        Startup order:
            1. Kill stale instances of any Allsikt process
            2. Chroma HTTP server (port 8002)
            3. SBERT service (port 8010) + NER service (port 8011) — wait for /health
            4. Redis (start if not running)
            5. Initialize RAG (now that Chroma + SBERT are up)
            6. fetch_workers ×4 → process_workers ×4
            7. news_aggregator
            8. article_merger_runner
            9. Flask app (port 5500)
        """
        try:
            self.system_ready = False

            # 1. Kill any leftover instances from a previous run
            self.kill_existing_workers()

            # Stop anything we have tracked
            for name in list(self.processes.keys()):
                if self.processes[name] is not None:
                    self.stop_process(name)
            self.processes = {}

            # 2. Chroma HTTP server (must be running before RAG init / workers)
            chroma_port = int(os.getenv("CHROMA_PORT", "8012"))
            self.start_process(
                "chroma",
                ["chroma", "run", "--path", "./vector_db", "--host", "0.0.0.0", "--port", str(chroma_port)],
            )
            if not self.wait_for_port("chroma", "localhost", chroma_port, timeout=45):
                logging.error("Chroma did not start — aborting.")
                return False

            # 3. SBERT + (optional) NER. NER takes ~1 GB RAM. SKIP_NER=1 in .env
            # disables it entirely — allsikt-tech doesn't need entity recognition
            # for dev/tech news.
            sbert_port = int(os.getenv("SBERT_PORT", "8010"))
            ner_port = int(os.getenv("NER_PORT", "8011"))
            skip_ner = os.getenv("SKIP_NER", "0") == "1"

            self.start_process("sbert", [PY, "-u", "sbert_service.py"])
            sbert_ok = self.wait_for_health("sbert", f"http://localhost:{sbert_port}/health", timeout=120)
            if not sbert_ok:
                logging.error("SBERT did not become healthy — aborting.")
                return False

            if not skip_ner:
                self.start_process(
                    "ner",
                    [PY, "-u", "utils/ner_api.py", "--port", str(ner_port), "--device", "cpu"],
                )
                ner_ok = self.wait_for_health("ner", f"http://localhost:{ner_port}/health", timeout=120)
                if not ner_ok:
                    logging.warning("NER did not become healthy — continuing anyway (NER is optional).")
            else:
                logging.info("NER disabled (SKIP_NER=1).")

            # 4. Redis
            try:
                redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))
                redis_conn.ping()
            except Exception:
                self.start_process("redis", ["redis-server"])
                time.sleep(2)

            # 5. Initialize RAG (Chroma + SBERT are up now)
            logging.info("Initializing RAG components...")
            initialize_rag()

            # Start stats logging
            threading.Thread(target=self.log_stats, daemon=True).start()

            # 6a. Fetch workers — for allsikt-tech 1 is enough (35 feeds, low pace).
            # WORKER_COUNT in .env controls the count (default 1). Allsikt runs 4 — Allsikt tenant 1.
            worker_count = int(os.getenv("WORKER_COUNT", "1"))
            for n in range(1, worker_count + 1):
                name = f"fetch_worker_{n}"
                process = self.start_process(name, [PY, "-u", "fetch_worker.py", str(n)])
                time.sleep(2)
                if not process or process.poll() is not None:
                    logging.warning(f"{name} did not start cleanly — the auto-restart loop will pick it up.")

            time.sleep(5)

            # 6b. Process workers — also 1 by default
            for n in range(1, worker_count + 1):
                name = f"worker_{n}"
                process = self.start_process(name, [PY, "-u", "worker.py", str(n)])
                time.sleep(2)
                if not process or process.poll() is not None:
                    logging.warning(f"{name} did not start cleanly — the auto-restart loop will pick it up.")

            time.sleep(3)

            # 7. Aggregator (RSS feed scheduler)
            self.start_process("aggregator", [PY, "-u", "news_aggregator.py"])

            # 8. Article merger runner (LLM arbiter + auto-approve every 3 min)
            self.start_process("article_merger_runner", [PY, "-u", "article_merger_runner.py"])

            # 9. Flask app (UI + API on port 5500)
            self.start_process("app", [PY, "-u", "app.py"])

            # System is ready if the initial start_all sequence completed without exception.
            # The auto-restart loop picks up any dead processes continuously after this.
            self.system_ready = True
            running = sum(1 for p in self.processes.values() if p is not None and p.poll() is None)
            total = len(self.processes)
            logging.info(f"System ready — {running}/{total} services up. Restart loop takes over.")
            return True

        except Exception as e:
            logging.error(f"Error in start_all: {e}")
            self.system_ready = False
            return False

    def clear_queues(self):
        """Clear all Redis queues before next run"""
        try:
            redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))
            # Clear all worker queues
            for i in range(1, 5):
                queue = Queue(f'news_queue_{i}', connection=redis_conn)
                fetch_queue = Queue(f'fetch_queue_{i}', connection=redis_conn)

                # Clear the queues
                queue.empty()
                fetch_queue.empty()

            logging.info("All queues cleared successfully")
        except Exception as e:
            logging.error(f"Error clearing queues: {e}")

    def stop_all(self):
        """Stop all running processes with proper shutdown sequence and timeouts"""
        logging.info("Starting controlled shutdown sequence...")

        # Step 1: Stop fetch workers first
        fetch_workers = [name for name in self.processes.keys() if name.startswith("fetch_worker")]
        for name in fetch_workers:
            logging.info(f"Stopping fetch worker: {name}")
            self.stop_process(name)

        # Step 2: Wait for fetch queues to empty (2 minute timeout)
        timeout = time.time() + 120  # 2 minutes
        while time.time() < timeout:
            fetch_queues_empty = True
            try:
                for worker_num in range(1, 5):
                    fetch_queue = Queue(f'fetch_queue_{worker_num}', connection=redis_conn)
                    if fetch_queue.count > 0:
                        fetch_queues_empty = False
                        logging.info(f"Fetch queue {worker_num} still has {fetch_queue.count} items")
                        break
            except Exception as e:
                logging.error(f"Error checking fetch queues: {e}")
                break

            if fetch_queues_empty:
                logging.info("All fetch queues are empty")
                break

            time.sleep(10)  # Check every 10 seconds
        else:
            logging.warning("Timeout waiting for fetch queues to empty")

        # Step 3: Stop aggregator before processing workers
        if "aggregator" in self.processes:
            logging.info("Stopping aggregator")
            self.stop_process("aggregator")

        # Step 4: Wait for processing queues to empty (10 minute timeout)
        timeout = time.time() + 600  # 10 minutes
        while time.time() < timeout:
            proc_queues_empty = True
            try:
                for worker_num in range(1, 5):
                    queue = Queue(f'news_queue_{worker_num}', connection=redis_conn)
                    if queue.count > 0:
                        proc_queues_empty = False
                        logging.info(f"Processing queue {worker_num} still has {queue.count} items")
                        break
            except Exception as e:
                logging.error(f"Error checking processing queues: {e}")
                break

            if proc_queues_empty:
                logging.info("All processing queues are empty")
                break

            time.sleep(10)
        else:
            logging.warning("Timeout waiting for processing queues to empty")

        # Step 5: Stop processing workers
        proc_workers = [name for name in self.processes.keys() if name.startswith("worker_")]
        for name in proc_workers:
            logging.info(f"Stopping processing worker: {name}")
            self.stop_process(name)

        # Step 6: Stop remaining processes
        remaining = [name for name in self.processes.keys()
                     if name not in fetch_workers and name not in proc_workers and name != "aggregator"]
        for name in remaining:
            logging.info(f"Stopping {name}")
            self.stop_process(name)

        # Step 7: Clear any remaining items in queues
        try:
            logging.info("Clearing any remaining items in queues")
            self.clear_queues()
        except Exception as e:
            logging.error(f"Error clearing queues: {e}")

        # Mark system as not ready when shutdown is complete
        self.system_ready = False
        logging.info("Shutdown sequence completed")

    def run(self):
        """Main run loop with scheduling"""
        try:
            logging.info(f"Starting news system in timezone ({self.timezone})")
            last_schedule_state = False  # Track last schedule state to detect changes

            while self.running:
                current_schedule_state = self.should_be_running()

                # Check if schedule state has changed
                if current_schedule_state != last_schedule_state:
                    if current_schedule_state:
                        # Transitioning to running state
                        current_time = self.get_current_time().strftime('%H:%M %Z')
                        logging.info(f"Schedule time reached at {current_time}. Starting processes...")
                        success = self.start_all()
                        if not success:
                            # Critical services failed. Log, but do NOT call start_all again
                            # — that would kill_existing_workers everything and spawn a
                            # new wave of zombies. The auto-restart loop tries on its own.
                            logging.error("Critical services failed at startup. Auto-restart loop takes over.")
                    else:
                        # Transitioning to stopped state
                        current_time = self.get_current_time().strftime('%H:%M %Z')
                        logging.info(f"Schedule time ended at {current_time}. Stopping all processes...")
                        self.stop_all()

                        # Calculate and log time until next run
                        next_run = self.get_next_run_time()
                        wait_time = next_run - self.get_current_time()
                        logging.info(f"Next run scheduled for {next_run.strftime('%H:%M %Z')} "
                                     f"(in {str(wait_time).split('.')[0]})")

                    # Update last state to current state
                    last_schedule_state = current_schedule_state

                # Auto-restart is OFF in allsikt-tech. RQ workers have a parent
                # process + child processes (per job) which python-rq spawns — it's
                # nearly impossible to correctly detect a "dead worker" without respawning
                # mid-job, which causes duplicates.
                # AUTO_RESTART_ENABLED=1 in .env enables it (with warning).
                _auto_restart_enabled = os.getenv("AUTO_RESTART_ENABLED", "0") == "1"

                if not hasattr(self, '_restart_history'):
                    self._restart_history = {}

                NO_AUTO_RESTART = {"chroma", "sbert", "ner"}

                if _auto_restart_enabled and current_schedule_state and self.system_ready:
                    now_ts = time.time()
                    for name, process in list(self.processes.items()):
                        if name in NO_AUTO_RESTART:
                            continue
                        if process is not None and process.poll() is not None:
                            # Throttle — count last 5 min
                            history = self._restart_history.setdefault(name, [])
                            history[:] = [t for t in history if now_ts - t < 300]
                            if len(history) >= 3:
                                continue  # Pause restart, already 3 attempts in 5 min
                            history.append(now_ts)

                            logging.warning(f"Process {name} died unexpectedly (restart {len(history)}/3 in 5 min).")

                            # Remove the dead process from our dictionary first
                            self.processes[name] = None

                            # Give it a moment to clean up
                            time.sleep(2)

                            logging.info(f"Restarting {name}...")

                            # Restart just this process with appropriate command
                            if name.startswith("fetch_worker"):
                                num = name[-1]
                                self.start_process(name, [PY, "-u", "fetch_worker.py", num])
                            elif name.startswith("worker_"):
                                num = name[-1]
                                self.start_process(name, [PY, "-u", "worker.py", num])
                            elif name == "aggregator":
                                self.start_process(name, [PY, "-u", "news_aggregator.py"])
                            elif name == "article_merger_runner":
                                self.start_process(name, [PY, "-u", "article_merger_runner.py"])
                            elif name == "app":
                                self.start_process(name, [PY, "-u", "app.py"])
                            elif name == "sbert":
                                self.start_process(name, [PY, "-u", "sbert_service.py"])
                            elif name == "ner":
                                ner_port = int(os.getenv("NER_PORT", "8011"))
                                self.start_process(
                                    name,
                                    [PY, "-u", "utils/ner_api.py", "--port", str(ner_port), "--device", "cpu"],
                                )
                            elif name == "chroma":
                                chroma_port = int(os.getenv("CHROMA_PORT", "8012"))
                                self.start_process(
                                    name,
                                    ["chroma", "run", "--path", "./vector_db", "--host", "0.0.0.0", "--port", str(chroma_port)],
                                )

                            # Wait a moment for process to stabilize
                            time.sleep(3)

                            if name in self.processes and self.processes[name] is not None and self.processes[name].poll() is None:
                                logging.info(f"Successfully restarted {name}")
                            else:
                                logging.error(f"Failed to restart {name}")

                time.sleep(30)  # Check every 30 seconds instead of 60

        except KeyboardInterrupt:
            logging.info("Shutdown requested")
            self.running = False
            self.stop_all()
            logging.info("System stopped")


def _acquire_singleton_lock():
    """Pidfile + flock so only ONE start_system.py supervisor can run at a time.

    Background: on 2026-04-26 six supervisors stacked on top of each other (each
    run detached its children to systemd via nohup, and the next run
    spawned new children on top). It filled RAM and froze the computer.

    Behavior:
      - Lock file: /tmp/allsikt-tech-start_system.lock
      - If another instance holds the lock → exit 1 with error message.
      - If the pidfile exists but the process is dead (e.g. after a crash) →
        flock releases the lock automatically and we take over.
      - Lock handle is stored at module level so GC won't close it.
    """
    import fcntl
    lock_path = Path("/tmp/allsikt-tech-start_system.lock")
    # Open in a+ so we DON'T truncate the previous pid before we know we
    # got the lock (otherwise "pid ?" is reported to the other instance).
    fh = open(lock_path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        existing_pid = fh.read().strip() or "?"
        sys.stderr.write(
            f"start_system.py is already running (pid {existing_pid}). "
            f"Aborting to avoid stacking supervisors.\n"
            f"Kill first:  kill {existing_pid}  or  pkill -f start_system.py\n"
        )
        sys.exit(1)
    # We have the lock — write our pid (truncate first).
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


if __name__ == "__main__":
    _SINGLETON_LOCK = _acquire_singleton_lock()
    manager = SystemManager()

    # SIGTERM handler — required because `nohup ... &` and most service
    # managers (systemd, supervisord, Docker) send SIGTERM, not SIGINT.
    # Without this, the supervisor only catches Ctrl-C from a foreground
    # shell, and `kill <pid>` (default SIGTERM) leaves it running.
    # We re-raise as KeyboardInterrupt so the existing `except KeyboardInterrupt`
    # block in manager.run() handles cleanup uniformly.
    def _on_sigterm(signum, frame):
        logging.info(f"Received signal {signum} (SIGTERM) — initiating shutdown")
        # Setting running=False causes the run-loop to exit on the next tick
        # and trigger stop_all via the finally/except path. KeyboardInterrupt
        # also works to break time.sleep promptly.
        manager.running = False
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _on_sigterm)
    # Also explicitly install SIGINT so bash-backgrounding (which sets SIGINT
    # to SIG_IGN for async commands) doesn't leave the supervisor unstoppable.
    # `nohup python start_system.py &` would otherwise mask SIGINT entirely.
    signal.signal(signal.SIGINT, _on_sigterm)

    manager.run()