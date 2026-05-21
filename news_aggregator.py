import os
# Limit thread spawning before PyTorch is imported (via tasks → core.rag_engine).
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging
from datetime import datetime, timedelta
from rq import Queue

import pytz
from flask import Flask
from redis import Redis
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from models import init_db
from config import config
from llm_client import make_client as _make_llm
import time

from tasks import fetch_feed_articles
from core.rag_engine import RAGEngine

# Initialize RAG engine on startup
rag_engine = RAGEngine()
print("RAG Engine initialized for news aggregation")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

engine = create_engine(config.SQLALCHEMY_DATABASE_URI)
SessionLocal = sessionmaker(bind=engine)

FETCH_INTERVAL = timedelta(minutes=30)  # Time between fetch cycles

def create_app():
    app = Flask(__name__)
    app.config.from_object(config)

    from models import db
    db.init_app(app)

    return app

# When creating the tasks, add the API key
def enqueue_feed(queue_num, source, url):
    queue = Queue(f'fetch_queue_{queue_num}', connection=Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379'))))
    return queue.enqueue(
        fetch_feed_articles,
        source,
        url,
        api_key=config.TOGETHER_API_KEYS[queue_num]  # Pass the API key here
    )

def run_scheduler(together_client):
    """
    Run the news fetching scheduler sequentially.
    No threading, simple time-based scheduling.
    """
    last_run = None

    while True:
        current_time = datetime.now(pytz.UTC)

        # Check if it's time for next run
        if last_run and (current_time - last_run) < FETCH_INTERVAL:
            wait_time = (FETCH_INTERVAL - (current_time - last_run)).total_seconds()
            logger.info(f"Waiting {wait_time:.0f} seconds until next fetch cycle...")
            time.sleep(wait_time)
            continue

        try:
            from tasks import fetch_news
            cycle_start = datetime.now(pytz.UTC)

            logger.info("Starting news fetch cycle")
            # CHANGE HERE: Call fetch_news without parameters (it uses default check_interval)
            fetch_news()  # Don't pass the OpenAI client here
            
            # No articles are returned, so don't try to log the length
            cycle_end = datetime.now(pytz.UTC)
            cycle_duration = cycle_end - cycle_start

            logger.info(f"Fetch cycle completed in {cycle_duration.total_seconds():.0f} seconds")
            # CHANGE HERE: Remove this line that tries to log articles length
            # logger.info(f"Processed {len(articles)} articles")

            last_run = cycle_end

        except Exception as e:
            logger.error(f"Error during news fetch: {e}")
            # On error, wait 5 minutes before retrying
            time.sleep(300)
            continue

def main():
    app = create_app()

    with app.app_context():
        logger.info("Starting news aggregator...")

        # Initialize database
        init_db(app)
        logger.info("Database initialized")

        # Initialize OpenAI client with the first worker's API key
        together_client = _make_llm(config.TOGETHER_API_KEYS[1])  # Using first worker's key
        logger.info("Together client initialized with worker 1's API key")

        # Start the scheduler
        logger.info("Starting news fetch scheduler...")
        run_scheduler(together_client)

if __name__ == '__main__':
    main()