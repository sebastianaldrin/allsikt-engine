import os
from redis import Redis
from rq import Queue
import time
from config import config
from sources import rss_feeds  # Import the actual RSS feeds

# Redis connection
redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))
fetch_queue_1 = Queue('fetch_queue_1', connection=redis_conn)
fetch_queue_2 = Queue('fetch_queue_2', connection=redis_conn)
fetch_queue_3 = Queue('fetch_queue_3', connection=redis_conn)
fetch_queue_4 = Queue('fetch_queue_4', connection=redis_conn)

# Split sources automatically
all_sources = list(rss_feeds.items())
quarter = len(all_sources) // 4

# First half goes to queue 1, second half to queue 2
queue_1_items = dict(all_sources[:quarter])
queue_2_items = dict(all_sources[quarter:quarter*2])
queue_3_items = dict(all_sources[quarter*2:quarter*3])
queue_4_items = dict(all_sources[quarter*3:])

MAX_QUEUE_SIZE = 1000
QUEUE_HIGH_WATER_MARK = 500  # Pressure valve, delays added for fetching news

def queue_feed_fetch(source, url):
    """Queue a single feed fetch job with proper load balancing and monitoring"""
    try:
        # Determine which queue to use and get corresponding API key
        if source in queue_1_items:
            queue = fetch_queue_1
            worker_queue = Queue('news_queue_1', connection=redis_conn)
            api_key = config.TOGETHER_API_KEYS[1]
            queue_num = 1
        elif source in queue_2_items:
            queue = fetch_queue_2
            worker_queue = Queue('news_queue_2', connection=redis_conn)
            api_key = config.TOGETHER_API_KEYS[2]
            queue_num = 2
        elif source in queue_3_items:
            queue = fetch_queue_3
            worker_queue = Queue('news_queue_3', connection=redis_conn)
            api_key = config.TOGETHER_API_KEYS[3]
            queue_num = 3
        else:  # queue_4_items
            queue = fetch_queue_4
            worker_queue = Queue('news_queue_4', connection=redis_conn)
            api_key = config.TOGETHER_API_KEYS[4]
            queue_num = 4

        # Check fetch queue size
        fetch_queue_size = queue.count
        worker_queue_size = worker_queue.count

        print(f"\nQueue {queue_num} stats before fetch:")
        print(f"Fetch queue size: {fetch_queue_size}")
        print(f"Worker queue size: {worker_queue_size}")

        # Implement backpressure if either queue is too full
        if fetch_queue_size >= MAX_QUEUE_SIZE:
            print(f"Fetch queue {queue_num} is full ({fetch_queue_size} items), skipping {source}")
            return None

        if worker_queue_size >= MAX_QUEUE_SIZE:
            print(f"Worker queue {queue_num} is full ({worker_queue_size} items), skipping {source}")
            return None

        # Add delay if approaching limits
        if fetch_queue_size > QUEUE_HIGH_WATER_MARK or worker_queue_size > QUEUE_HIGH_WATER_MARK:
            sleep_time = 5 + (max(fetch_queue_size, worker_queue_size) - QUEUE_HIGH_WATER_MARK) / 100
            print(f"Queues getting full, adding {sleep_time:.1f}s delay")
            time.sleep(sleep_time)

        # Enqueue the job with the worker's API key
        job = queue.enqueue(
            'tasks.fetch_feed_articles',
            args=(source, url, api_key),
            job_timeout='30m',
            result_ttl='1h',
            job_id=f"fetch_{source}_{int(time.time())}"  # Unique job ID
        )

        print(f"Queued {source} to fetch queue {queue_num}")
        print(f"New queue sizes - Fetch: {queue.count}, Worker: {worker_queue.count}")

        return job

    except Exception as e:
        print(f"Error queueing fetch for {source}: {e}")
        return None