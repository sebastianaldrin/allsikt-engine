import os

# Constants for article content limits
MAX_ARTICLES_PER_FEED = 100  # Maximum number of articles to process from a single RSS feed
MAX_TOTAL_ARTICLES = 1000    # Total maximum articles to store in memory during processing
MAX_CONTENT_LENGTH = 10000   # Maximum character length for article content
MAX_URL_LENGTH = 255         # Maximum character length for URLs
MAX_TITLE_LENGTH = 255       # Maximum character length for article titles
MAX_SUMMARY_LENGTH = 10000   # Maximum character length for article summaries

# Constants for article grouping
TIME_WINDOW_HOURS = int(os.getenv("TIME_WINDOW_HOURS", "168"))  # 7 days default — tech feeds often post weekly
MIN_SHARED_ENTITIES = 1    # Minimum number of shared entities required to consider two articles for grouping (1.5 means at least 2 entities)

# Queue management constants
MAX_QUEUE_SIZE = 100         # Cap to prevent Redis RAM bloat. Was 500 (= 2000+ jobs
                              # accumulated × serialized article data = memory leak over time).
                              # 100 is enough for fast bursts without unbounded growth.
QUEUE_HIGH_WATER_MARK = 80   # Warn when approaching the limit
QUEUE_SIMILARITY_ORG_THRESHOLD = 0.4      # Title similarity threshold for articles containing organization names
QUEUE_SIMILARITY_DEFAULT_THRESHOLD = 0.4  # Default title similarity threshold for article matching
QUEUE_COMBINED_SIMILARITY_THRESHOLD = 0.4 # Threshold for combined title and summary similarity score

# SBERT API configuration
SBERT_BATCH_SIZE = 32        # Number of texts to process in a single SBERT embedding batch
import os
SBERT_API_URL = os.getenv("SBERT_BASE_URL", "http://localhost:8010")  # URL of the SBERT embedding service

# Adjusted similarity thresholds
# Tuned 2026-05-04 after manual review of 2-source clusters: 0.3 was
# over-grouping (e.g. "Help migrating my domain to a new host" merged with
# "Beginner question, need help getting started"). Now using all-mpnet-base-v2
# (English, 768d) which produces tighter cosine distributions than the prior model did.
# Adaptive logic in get_adaptive_threshold() can shift this ±15% based on
# group size, age, and category.
SIMILARITY_THRESHOLDS = {
    'SBERT': 0.72,           # Semantic similarity threshold (raised from 0.3)
    'ENTITY': 0.7,           # Entity overlap ratio threshold between articles
    'CATEGORY': 0.0,         # Category matching threshold (0.0 = exact match)
    'ENTITY_MATCH': 0.7,     # Threshold for entity-name matching (cross-lang)
}

# Priority entities - these count more towards entity matching
PRIORITY_ENTITY_TYPES = {
    'PERSON': 1.5,           # Persons receive 50% higher weight in entity matching
    'ORG': 1.4,              # Organizations receive 40% higher weight
    'EVENT': 1.4,            # Events receive 40% higher weight
    'GPE': 1.2               # Geo-political entities receive 20% higher weight
}

# Queue-routing display map. Round-robin routing (queue_handler) doesn't depend
# on this; it's used only for human-readable stats logging. Empty by default —
# the engine routes by shortest-queue, not by category.
CATEGORY_ID_TO_NAME = {}

# The valid category taxonomy. Articles whose LLM-assigned category isn't in
# this set fall back to "other". Edit to match your audience.
MAIN_CATEGORY_TAGS = {
    "ai-dev",
    "ai-creative",
    "devops",
    "backend",
    "frontend",
    "data-stack",
    "mobile",
    "gamedev",
    "security",
    "hosting",
    "e-commerce",
    "compliance",
    "ux",
    "seo",
    "ads",
    "cms",
    "other",
}

# Per-category multipliers on the grouping similarity threshold. 1.0 = no
# adjustment. Raise above 1.0 for categories where you want stricter grouping
# (fewer false merges), lower for looser grouping. Unlisted categories use 1.0.
CONTENT_TYPE_ADJUSTMENTS = {
    # e.g. "security": 1.1,  # require tighter similarity before merging CVEs
}

# Default base threshold fallback if SBERT not in SIMILARITY_THRESHOLDS
DEFAULT_BASE_THRESHOLD = 0.6  # Default similarity threshold used when SBERT threshold is not available

# Auto-approval thresholds
AUTO_APPROVAL_SCORE_THRESHOLD = 0.60  # Minimum AI score required for auto-approval of articles
AUTO_APPROVAL_MIN_SOURCES = 3         # Minimum number of sources required for auto-approval
AUTO_UPDATE_APPROVAL_THRESHOLD = 0.65 # Threshold for auto-approving updates to existing articles
AUTO_UPDATE_METADATA_THRESHOLD = 0.55 # Lower threshold for auto-approving metadata-only updates
AUTO_UPDATE_SOURCE_THRESHOLD = 0.55   # Lowest threshold for auto-approving updates that only add new sources

# RAG-related constants (consolidated)
RAG_SIMILARITY_THRESHOLD = 0.7        # Minimum similarity score for RAG to consider articles related
RAG_TIME_WINDOW_DAYS = 365           # Historical lookback period in days for finding related articles
RAG_MAX_CONTEXT_ARTICLES = 16        # Maximum number of articles to include in historical context
RAG_EMBEDDING_DIMENSION = 768        # Dimension of SBERT embedding vectors
RAG_SEARCH_LIMIT = 200                # Number of initial vector search results to retrieve before filtering
RAG_RESULT_LIMIT = 200               # Maximum number of similar articles to return after filtering
RAG_TIME_WINDOW_HOURS = 24           # Time window in hours for finding similar recent articles
RAG_HISTORICAL_ARTICLE_LIMIT = 20    # Maximum number of historical articles to retrieve for context
RAG_HISTORICAL_CONTEXT_THRESHOLD = 0.7 # Similarity threshold for including articles in historical context

# Worker architecture constants
WORKER_LOCK_TIMEOUT = 300            # Time in seconds before a worker lock expires automatically
VECTOR_LOCK_SIMILARITY = 0.4         # Similarity threshold for locking vector operations

# Vector store configuration
VECTOR_STORE_TYPE = os.getenv("VECTOR_STORE_TYPE", "chroma")  # Type of vector database to use (options: "chroma", "pinecone")
PINECONE_INDEX_NAME = "allsikt"       # Name of the Pinecone index to use
PINECONE_ENVIRONMENT = "us-east-1"    # Pinecone environment region

# Migration settings
MIGRATION_BATCH_SIZE = 100            # Number of records to process in each migration batch
MIGRATION_SLEEP_SECONDS = 5           # Sleep time between migration batches to prevent overloading