from googleapiclient.discovery import build
from datetime import datetime, timedelta
import pytz
import logging
import re
import time
from functools import lru_cache

logger = logging.getLogger(__name__)

# YouTube channels to search - consider reducing the number if quota is an issue
YOUTUBE_CHANNELS = {
    'SVT Nyheter': 'UCG-Et3jfinzlQql4uEYjAVw',
    'Aftonbladet': 'UC7QxZdogxV1gloaOBO02wiw',
    'Expressen': 'UCfCk_ylzLy6nz2NpW25DY5w',
    'Riks': 'UC92Oxzg1gRXf7awoRX3GG8g',
    'Dagens Nyheter': 'UCJXfbDrhFskU3ImODCaWr1A',
}


def format_youtube_timestamp(dt):
    """Format datetime for YouTube API (RFC 3339 format)"""
    # Ensure timezone is UTC and remove microseconds
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=pytz.UTC)
    dt = dt.astimezone(pytz.UTC).replace(microsecond=0)
    return dt.strftime('%Y-%m-%dT%H:%M:%SZ')

class YoutubeHandler:
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.daily_quota_used = 0
        self.daily_quota_limit = 9000  # Keep some buffer below actual limit of 10,000
        self.last_quota_reset = datetime.now(pytz.UTC)
        self.quota_cost_per_search = 100  # Each search query costs 100 units

        if not self.api_key:
            logger.warning("No YouTube API key found in configuration")
            return

        try:
            self.youtube = build('youtube', 'v3', developerKey=self.api_key)
            logger.info("Successfully initialized YouTube API client")
        except Exception as e:
            logger.error(f"Failed to initialize YouTube API: {e}")
            self.youtube = None

        # Initialize cache for search results
        self.cache_timeout = 60 * 60 * 6  # 6 hours in seconds
        self.cache = {}
        self.cache_timestamps = {}

    def _check_quota(self):
        """Check if we've exceeded our daily quota and reset if it's a new day"""
        now = datetime.now(pytz.UTC)
        # Reset quota at midnight UTC
        if now.date() > self.last_quota_reset.date():
            logger.info("Resetting YouTube API quota counter for new day")
            self.daily_quota_used = 0
            self.last_quota_reset = now

        # Check if we're approaching the limit
        if self.daily_quota_used >= self.daily_quota_limit:
            logger.warning(f"YouTube API quota limit approached: {self.daily_quota_used}/{self.daily_quota_limit}")
            return False

        return True

    def _update_quota(self, cost=100):
        """Update the quota counter"""
        self.daily_quota_used += cost
        logger.debug(f"YouTube API quota usage: {self.daily_quota_used}/{self.daily_quota_limit}")

    def _check_cache(self, cache_key):
        """Check if we have a cached result for this query"""
        if cache_key in self.cache:
            timestamp = self.cache_timestamps.get(cache_key)
            if timestamp and (datetime.now(pytz.UTC) - timestamp).total_seconds() < self.cache_timeout:
                logger.debug(f"Using cached YouTube search result for: {cache_key}")
                return self.cache[cache_key]
        return None

    def _update_cache(self, cache_key, result):
        """Store a result in the cache"""
        self.cache[cache_key] = result
        self.cache_timestamps[cache_key] = datetime.now(pytz.UTC)

        # Prune old cache entries
        current_time = datetime.now(pytz.UTC)
        expired_keys = [
            k for k, v in self.cache_timestamps.items()
            if (current_time - v).total_seconds() > self.cache_timeout
        ]

        for key in expired_keys:
            if key in self.cache:
                del self.cache[key]
            if key in self.cache_timestamps:
                del self.cache_timestamps[key]

    def find_matching_video(self, title: str, time_window_hours: int = 48, entities=None) -> dict:
        """Find a matching video with tiered search strategy

        Args:
            title: Article title to search for
            time_window_hours: Time window for video publication (default 48 hours)
            entities: Optional list of entities extracted from the article for fallback search
        """
        if not self.api_key or not self.youtube:
            logger.warning("Skipping YouTube search - no API key or client")
            return None

        # Check quota before proceeding
        if not self._check_quota():
            logger.warning("YouTube API quota exceeded, skipping search")
            return None

        try:
            # TIER 1: Generate a single optimized search term
            search_term = self._generate_optimized_search(title)
            logger.info(f"[Tier 1] Searching YouTube for: '{search_term}'")

            # Check cache first
            cache_key = f"{search_term}_{time_window_hours}"
            cached_result = self._check_cache(cache_key)
            if cached_result is not None:
                return cached_result

            # Make a single search across all channels
            time_threshold = datetime.now(pytz.UTC) - timedelta(hours=time_window_hours)
            time_threshold_str = format_youtube_timestamp(time_threshold)

            # Try the optimized search first
            result = self._execute_search(search_term, time_threshold, time_threshold_str)
            if result:
                # Cache and return the successful result
                self._update_cache(cache_key, result)
                return result

            # TIER 2: If no results found and we have entities, try entity-based searches
            if entities:
                logger.info(f"No results from optimized search, trying entity-based searches")

                # Select important entity types first (people, organizations, locations)
                priority_entities = []

                # Filter entities by type importance if entity is a dict with 'type' key
                if isinstance(entities, dict):
                    # Format from your extract_main_entities function
                    for entity, info in entities.items():
                        if isinstance(info, dict) and 'type' in info:
                            entity_type = info['type']
                            # Prioritize important entities
                            if entity_type in ['PERSON', 'ORG', 'GPE', 'LOC', 'EVENT']:
                                priority_entities.append(entity)
                elif isinstance(entities, list):
                    # Simple list of entity strings
                    priority_entities = entities

                # Only use the top 3 entities to limit API calls
                for i, entity in enumerate(priority_entities[:3]):
                    if not self._check_quota():
                        logger.warning("YouTube API quota exceeded during entity search")
                        break

                    entity_search = entity if isinstance(entity, str) else str(entity)
                    if len(entity_search) < 3:  # Skip very short entities
                        continue

                    logger.info(f"[Tier 2] Searching YouTube for entity: '{entity_search}'")

                    # Check cache for this entity search
                    entity_cache_key = f"entity_{entity_search}_{time_window_hours}"
                    entity_cached_result = self._check_cache(entity_cache_key)
                    if entity_cached_result is not None:
                        return entity_cached_result

                    # Execute search for this entity
                    result = self._execute_search(entity_search, time_threshold, time_threshold_str)
                    if result:
                        # Cache and return the successful result
                        self._update_cache(entity_cache_key, result)
                        return result

            # If we reach here, no matches were found in any tier
            logger.info(f"No matching videos found after all search tiers")
            self._update_cache(cache_key, None)  # Cache the negative result
            return None

        except Exception as e:
            logger.error(f"Error searching YouTube: {e}")
            return None

    def _execute_search(self, search_term, time_threshold, time_threshold_str):
        """Helper method to execute a YouTube search with consistent handling"""
        try:
            request = self.youtube.search().list(
                part="snippet",
                q=search_term,
                type="video",
                maxResults=10,
                order="relevance",
                publishedAfter=time_threshold_str
            )

            response = request.execute()
            self._update_quota(self.quota_cost_per_search)

            # Filter results to only include videos from our channels
            channel_ids = set(YOUTUBE_CHANNELS.values())

            for item in response.get('items', []):
                channel_id = item['snippet']['channelId']

                if channel_id in channel_ids:
                    # Get channel name from ID
                    channel_name = next((name for name, cid in YOUTUBE_CHANNELS.items() if cid == channel_id), "Unknown")

                    # Parse the video's publish time
                    video_time = datetime.strptime(
                        item['snippet']['publishedAt'],
                        '%Y-%m-%dT%H:%M:%SZ'
                    ).replace(tzinfo=pytz.UTC)

                    if video_time >= time_threshold:
                        video_data = {
                            'id': item['id']['videoId'],
                            'title': item['snippet']['title'],
                            'channel': channel_name,
                            'published_at': item['snippet']['publishedAt']
                        }

                        logger.info(f"Found matching video: {video_data['title']} published at {video_data['published_at']}")
                        return video_data

            return None

        except Exception as e:
            logger.error(f"Error in _execute_search: {e}")
            return None

    def _generate_optimized_search(self, title: str) -> str:
        """Generate a single optimized search term from an article title"""
        # Remove common filler words and special characters
        title = title.replace(':', ' ').replace('-', ' ')

        # Remove common Swedish news terms that might be too generic
        filter_words = [
            'breaking', 'senaste', 'nytt', 'uppgifter', 'enligt', 'just nu',
            'breaking', 'now', 'today', 'live', 'update', 'report', 'video'
        ]

        # Split into words and filter
        words = title.split()
        filtered_words = [
            word for word in words
            if len(word) > 2 and word.lower() not in filter_words
        ]

        # Focus on the most important 3-5 words
        if len(filtered_words) > 5:
            filtered_words = filtered_words[:5]

        return " ".join(filtered_words)