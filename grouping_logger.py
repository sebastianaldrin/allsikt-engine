"""
Enhanced logging system for article grouping debug information.
This creates a structured log file that makes it easy to understand grouping decisions.
"""
import os
import json
import logging
from datetime import datetime
import pytz
from pathlib import Path

# Create logs directory if it doesn't exist
log_dir = Path("logs/grouping")
log_dir.mkdir(parents=True, exist_ok=True)

# Configure the main logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('grouping')

# Create file handler for the detailed log file
current_date = datetime.now(pytz.UTC).strftime("%Y%m%d")
log_file = log_dir / f"grouping_{current_date}.log"
file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
file_handler.setLevel(logging.DEBUG)

# Create formatter
formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Create a JSON log file for structured analysis
json_log_file = log_dir / f"grouping_{current_date}.json"
json_logs = []

# Check if the JSON log file exists and read existing entries
if json_log_file.exists():
    try:
        with open(json_log_file, 'r', encoding='utf-8') as f:
            json_logs = json.load(f)
    except json.JSONDecodeError:
        # Start with empty array if file is corrupted
        json_logs = []

class GroupingLogger:
    """
    Logger class for article grouping that maintains contextual information
    and writes both human-readable logs and structured JSON for analysis.
    """
    
    def __init__(self):
        self.current_batch_id = None
        self.current_article_id = None
        self.current_comparison = None
        self.current_article_title = None
    
    def start_batch(self, batch_size):
        """Start logging a new batch of articles"""
        self.current_batch_id = datetime.now(pytz.UTC).strftime("%Y%m%d_%H%M%S")
        batch_msg = f"=== Starting new batch (ID: {self.current_batch_id}, Size: {batch_size}) ==="
        logger.info(batch_msg)
        return self.current_batch_id
    
    def article_entities(self, article, entities):
        """Log extracted entities for an article"""
        self.current_article_id = getattr(article, 'id', 'unknown')
        self.current_article_title = getattr(article, 'title', 'unknown')[:100]
        
        log_entry = {
            "timestamp": datetime.now(pytz.UTC).isoformat(),
            "type": "entities",
            "batch_id": self.current_batch_id,
            "article_id": self.current_article_id,
            "article_title": self.current_article_title,
            "entities": {}
        }
        
        # Log to text file
        entity_msg = f"Article: '{self.current_article_title}' (ID: {self.current_article_id})"
        logger.info(entity_msg)
        logger.info(f"Extracted entities ({len(entities)}):")
        
        # Format entities for both log types
        for entity, info in entities.items():
            entity_type = info.get('type', 'UNKNOWN')
            count = info.get('count', 0)
            
            # Add to text log
            logger.info(f"  - {entity} (Type: {entity_type}, Count: {count})")
            
            # Add to JSON structure
            log_entry["entities"][entity] = {
                "type": entity_type,
                "count": count
            }
        
        # Write to JSON log
        json_logs.append(log_entry)
        self._write_json_log()
    
    def entity_matching(self, article1, article2, matching_entities, weighted_matches):
        """Log entity matching between two articles"""
        article1_id = getattr(article1, 'id', 'unknown')
        article1_title = getattr(article1, 'title', 'unknown')[:50]
        article2_id = getattr(article2, 'id', 'unknown')
        article2_title = getattr(article2, 'title', 'unknown')[:50]
        
        self.current_comparison = (article1_id, article2_id)
        
        log_entry = {
            "timestamp": datetime.now(pytz.UTC).isoformat(),
            "type": "entity_matching",
            "batch_id": self.current_batch_id,
            "article1": {
                "id": article1_id,
                "title": article1_title
            },
            "article2": {
                "id": article2_id,
                "title": article2_title
            },
            "weighted_matches": weighted_matches,
            "matching_entities": []
        }
        
        # Log to text file
        logger.info(f"Entity Matching: '{article1_title}' ↔ '{article2_title}'")
        logger.info(f"  Total weighted matches: {weighted_matches}")
        
        if matching_entities:
            logger.info(f"  Matching entities ({len(matching_entities)}):")
            for ent1, ent2, sim in matching_entities:
                logger.info(f"    - '{ent1}' ↔ '{ent2}' (similarity: {sim:.2f})")
                log_entry["matching_entities"].append({
                    "entity1": ent1,
                    "entity2": ent2,
                    "similarity": sim
                })
        else:
            logger.info("  No matching entities found")
        
        # Write to JSON log
        json_logs.append(log_entry)
        self._write_json_log()
    
    def similarity_check(self, article1, article2, similarity_score, threshold, decision):
        """Log SBERT similarity results"""
        article1_id = getattr(article1, 'id', 'unknown')
        article1_title = getattr(article1, 'title', 'unknown')[:50]
        article2_id = getattr(article2, 'id', 'unknown')
        article2_title = getattr(article2, 'title', 'unknown')[:50]
        
        # Get category information
        category_name = None
        if hasattr(article1, 'main_category') and article1.main_category:
            category_name = article1.main_category.name
        
        # Get group size if article2 is a group
        group_size = None
        if hasattr(article2, 'grouped_original_titles') and isinstance(article2.grouped_original_titles, dict):
            group_size = sum(
                len(entries) for source, entries in article2.grouped_original_titles.items()
                if source != 'youtube_videos'
            )
        
        log_entry = {
            "timestamp": datetime.now(pytz.UTC).isoformat(),
            "type": "similarity",
            "batch_id": self.current_batch_id,
            "article1": {
                "id": article1_id,
                "title": article1_title,
                "category": category_name
            },
            "article2": {
                "id": article2_id,
                "title": article2_title,
                "group_size": group_size
            },
            "similarity_score": similarity_score,
            "threshold": threshold,  # This now contains the adaptive threshold
            "decision": decision
        }
        
        # Log to text file with color indicators for decisions
        result_indicator = "✅ MATCH" if decision == "match" else "❌ NO MATCH"
        logger.info(f"SBERT Similarity: '{article1_title}' ↔ '{article2_title}'")
        logger.info(f"  Score: {similarity_score:.4f} (Adaptive Threshold: {threshold}) - {result_indicator}")
        if category_name:
            logger.info(f"  Category: {category_name}")
        if group_size:
            logger.info(f"  Group size: {group_size} articles")
        
        # Write to JSON log
        json_logs.append(log_entry)
        self._write_json_log()

    
    def grouping_decision(self, decision_type, article, group=None, reason=None):
        """Log final grouping decision for an article"""
        article_id = getattr(article, 'id', 'unknown')
        article_title = getattr(article, 'title', 'unknown')[:100]
        
        log_entry = {
            "timestamp": datetime.now(pytz.UTC).isoformat(),
            "type": "grouping_decision",
            "batch_id": self.current_batch_id,
            "article_id": article_id,
            "article_title": article_title,
            "decision": decision_type,
            "reason": reason
        }
        
        if group:
            group_id = getattr(group, 'group_id', 'unknown')
            group_title = getattr(group, 'title', 'unknown')[:100]
            log_entry["group"] = {
                "id": group_id,
                "title": group_title
            }
            
            # Log to text file
            logger.info(f"GROUPING DECISION: '{article_title}'")
            logger.info(f"  Decision: {decision_type.upper()}")
            logger.info(f"  Group: '{group_title}' (ID: {group_id})")
            if reason:
                logger.info(f"  Reason: {reason}")
        else:
            # Log to text file
            logger.info(f"GROUPING DECISION: '{article_title}'")
            logger.info(f"  Decision: {decision_type.upper()}")
            if reason:
                logger.info(f"  Reason: {reason}")
        
        # Write to JSON log
        json_logs.append(log_entry)
        self._write_json_log()
    
    def batch_summary(self, total_processed, groups_created, standalone_articles, added_to_existing):
        """Log summary statistics for a batch"""
        log_entry = {
            "timestamp": datetime.now(pytz.UTC).isoformat(),
            "type": "batch_summary",
            "batch_id": self.current_batch_id,
            "total_processed": total_processed,
            "groups_created": groups_created,
            "standalone_articles": standalone_articles,
            "added_to_existing": added_to_existing
        }
        
        # Log to text file
        logger.info(f"=== Batch Summary (ID: {self.current_batch_id}) ===")
        logger.info(f"  Total articles processed: {total_processed}")
        logger.info(f"  New groups created: {groups_created}")
        logger.info(f"  Standalone articles: {standalone_articles}")
        logger.info(f"  Added to existing groups: {added_to_existing}")
        
        # Write to JSON log
        json_logs.append(log_entry)
        self._write_json_log()
    
    def _write_json_log(self):
        """Write the current state of json_logs to the file"""
        try:
            with open(json_log_file, 'w', encoding='utf-8') as f:
                json.dump(json_logs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error writing to JSON log: {e}")


# Create an instance to be imported elsewhere
grouping_logger = GroupingLogger()