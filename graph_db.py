import os
import logging
import hashlib
import json
from functools import lru_cache
from datetime import datetime
from typing import Any, Dict, List, Optional
from neo4j import GraphDatabase, Driver, Session, Result
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class GraphDB:
    """
    Robust Neo4j connection handler optimized for Neo4j Aura (remote) integration.
    """

    def __init__(self):
        # Force load environment variables with override to handle system-level conflicts
        load_dotenv(override=True)
        
        self.uri = os.getenv("NEO4J_URI")
        self.user = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        
        # 1. Debug Mode (Safe)
        logger.info(f"DEBUG: Attempting connection to URI: {self.uri}")
        logger.info(f"DEBUG: Using Username: {self.user}")

        # 2. Fail Fast if variables missing
        if not all([self.uri, self.user, self.password]):
            missing = [k for k, v in {"NEO4J_URI": self.uri, "NEO4J_USERNAME": self.user, "NEO4J_PASSWORD": self.password}.items() if not v]
            error_msg = f"Missing Neo4j configuration: {', '.join(missing)}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        self._driver: Optional[Driver] = None
        self._connect()

    def _connect(self):
        """Initializes the Neo4j driver with robust error handling for Aura."""
        try:
            self._driver = GraphDatabase.driver(
                self.uri, 
                auth=(self.user, self.password),
                max_connection_lifetime=30 * 60,
                max_connection_pool_size=50,
            )
            # Immediate connectivity test
            self._driver.verify_connectivity()
            logger.info("Successfully authenticated and connected to Neo4j Aura.")
            self.initialize_schema()
        except Exception as e:
            if "Unauthorized" in str(e) or "AuthError" in str(e):
                logger.error("Neo4j Authentication Failed: Check NEO4J_USERNAME and NEO4J_PASSWORD.")
            elif "ServiceUnavailable" in str(e):
                logger.error(f"Neo4j Service Unavailable: Could not reach {self.uri}")
            else:
                logger.error(f"Unexpected Neo4j Connection Error: {e}")
            raise

    def initialize_schema(self):
        """Creates indexes and constraints for Phase 4/5 performance."""
        constraints = [
            "CREATE CONSTRAINT event_id_unique IF NOT EXISTS FOR (e:Event) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE",
            "CREATE INDEX event_timestamp_idx IF NOT EXISTS FOR (e:Event) ON (e.timestamp)"
        ]
        
        for cypher in constraints:
            try:
                self.execute_write(cypher)
            except Exception as e:
                logger.debug(f"Schema initialization note: {e}")

    def close(self):
        """Closes the driver and releases resources."""
        if self._driver:
            self._driver.close()
            logger.info("Neo4j driver closed.")

    def run_query(self, query: str, parameters: Optional[Dict[str, Any]] = None, database: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._driver:
            raise RuntimeError("Driver not initialized.")

        try:
            with self._driver.session(database=database) as session:
                result = session.run(query, parameters)
                return [record.data() for record in result]
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            raise

    def query(self, *args, **kwargs):
        """Alias for run_query for backward compatibility."""
        return self.run_query(*args, **kwargs)

    def execute_write(self, cypher: str, parameters: Optional[Dict[str, Any]] = None, database: Optional[str] = None):
        """
        Executes a write transaction. Useful for creating nodes and relationships.
        """
        if not self._driver:
            raise RuntimeError("Driver not initialized.")

        try:
            with self._driver.session(database=database) as session:
                session.execute_write(lambda tx: tx.run(cypher, parameters))
        except Exception as e:
            logger.error(f"Write transaction failed: {e}")
            raise

    def _get_event_id(self, event: Dict[str, Any]) -> str:
        """Generates a deterministic unique ID for an event."""
        event_str = json.dumps(event, sort_keys=True).encode('utf-8')
        return hashlib.sha256(event_str).hexdigest()

    def insert_event(self, event: Dict[str, Any]) -> str:
        """
        Inserts a structured event with entity linking and type support.
        Labels: Person, Organization, Location, Entity
        """
        event_id = self._get_event_id(event)
        
        # Extract types if provided, default to 'Entity'
        s_type = event.get("subject_type", "Entity")
        o_type = event.get("object_type", "Entity")
        l_type = "Location"

        # Prepare Cypher query with dynamic label assignment and INVOLVED_IN relationship
        cypher = f"""
        // 1. Create/Update Entities with specific labels
        MERGE (s:Entity {{name: $subject}})
        SET s:{s_type}
        
        MERGE (o:Entity {{name: $object}})
        SET o:{o_type}
        
        // 2. Create/Update Location Entity
        MERGE (l:Entity {{name: $location}})
        SET l:{l_type}

        // 3. Create Event node
        MERGE (e:Event {{id: $event_id}})
        ON CREATE SET 
            e.action = $action,
            e.timestamp = datetime($timestamp),
            e.source = $source,
            e.created_at = datetime()
            
        // 4. Link everything
        MERGE (s)-[:INVOLVED_IN {{role: 'subject'}}]->(e)
        MERGE (o)-[:INVOLVED_IN {{role: 'object'}}]->(e)
        MERGE (l)-[:INVOLVED_IN {{role: 'location'}}]->(e)
        
        // Semantic directional links
        MERGE (s)-[:PERFORMED]->(e)
        MERGE (e)-[:AFFECTS]->(o)
        """
        
        params = {
            "event_id": event_id,
            "subject": event["subject"],
            "action": event["action"],
            "object": event["object"],
            "timestamp": event["timestamp"],
            "location": event.get("location", "Unknown"),
            "source": event.get("source", "Unknown")
        }

        try:
            self.execute_write(cypher, params)
            logger.info(f"Event {event_id[:8]} linked with types ({s_type}, {o_type}).")
            return event_id
        except Exception as e:
            logger.error(f"Entity linking failed: {e}")
            raise

    def build_temporal_edges(self, events: List[Dict[str, Any]]):
        """
        Sorts events by timestamp and creates sequential BEFORE relationships.
        """
        if not events or len(events) < 2:
            return

        # 1. Sort events by timestamp (ISO format)
        sorted_events = sorted(events, key=lambda x: x["timestamp"])

        # 2. Create BEFORE relationships between consecutive events
        cypher = """
        MATCH (e1:Event {id: $id1})
        MATCH (e2:Event {id: $id2})
        MERGE (e1)-[:BEFORE]->(e2)
        """

        for i in range(len(sorted_events) - 1):
            id1 = self._get_event_id(sorted_events[i])
            id2 = self._get_event_id(sorted_events[i+1])
            
            try:
                self.execute_write(cypher, {"id1": id1, "id2": id2})
            except Exception as e:
                logger.warning(f"Failed to link events {id1[:8]} and {id2[:8]}: {e}")

        logger.info(f"Created {len(sorted_events) - 1} temporal edges.")

    @lru_cache(maxsize=128)
    def get_events_before(self, event_id: str) -> List[Dict[str, Any]]:
        """Retrieves all events occurring before the specified event."""
        cypher = """
        MATCH (target:Event {id: $event_id})<-[:BEFORE*]-(prev:Event)
        RETURN prev {.*} as event
        ORDER BY prev.timestamp DESC
        """
        try:
            results = self.query(cypher, {"event_id": event_id})
            return [r["event"] for r in results]
        except Exception as e:
            logger.error(f"Failed to fetch events before {event_id}: {e}")
            return []

    @lru_cache(maxsize=128)
    def get_events_after(self, event_id: str) -> List[Dict[str, Any]]:
        """Retrieves all events occurring after the specified event."""
        cypher = """
        MATCH (target:Event {id: $event_id})-[:BEFORE*]->(next:Event)
        RETURN next {.*} as event
        ORDER BY next.timestamp ASC
        """
        try:
            results = self.query(cypher, {"event_id": event_id})
            return [r["event"] for r in results]
        except Exception as e:
            logger.error(f"Failed to fetch events after {event_id}: {e}")
            return []

    @lru_cache(maxsize=256)
    def get_entity_timeline(self, entity_name: str) -> List[Dict[str, Any]]:
        """Retrieves all events an entity was involved in, sorted chronologically."""
        cypher = """
        MATCH (n:Entity {name: $name})-[:INVOLVED_IN]->(e:Event)
        RETURN e {.*} as event
        ORDER BY e.timestamp ASC
        """
        try:
            results = self.query(cypher, {"name": entity_name})
            return [r["event"] for r in results]
        except Exception as e:
            logger.error(f"Failed to fetch timeline for {entity_name}: {e}")
            return []

    def get_event_chain(self, event_id: str, max_hops: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves the chain of events leading up to a specific event (multi-hop reasoning).
        Returns an ordered timeline of events.
        """
        cypher = f"""
        MATCH (target:Event {{id: $event_id}})
        MATCH path = (start:Event)-[:BEFORE*1..{max_hops}]->(target)
        // We want the longest path found within the hop limit
        WITH path, length(path) as len
        ORDER BY len DESC
        LIMIT 1
        RETURN [n in nodes(path) | n {{.*}}] as chain
        """
        try:
            results = self.query(cypher, {"event_id": event_id})
            if results:
                return results[0]["chain"]
            return []
        except Exception as e:
            logger.error(f"Failed to fetch event chain for {event_id}: {e}")
            return []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

if __name__ == "__main__":
    # Example usage
    try:
        with GraphDB() as db:
            # Simple health check query
            result = db.query("RETURN 'Connection Successful' as message")
            print(result)
    except Exception as e:
        print(f"Error: {e}")
