"""
Export a NetworkX temporal event graph to Neo4j.

NetworkX is the working graph; Neo4j is the persistent graph database.
"""

import os
from typing import Any, Optional

import networkx as nx

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False


# Map NetworkX node_type → Neo4j labels
_NODE_LABELS: dict[str, list[str]] = {
    "Event": ["Event"],
    "Location": ["Entity", "Location"],
    "Org": ["Entity", "Organization"],
    "Person": ["Entity", "Person"],
}

# Map NetworkX edge rel → Neo4j relationship type
_REL_TYPES: dict[str, str] = {
    "HAS_LOCATION": "HAS_LOCATION",
    "HAS_ORG": "HAS_ORGANIZATION",
    "HAS_PERSON": "HAS_PERSON",
    "BEFORE": "BEFORE",
    "AFTER": "AFTER",
    "SIMILAR": "SIMILAR",
    "OCCURS_AT": "OCCURS_AT",
}


def _neo4j_safe_props(attrs: dict[str, Any]) -> dict[str, Any]:
    """Keep only primitive properties Neo4j can store."""
    safe: dict[str, Any] = {}
    for key, value in attrs.items():
        if key == "node_type":
            continue
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            safe[key] = value
    return safe


class Neo4jGraphExporter:
    """Persist a NetworkX MultiDiGraph into Neo4j."""

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
    ) -> None:
        if not NEO4J_AVAILABLE:
            raise ImportError(
                "neo4j driver is not installed. Run: pip install neo4j"
            )
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jGraphExporter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _run(self, query: str, **params: Any) -> None:
        with self._driver.session(database=self._database) as session:
            session.run(query, **params)

    def ensure_indexes(self) -> None:
        """Create indexes used by MERGE lookups."""
        self._run("CREATE INDEX event_nx_id IF NOT EXISTS FOR (n:Event) ON (n.nx_id)")
        self._run("CREATE INDEX entity_nx_id IF NOT EXISTS FOR (n:Entity) ON (n.nx_id)")
        self._run("CREATE INDEX time_iso IF NOT EXISTS FOR (n:Time) ON (n.iso)")

    def clear_graph(self) -> None:
        self._run("MATCH (n) DETACH DELETE n")

    def export(
        self,
        graph: nx.MultiDiGraph,
        *,
        clear_existing: bool = False,
        add_time_nodes: bool = True,
    ) -> dict[str, int]:
        """
        Write nodes and relationships from NetworkX into Neo4j.

        Returns counts of nodes/edges written from the source graph.
        """
        if clear_existing:
            self.clear_graph()

        self.ensure_indexes()

        with self._driver.session(database=self._database) as session:
            # --- Nodes ---
            for node_id, attrs in graph.nodes(data=True):
                node_type = attrs.get("node_type", "Unknown")
                labels = _NODE_LABELS.get(node_type, ["Node"])
                props = _neo4j_safe_props(attrs)
                props["nx_id"] = node_id

                label_clause = ":".join(labels)
                session.run(
                    f"MERGE (n:{label_clause} {{nx_id: $nx_id}}) SET n += $props",
                    nx_id=node_id,
                    props=props,
                )

                if add_time_nodes and node_type == "Event":
                    time_iso = attrs.get("time_iso", "")
                    if time_iso:
                        session.run(
                            "MERGE (t:Time {iso: $iso}) SET t.nx_id = $time_id",
                            iso=time_iso,
                            time_id=f"time:{time_iso}",
                        )
                        session.run(
                            """
                            MATCH (e:Event {nx_id: $event_id})
                            MATCH (t:Time {iso: $iso})
                            MERGE (e)-[:OCCURS_AT]->(t)
                            """,
                            event_id=node_id,
                            iso=time_iso,
                        )

            # --- Edges ---
            for u, v, _key, attrs in graph.edges(keys=True, data=True):
                rel = attrs.get("rel", "RELATED")
                rel_type = _REL_TYPES.get(rel, rel)
                edge_props = _neo4j_safe_props(attrs)

                session.run(
                    f"""
                    MATCH (a {{nx_id: $u}})
                    MATCH (b {{nx_id: $v}})
                    MERGE (a)-[r:{rel_type}]->(b)
                    SET r += $props
                    """,
                    u=u,
                    v=v,
                    props=edge_props,
                )

        return {
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
        }


def export_to_neo4j(
    graph: nx.MultiDiGraph,
    *,
    uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: str = "neo4j",
    clear_existing: bool = False,
    add_time_nodes: bool = True,
) -> dict[str, Any]:
    """
    Convenience wrapper: export a NetworkX graph to Neo4j using env defaults.

    Environment variables:
      - NEO4J_URI      (default: bolt://localhost:7687)
      - NEO4J_USER     (default: neo4j)
      - NEO4J_PASSWORD (required unless passed explicitly)
    """
    uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = user or os.environ.get("NEO4J_USER", "neo4j")
    password = password or os.environ.get("NEO4J_PASSWORD", "")

    if not password:
        raise ValueError(
            "Neo4j password is required. Set NEO4J_PASSWORD or pass --neo4j_password."
        )

    with Neo4jGraphExporter(uri, user, password, database) as exporter:
        counts = exporter.export(
            graph,
            clear_existing=clear_existing,
            add_time_nodes=add_time_nodes,
        )

    return {
        "uri": uri,
        "database": database,
        **counts,
    }
