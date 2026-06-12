import re
from typing import Any

import networkx as nx

from ..utils.helpers import extract_entities


class GraphRetriever:
    def __init__(self, max_hops: int = 2):
        self.graph = nx.DiGraph()
        self.max_hops = max_hops

    def build_from_chunks(self, chunks: list[dict[str, Any]]):
        for chunk in chunks:
            content = chunk.get("content", chunk.get("page_content", ""))
            chunk_id = chunk.get("id", str(id(chunk)))

            entities = extract_entities(content)
            self.graph.add_node(chunk_id, type="chunk", content=content, metadata=chunk.get("metadata", {}))

            for entity in entities:
                if not self.graph.has_node(entity):
                    self.graph.add_node(entity, type="entity")
                self.graph.add_edge(chunk_id, entity, relation="mentions")
                self.graph.add_edge(entity, chunk_id, relation="appears_in")

    def add_relationship(self, source: str, target: str, relation: str = "related_to"):
        if not self.graph.has_node(source):
            self.graph.add_node(source, type="entity")
        if not self.graph.has_node(target):
            self.graph.add_node(target, type="entity")
        self.graph.add_edge(source, target, relation=relation)

    def traverse(
        self,
        seed_chunks: list[dict[str, Any]],
        max_hops: int | None = None,
        edge_types: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        hops = max_hops or self.max_hops
        start_nodes = set()

        for chunk in seed_chunks:
            content = chunk.get("content", chunk.get("page_content", ""))
            entities = extract_entities(content)
            start_nodes.update(entities)

            cid = chunk.get("id", "")
            if cid and self.graph.has_node(cid):
                start_nodes.add(cid)

        related_chunks = set()
        visited = set()

        for node in start_nodes:
            if node not in self.graph:
                continue
            for neighbor in nx.bfs_edges(self.graph, node, depth_limit=hops):
                src, tgt = neighbor
                if edge_types:
                    edge_data = self.graph.get_edge_data(src, tgt)
                    if edge_data and edge_data.get("relation") not in edge_types:
                        continue

                for n in (src, tgt):
                    if n not in visited:
                        visited.add(n)
                        node_data = self.graph.nodes[n]
                        if node_data.get("type") == "chunk":
                            related_chunks.add(n)

        results = []
        for cid in related_chunks:
            node_data = self.graph.nodes[cid]
            results.append({
                "id": cid,
                "content": node_data.get("content", ""),
                "metadata": node_data.get("metadata", {}),
                "score": 1.0,
                "source": "graph",
            })
        return results
