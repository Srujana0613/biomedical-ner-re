"""
Knowledge Graph construction and visualization
"""
import networkx as nx
from typing import List, Dict, Optional
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import logger


class KnowledgeGraph:
    """Build and visualize knowledge graph from entities and relations"""
    
    def __init__(self):
        """Initialize knowledge graph"""
        self.graph = nx.DiGraph()
    
    def build_graph(
        self,
        entities: List[Dict],
        relations: List[Dict]
    ) -> nx.DiGraph:
        """
        Build graph from entities and relations
        
        Args:
            entities: List of entity dictionaries
            relations: List of relation dictionaries
            
        Returns:
            NetworkX directed graph
        """
        self.graph.clear()
        
        # Add nodes (entities)
        for entity in entities:
            self.graph.add_node(
                entity['text'],
                label=entity['label'],
                confidence=entity.get('confidence', 0.0),
                type=entity['label']
            )
        
        # Add edges (relations)
        for relation in relations:
            self.graph.add_edge(
                relation['head_entity'],
                relation['tail_entity'],
                relation=relation['relation_type'],
                confidence=relation.get('confidence', 0.0)
            )
        
        logger.info(
            f"Built knowledge graph: {len(self.graph.nodes)} nodes, "
            f"{len(self.graph.edges)} edges"
        )
        
        return self.graph
    
    def visualize_matplotlib(
        self,
        output_path: Optional[str] = None,
        figsize: tuple = (14, 10)
    ):
        """
        Visualize graph using matplotlib
        
        Args:
            output_path: Path to save visualization (optional)
            figsize: Figure size
        """
        import matplotlib.pyplot as plt
        
        if len(self.graph.nodes) == 0:
            logger.warning("Graph is empty, nothing to visualize")
            return
        
        plt.figure(figsize=figsize)
        
        # Layout
        pos = nx.spring_layout(self.graph, seed=42, k=2, iterations=50)
        
        # Color nodes by type
        node_colors = []
        for node in self.graph.nodes():
            node_type = self.graph.nodes[node].get('type', 'UNKNOWN')
            if node_type == 'CHEM':
                node_colors.append('#90EE90')  # Light green
            elif node_type == 'DISEASE':
                node_colors.append('#FFB6C1')  # Light pink
            elif node_type == 'SYMPTOM':
                node_colors.append('#87CEEB')  # Sky blue
            else:
                node_colors.append('#D3D3D3')  # Light gray
        
        # Draw nodes
        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_color=node_colors,
            node_size=3000,
            alpha=0.9
        )
        
        # Draw labels
        nx.draw_networkx_labels(
            self.graph,
            pos,
            font_size=10,
            font_weight='bold'
        )
        
        # Draw edges
        nx.draw_networkx_edges(
            self.graph,
            pos,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            arrowstyle='->',
            width=2,
            alpha=0.6
        )
        
        # Draw edge labels (relations)
        edge_labels = nx.get_edge_attributes(self.graph, 'relation')
        nx.draw_networkx_edge_labels(
            self.graph,
            pos,
            edge_labels,
            font_size=9,
            font_color='red'
        )
        
        plt.title("Biomedical Knowledge Graph", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved visualization to: {output_path}")
        
        plt.show()
    
    def visualize_pyvis(
        self,
        output_path: str = "knowledge_graph.html",
        height: str = "750px",
        width: str = "100%",
        notebook: bool = False
    ):
        """
        Visualize graph using Pyvis (interactive HTML)
        
        Args:
            output_path: Path to save HTML file
            height: Canvas height
            width: Canvas width
            notebook: Whether running in Jupyter notebook
        """
        try:
            from pyvis.network import Network
        except ImportError:
            logger.error("Pyvis not installed. Using matplotlib instead.")
            self.visualize_matplotlib()
            return
        
        if len(self.graph.nodes) == 0:
            logger.warning("Graph is empty, nothing to visualize")
            return
        
        # Create Pyvis network
        net = Network(
            height=height,
            width=width,
            notebook=notebook,
            directed=True
        )
        
        # Add nodes with colors
        for node in self.graph.nodes():
            node_type = self.graph.nodes[node].get('type', 'UNKNOWN')
            
            if node_type == 'CHEM':
                color = '#90EE90'  # Light green
                shape = 'box'
            elif node_type == 'DISEASE':
                color = '#FFB6C1'  # Light pink
                shape = 'ellipse'
            elif node_type == 'SYMPTOM':
                color = '#87CEEB'  # Sky blue
                shape = 'diamond'
            else:
                color = '#D3D3D3'  # Light gray
                shape = 'dot'
            
            net.add_node(
                node,
                label=node,
                color=color,
                shape=shape,
                title=f"{node_type}: {node}"
            )
        
        # Add edges with labels
        for edge in self.graph.edges():
            source, target = edge
            relation = self.graph.edges[edge].get('relation', '')
            
            net.add_edge(
                source,
                target,
                label=relation,
                title=relation,
                arrows='to'
            )
        
        # Configure physics
        net.set_options("""
        {
            "physics": {
                "enabled": true,
                "stabilization": {
                    "enabled": true,
                    "iterations": 200
                },
                "barnesHut": {
                    "gravitationalConstant": -8000,
                    "centralGravity": 0.3,
                    "springLength": 200,
                    "springConstant": 0.04
                }
            }
        }
        """)
        
        # Save
        net.save_graph(output_path)
        logger.info(f"Saved interactive graph to: {output_path}")
        
        return output_path
    
    def export_json(self, output_path: str):
        """Export graph as JSON"""
        import json
        
        data = {
            'nodes': [
                {
                    'id': node,
                    'label': node,
                    'type': self.graph.nodes[node].get('type', 'UNKNOWN')
                }
                for node in self.graph.nodes()
            ],
            'edges': [
                {
                    'source': edge[0],
                    'target': edge[1],
                    'relation': self.graph.edges[edge].get('relation', '')
                }
                for edge in self.graph.edges()
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported graph to JSON: {output_path}")


def build_and_visualize_graph(
    entities: List[Dict],
    relations: List[Dict],
    output_path: str = "knowledge_graph.html",
    method: str = "pyvis"
) -> str:
    """
    Convenience function to build and visualize graph
    
    Args:
        entities: List of entities
        relations: List of relations
        output_path: Output file path
        method: Visualization method (pyvis or matplotlib)
        
    Returns:
        Path to output file
    """
    kg = KnowledgeGraph()
    kg.build_graph(entities, relations)
    
    if method == "pyvis":
        return kg.visualize_pyvis(output_path)
    else:
        kg.visualize_matplotlib(output_path)
        return output_path
