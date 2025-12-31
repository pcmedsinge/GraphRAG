"""
Exercise 2.1: Building a Simple Knowledge Graph Manually
========================================================

Goal: Create a knowledge graph from scratch to deeply understand
the structure that Graph RAG builds automatically.

This exercise will help you:
1. Understand nodes, edges, and properties
2. Create healthcare entities and relationships
3. Query the graph manually
4. Visualize the knowledge structure

Time: ~1 hour
"""

import os
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from collections import defaultdict

# =============================================================================
# STEP 1: Define Graph Data Structures
# =============================================================================

@dataclass
class Entity:
    """A node in our knowledge graph."""
    id: str
    name: str
    entity_type: str  # Condition, Medication, Drug_Class, Lab_Test, etc.
    properties: Dict = field(default_factory=dict)
    
    def __hash__(self):
        return hash(self.id)
    
    def __repr__(self):
        return f"{self.entity_type}:{self.name}"


@dataclass 
class Relationship:
    """An edge in our knowledge graph."""
    source_id: str
    target_id: str
    relationship_type: str  # TREATS, CAUSES, INTERACTS_WITH, etc.
    properties: Dict = field(default_factory=dict)
    
    def __repr__(self):
        return f"({self.source_id})-[{self.relationship_type}]->({self.target_id})"


class SimpleKnowledgeGraph:
    """A simple in-memory knowledge graph implementation."""
    
    def __init__(self):
        self.entities: Dict[str, Entity] = {}
        self.relationships: List[Relationship] = []
        # Index for fast lookups
        self.outgoing_edges: Dict[str, List[Relationship]] = defaultdict(list)
        self.incoming_edges: Dict[str, List[Relationship]] = defaultdict(list)
        self.type_index: Dict[str, List[str]] = defaultdict(list)
    
    def add_entity(self, entity: Entity) -> None:
        """Add an entity (node) to the graph."""
        self.entities[entity.id] = entity
        self.type_index[entity.entity_type].append(entity.id)
    
    def add_relationship(self, rel: Relationship) -> None:
        """Add a relationship (edge) to the graph."""
        self.relationships.append(rel)
        self.outgoing_edges[rel.source_id].append(rel)
        self.incoming_edges[rel.target_id].append(rel)
    
    def get_entity(self, entity_id: str) -> Optional[Entity]:
        """Get an entity by ID."""
        return self.entities.get(entity_id)
    
    def get_entities_by_type(self, entity_type: str) -> List[Entity]:
        """Get all entities of a specific type."""
        return [self.entities[eid] for eid in self.type_index.get(entity_type, [])]
    
    def get_neighbors(self, entity_id: str, direction: str = "both") -> List[tuple]:
        """Get neighboring entities with their relationship types."""
        neighbors = []
        
        if direction in ("out", "both"):
            for rel in self.outgoing_edges.get(entity_id, []):
                target = self.entities.get(rel.target_id)
                if target:
                    neighbors.append((target, rel.relationship_type, "outgoing"))
        
        if direction in ("in", "both"):
            for rel in self.incoming_edges.get(entity_id, []):
                source = self.entities.get(rel.source_id)
                if source:
                    neighbors.append((source, rel.relationship_type, "incoming"))
        
        return neighbors
    
    def find_path(self, start_id: str, end_id: str, max_depth: int = 4) -> List[List]:
        """Find paths between two entities (simple BFS)."""
        if start_id not in self.entities or end_id not in self.entities:
            return []
        
        # BFS to find paths
        queue = [(start_id, [start_id])]
        visited = {start_id}
        paths = []
        
        while queue and len(paths) < 5:  # Limit to 5 paths
            current_id, path = queue.pop(0)
            
            if len(path) > max_depth:
                continue
                
            if current_id == end_id:
                paths.append(path)
                continue
            
            for neighbor, rel_type, direction in self.get_neighbors(current_id):
                if neighbor.id not in visited:
                    visited.add(neighbor.id)
                    queue.append((neighbor.id, path + [f"--[{rel_type}]-->", neighbor.id]))
        
        return paths
    
    def query_by_relationship(self, rel_type: str) -> List[tuple]:
        """Get all entity pairs with a specific relationship type."""
        results = []
        for rel in self.relationships:
            if rel.relationship_type == rel_type:
                source = self.entities.get(rel.source_id)
                target = self.entities.get(rel.target_id)
                if source and target:
                    results.append((source, target, rel.properties))
        return results
    
    def stats(self) -> Dict:
        """Get graph statistics."""
        return {
            "total_entities": len(self.entities),
            "total_relationships": len(self.relationships),
            "entity_types": dict([(k, len(v)) for k, v in self.type_index.items()]),
            "relationship_types": dict([(r.relationship_type, 0) for r in self.relationships])
        }


# =============================================================================
# STEP 2: Build Healthcare Knowledge Graph
# =============================================================================

def build_healthcare_graph() -> SimpleKnowledgeGraph:
    """Build a sample healthcare knowledge graph."""
    
    kg = SimpleKnowledgeGraph()
    
    # -------------------------------------------------------------------------
    # Add Conditions (Diseases)
    # -------------------------------------------------------------------------
    conditions = [
        Entity("cond_diabetes_t2", "Type 2 Diabetes", "Condition", 
               {"icd10": "E11", "prevalence": "high"}),
        Entity("cond_hypertension", "Hypertension", "Condition",
               {"icd10": "I10", "prevalence": "high"}),
        Entity("cond_heart_failure", "Heart Failure (HFrEF)", "Condition",
               {"icd10": "I50.2", "prevalence": "moderate"}),
        Entity("cond_ckd", "Chronic Kidney Disease", "Condition",
               {"icd10": "N18", "prevalence": "moderate"}),
        Entity("cond_dkd", "Diabetic Kidney Disease", "Condition",
               {"icd10": "E11.65", "prevalence": "moderate"}),
        Entity("cond_uti", "Urinary Tract Infection", "Condition",
               {"icd10": "N39.0", "prevalence": "high"}),
    ]
    
    # -------------------------------------------------------------------------
    # Add Drug Classes
    # -------------------------------------------------------------------------
    drug_classes = [
        Entity("class_sglt2", "SGLT2 Inhibitors", "Drug_Class",
               {"mechanism": "Sodium-glucose co-transporter 2 inhibition"}),
        Entity("class_ace", "ACE Inhibitors", "Drug_Class",
               {"mechanism": "Angiotensin-converting enzyme inhibition"}),
        Entity("class_arb", "ARBs", "Drug_Class",
               {"mechanism": "Angiotensin II receptor blockade"}),
        Entity("class_metformin", "Biguanides", "Drug_Class",
               {"mechanism": "Hepatic glucose production reduction"}),
        Entity("class_beta_blocker", "Beta Blockers", "Drug_Class",
               {"mechanism": "Beta-adrenergic receptor blockade"}),
        Entity("class_glp1", "GLP-1 Agonists", "Drug_Class",
               {"mechanism": "Glucagon-like peptide-1 receptor activation"}),
    ]
    
    # -------------------------------------------------------------------------
    # Add Specific Medications
    # -------------------------------------------------------------------------
    medications = [
        Entity("med_metformin", "Metformin", "Medication",
               {"typical_dose": "500-2000mg daily", "route": "oral"}),
        Entity("med_empagliflozin", "Empagliflozin", "Medication",
               {"typical_dose": "10-25mg daily", "route": "oral", "brand": "Jardiance"}),
        Entity("med_dapagliflozin", "Dapagliflozin", "Medication",
               {"typical_dose": "5-10mg daily", "route": "oral", "brand": "Farxiga"}),
        Entity("med_lisinopril", "Lisinopril", "Medication",
               {"typical_dose": "5-40mg daily", "route": "oral"}),
        Entity("med_losartan", "Losartan", "Medication",
               {"typical_dose": "25-100mg daily", "route": "oral"}),
        Entity("med_carvedilol", "Carvedilol", "Medication",
               {"typical_dose": "3.125-25mg twice daily", "route": "oral"}),
        Entity("med_semaglutide", "Semaglutide", "Medication",
               {"typical_dose": "0.25-2mg weekly", "route": "subcutaneous", "brand": "Ozempic"}),
    ]
    
    # -------------------------------------------------------------------------
    # Add Lab Tests
    # -------------------------------------------------------------------------
    lab_tests = [
        Entity("lab_hba1c", "HbA1c", "Lab_Test",
               {"normal_range": "<5.7%", "diabetes_target": "<7%"}),
        Entity("lab_egfr", "eGFR", "Lab_Test",
               {"normal_range": ">90 mL/min/1.73m2", "unit": "mL/min/1.73m2"}),
        Entity("lab_potassium", "Serum Potassium", "Lab_Test",
               {"normal_range": "3.5-5.0 mEq/L"}),
        Entity("lab_creatinine", "Serum Creatinine", "Lab_Test",
               {"normal_range": "0.7-1.3 mg/dL"}),
    ]
    
    # Add all entities to graph
    for entity in conditions + drug_classes + medications + lab_tests:
        kg.add_entity(entity)
    
    # -------------------------------------------------------------------------
    # Add Relationships
    # -------------------------------------------------------------------------
    
    # Medication → Drug Class (BELONGS_TO)
    kg.add_relationship(Relationship("med_metformin", "class_metformin", "BELONGS_TO"))
    kg.add_relationship(Relationship("med_empagliflozin", "class_sglt2", "BELONGS_TO"))
    kg.add_relationship(Relationship("med_dapagliflozin", "class_sglt2", "BELONGS_TO"))
    kg.add_relationship(Relationship("med_lisinopril", "class_ace", "BELONGS_TO"))
    kg.add_relationship(Relationship("med_losartan", "class_arb", "BELONGS_TO"))
    kg.add_relationship(Relationship("med_carvedilol", "class_beta_blocker", "BELONGS_TO"))
    kg.add_relationship(Relationship("med_semaglutide", "class_glp1", "BELONGS_TO"))
    
    # Drug Class → Condition (TREATS)
    kg.add_relationship(Relationship("class_metformin", "cond_diabetes_t2", "TREATS",
                                     {"line": "first", "evidence": "strong"}))
    kg.add_relationship(Relationship("class_sglt2", "cond_diabetes_t2", "TREATS",
                                     {"line": "second", "evidence": "strong"}))
    kg.add_relationship(Relationship("class_sglt2", "cond_heart_failure", "TREATS",
                                     {"evidence": "strong", "note": "regardless of diabetes"}))
    kg.add_relationship(Relationship("class_sglt2", "cond_ckd", "PROTECTS",
                                     {"evidence": "strong", "condition": "eGFR > 20"}))
    kg.add_relationship(Relationship("class_ace", "cond_hypertension", "TREATS",
                                     {"line": "first", "evidence": "strong"}))
    kg.add_relationship(Relationship("class_ace", "cond_heart_failure", "TREATS",
                                     {"evidence": "strong"}))
    kg.add_relationship(Relationship("class_ace", "cond_dkd", "PROTECTS",
                                     {"evidence": "strong"}))
    kg.add_relationship(Relationship("class_arb", "cond_hypertension", "TREATS"))
    kg.add_relationship(Relationship("class_arb", "cond_heart_failure", "TREATS"))
    kg.add_relationship(Relationship("class_beta_blocker", "cond_heart_failure", "TREATS"))
    kg.add_relationship(Relationship("class_glp1", "cond_diabetes_t2", "TREATS"))
    
    # Condition → Condition (COMORBID_WITH / CAUSES)
    kg.add_relationship(Relationship("cond_diabetes_t2", "cond_ckd", "CAUSES",
                                     {"mechanism": "microvascular damage"}))
    kg.add_relationship(Relationship("cond_diabetes_t2", "cond_hypertension", "COMORBID_WITH",
                                     {"frequency": "common"}))
    kg.add_relationship(Relationship("cond_hypertension", "cond_heart_failure", "CAUSES"))
    kg.add_relationship(Relationship("cond_hypertension", "cond_ckd", "CAUSES"))
    
    # Drug Class → Condition (CONTRAINDICATED_IN / INCREASES_RISK)
    kg.add_relationship(Relationship("class_metformin", "cond_ckd", "CONTRAINDICATED_IN",
                                     {"condition": "eGFR < 30"}))
    kg.add_relationship(Relationship("class_sglt2", "cond_uti", "INCREASES_RISK",
                                     {"note": "genital infections more common"}))
    kg.add_relationship(Relationship("class_ace", "cond_ckd", "REQUIRES_MONITORING",
                                     {"note": "monitor potassium and creatinine"}))
    
    # Drug Class → Lab Test (MONITORED_BY)
    kg.add_relationship(Relationship("class_metformin", "lab_egfr", "MONITORED_BY"))
    kg.add_relationship(Relationship("class_metformin", "lab_hba1c", "MONITORED_BY"))
    kg.add_relationship(Relationship("class_ace", "lab_potassium", "MONITORED_BY"))
    kg.add_relationship(Relationship("class_ace", "lab_creatinine", "MONITORED_BY"))
    kg.add_relationship(Relationship("class_sglt2", "lab_egfr", "MONITORED_BY"))
    
    # Drug interactions
    kg.add_relationship(Relationship("class_ace", "class_arb", "INTERACTS_WITH",
                                     {"severity": "major", "note": "avoid combination"}))
    
    return kg


# =============================================================================
# STEP 3: Query Examples
# =============================================================================

def demonstrate_queries(kg: SimpleKnowledgeGraph):
    """Demonstrate various graph queries."""
    
    print("\n" + "=" * 70)
    print("GRAPH QUERY DEMONSTRATIONS")
    print("=" * 70)
    
    # Query 1: What treats diabetes?
    print("\n📋 Query 1: What treats Type 2 Diabetes?")
    print("-" * 50)
    for rel in kg.incoming_edges.get("cond_diabetes_t2", []):
        if rel.relationship_type == "TREATS":
            source = kg.get_entity(rel.source_id)
            print(f"  → {source.name} ({source.entity_type})")
            if rel.properties:
                print(f"    Properties: {rel.properties}")
    
    # Query 2: All neighbors of SGLT2 inhibitors
    print("\n📋 Query 2: All relationships for SGLT2 Inhibitors")
    print("-" * 50)
    for neighbor, rel_type, direction in kg.get_neighbors("class_sglt2"):
        arrow = "→" if direction == "outgoing" else "←"
        print(f"  {arrow} [{rel_type}] {neighbor.name} ({neighbor.entity_type})")
    
    # Query 3: Find path from Diabetes to Heart Failure
    print("\n📋 Query 3: How are Diabetes and Heart Failure connected?")
    print("-" * 50)
    paths = kg.find_path("cond_diabetes_t2", "cond_heart_failure")
    for i, path in enumerate(paths, 1):
        readable_path = []
        for item in path:
            if item.startswith("--["):
                readable_path.append(item)
            else:
                entity = kg.get_entity(item)
                readable_path.append(entity.name if entity else item)
        print(f"  Path {i}: {' '.join(readable_path)}")
    
    # Query 4: What needs monitoring?
    print("\n📋 Query 4: Medications that require lab monitoring")
    print("-" * 50)
    for source, target, props in kg.query_by_relationship("MONITORED_BY"):
        print(f"  {source.name} → monitored by → {target.name}")
    
    # Query 5: Complex - Find treatments that help multiple conditions
    print("\n📋 Query 5: Drug classes that treat MULTIPLE conditions")
    print("-" * 50)
    drug_conditions = defaultdict(list)
    for rel in kg.relationships:
        if rel.relationship_type in ("TREATS", "PROTECTS"):
            drug_conditions[rel.source_id].append(rel.target_id)
    
    for drug_id, conditions in drug_conditions.items():
        if len(conditions) >= 2:
            drug = kg.get_entity(drug_id)
            condition_names = [kg.get_entity(c).name for c in conditions]
            print(f"  {drug.name}: {', '.join(condition_names)}")


# =============================================================================
# STEP 4: Visualization
# =============================================================================

def visualize_graph(kg: SimpleKnowledgeGraph, output_file: str = "healthcare_graph.html"):
    """Create an interactive visualization of the graph."""
    
    try:
        from pyvis.network import Network
        
        # Create network
        net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white")
        net.barnes_hut()
        
        # Color mapping for entity types
        colors = {
            "Condition": "#ff6b6b",      # Red
            "Drug_Class": "#4ecdc4",     # Teal
            "Medication": "#45b7d1",     # Blue
            "Lab_Test": "#96ceb4",       # Green
        }
        
        # Add nodes
        for entity_id, entity in kg.entities.items():
            color = colors.get(entity.entity_type, "#ffffff")
            title = f"{entity.entity_type}\n{json.dumps(entity.properties, indent=2)}"
            net.add_node(entity_id, label=entity.name, color=color, title=title)
        
        # Add edges
        for rel in kg.relationships:
            net.add_edge(rel.source_id, rel.target_id, 
                        label=rel.relationship_type,
                        title=json.dumps(rel.properties) if rel.properties else "")
        
        # Save
        net.save_graph(output_file)
        print(f"\n✅ Graph visualization saved to: {output_file}")
        print("   Open this file in a browser to explore interactively!")
        
    except ImportError:
        print("\n⚠️  pyvis not installed. Run: pip install pyvis")
        print("   Falling back to text representation...")
        print_graph_text(kg)


def print_graph_text(kg: SimpleKnowledgeGraph):
    """Print text representation of the graph."""
    print("\n📊 GRAPH STRUCTURE (Text View)")
    print("=" * 50)
    
    for entity_type in kg.type_index.keys():
        print(f"\n[{entity_type}]")
        for entity_id in kg.type_index[entity_type]:
            entity = kg.entities[entity_id]
            print(f"  • {entity.name}")
            # Show outgoing relationships
            for rel in kg.outgoing_edges.get(entity_id, []):
                target = kg.entities.get(rel.target_id)
                if target:
                    print(f"    └─[{rel.relationship_type}]→ {target.name}")


# =============================================================================
# STEP 5: Answer Complex Questions Using Graph
# =============================================================================

def graph_based_qa(kg: SimpleKnowledgeGraph, question: str):
    """
    Answer questions using graph traversal.
    This simulates what Graph RAG does automatically!
    """
    
    print(f"\n❓ Question: {question}")
    print("-" * 60)
    
    # Example: Patient with diabetes, heart failure, and CKD
    if "diabetes" in question.lower() and "heart failure" in question.lower():
        print("🔍 Graph traversal strategy:")
        print("   1. Find entities: Diabetes, Heart Failure, (CKD)")
        print("   2. Find treatments for each condition")
        print("   3. Find intersection (treats multiple)")
        print("   4. Check for contraindications")
        
        # Find treatments
        diabetes_treatments = set()
        hf_treatments = set()
        ckd_protectors = set()
        
        for rel in kg.incoming_edges.get("cond_diabetes_t2", []):
            if rel.relationship_type == "TREATS":
                diabetes_treatments.add(rel.source_id)
        
        for rel in kg.incoming_edges.get("cond_heart_failure", []):
            if rel.relationship_type == "TREATS":
                hf_treatments.add(rel.source_id)
        
        for rel in kg.incoming_edges.get("cond_ckd", []):
            if rel.relationship_type == "PROTECTS":
                ckd_protectors.add(rel.source_id)
        
        # Find intersection
        multi_benefit = diabetes_treatments & hf_treatments
        triple_benefit = multi_benefit & ckd_protectors
        
        print("\n📊 Results from graph traversal:")
        print(f"   Diabetes treatments: {[kg.get_entity(e).name for e in diabetes_treatments]}")
        print(f"   Heart failure treatments: {[kg.get_entity(e).name for e in hf_treatments]}")
        print(f"   CKD protectors: {[kg.get_entity(e).name for e in ckd_protectors]}")
        print(f"\n   ✨ Multi-condition benefit: {[kg.get_entity(e).name for e in multi_benefit]}")
        print(f"   ✨ Triple benefit (DM + HF + CKD): {[kg.get_entity(e).name for e in triple_benefit]}")
        
        # Check contraindications
        print("\n   ⚠️  Checking contraindications...")
        for drug_id in triple_benefit:
            for rel in kg.outgoing_edges.get(drug_id, []):
                if rel.relationship_type in ("CONTRAINDICATED_IN", "INCREASES_RISK"):
                    target = kg.get_entity(rel.target_id)
                    print(f"      {kg.get_entity(drug_id).name}: {rel.relationship_type} → {target.name}")
                    if rel.properties:
                        print(f"         Note: {rel.properties}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Exercise 2.1: Building a Simple Knowledge Graph")
    print("=" * 70)
    
    # Build the graph
    print("\n🏗️  Building healthcare knowledge graph...")
    kg = build_healthcare_graph()
    
    # Show statistics
    stats = kg.stats()
    print(f"\n📊 Graph Statistics:")
    print(f"   Total entities: {stats['total_entities']}")
    print(f"   Total relationships: {stats['total_relationships']}")
    print(f"   Entity types: {stats['entity_types']}")
    
    input("\nPress Enter to see query demonstrations...")
    
    # Demonstrate queries
    demonstrate_queries(kg)
    
    input("\nPress Enter to see visualization...")
    
    # Visualize
    visualize_graph(kg)
    
    input("\nPress Enter to see graph-based Q&A...")
    
    # Complex Q&A
    graph_based_qa(kg, 
        "What medication would benefit a patient with diabetes, heart failure, and CKD?")
    
    print("\n" + "=" * 70)
    print("🎯 KEY LEARNINGS:")
    print("=" * 70)
    print("""
    1. Knowledge graphs EXPLICITLY model relationships
       - Entities (nodes) have types and properties
       - Relationships (edges) connect entities with meaning
    
    2. Graph queries can:
       - Find all treatments for a condition
       - Discover multi-hop connections
       - Find entities matching multiple criteria
       - Check for contraindications
    
    3. This is what Graph RAG automates:
       - Extracts entities from text (like we defined manually)
       - Identifies relationships (like we added manually)
       - Builds the graph structure
       - Enables relationship-aware retrieval
    
    4. Next: Exercise 2.2 - Visualize and explore graph structure
    """)
