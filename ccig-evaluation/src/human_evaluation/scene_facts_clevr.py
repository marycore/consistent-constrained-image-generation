"""ASP facts for a human-annotated CLEVR image."""
from __future__ import annotations

def bbox_center(bbox:list) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

def pairwise_relations(objects: dict) -> list[tuple[int, int, str]]:
    """objects: from bb. Returns (from_id, to_id, direction) for every
    ordered pair whose regions are related by the background.lp adjacency table."""
    relations: list[tuple[int, int, str]] = []
    for obj1 in objects:
        props1 = objects[obj1]
        id_a = obj1
        c1_x, c1_y = bbox_center(props1['bbox'])
        for obj2 in objects:
            props2 = objects[obj2]
            id_b = obj2
            if id_a == id_b:
                continue
            c2_x, c2_y = bbox_center(props2['bbox'])
            if c1_x<c2_x:
                relations.append((id_a, id_b, "left"))
                relations.append((id_b, id_a, "right"))
            if c1_y<c2_y:
                relations.append((id_a, id_b, "behind"))
                relations.append((id_b, id_a, "front"))
    return relations
    
def build_scene_facts_human(objects):
    lines = [f"object({obj})." for obj in objects]
    for obj in objects:
        props = objects[obj]
        lines.append(f"hasProperty({obj},color,{props['color']}).")
        lines.append(f"hasProperty({obj},shape,{props['shape']}).")
        lines.append(f"hasProperty({obj},material,{props['material']}).")
        lines.append(f"hasProperty({obj},region,{props['region']}).")
    
    relations = pairwise_relations(objects)
    for id_a, id_b, direction in pairwise_relations(objects):
        lines.append(f"hasRelationship({id_a},{id_b},{direction}).")
    return "\n".join(lines)
