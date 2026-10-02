import json
path_to = '/users/sbsh670/data/ccig-generated-images/gpt-image-2-low/clevr_1_scenes_SAT/analysis.json'
with open(path_to, "r") as f:
    data = json.load(f)

short = data["short"]

for class_name, families in short["family"].items():
    print(f"{class_name}:")
    
    for family_name, values in families.items():
        print(f"  {family_name}")


for class_name, families in short["family"].items():
    print(f"{class_name}:")
    
    for family_name, values in families.items():
        print(f"{values['score']}")
