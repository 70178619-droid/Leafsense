"""Download the seven datasets used for training from Hugging Face."""
from huggingface_hub import snapshot_download
JOBS = [("Project-AgML/cotton_leaf_disease_classification", ["raw/*"]),
        ("AfiqN/mango-leaf-disease", ["data/*"]),
        ("InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification", ["data/*"]),
        ("Project-AgML/rice_leaf_disease_classification", ["data/*"]),
        ("BrandonFors/Plant-Diseases-PlantVillage-Dataset", ["data/*"]),
        ("InriaXagriscienceFM/bread_wheat_wheat_nitrogen_deficiency_and_leaf_rust_classifi", ["data/*"]),
        ("InriaXagriscienceFM/bread_wheat_yellow_rust_19_wheat_classification", ["data/train-00000-of-00004.parquet"])]
for repo, pat in JOBS:
    snapshot_download(repo, repo_type="dataset", allow_patterns=pat, local_dir="data/" + repo.split("/")[1])
    print("done", repo)
