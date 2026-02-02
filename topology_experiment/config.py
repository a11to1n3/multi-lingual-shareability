"""
Cross-linguistic Topological Invariance Experiment Configuration
"""

# Languages (ISO 639-3 codes for MultiBLiMP)
LANGUAGES = [
    "eng",  # English (high-resource, SVO)
    "tur",  # Turkish (low-resource, SOV, agglutinative)
    "fin",  # Finnish (mid-resource, free order, agglutinative)
    "rus",  # Russian (mid-resource, free order, fusional)
    "sme",  # Northern Sami (low-resource, SOV, agglutinative)
]

# Phenomena to compare (must exist in all selected languages)
PHENOMENA = [
    "SV-#",   # Subject-verb agreement (number)
    "SV-P",   # Subject-verb agreement (person)
    "SV-G",   # Subject-verb agreement (gender)
]

# Model configuration
MODEL_NAME = "bigscience/bloom-560m"  # Multilingual (46 languages, 24 layers)
LAYERS = [-1, 12, 6]       # Last, mid, early
POOLING = "mean"           # mean | last | first

# Sampling
N_SAMPLES_PER_CONDITION = 200  # per (lang, phenomenon)
RANDOM_SEED = 42

# Topology configuration
PCA_DIM = 50               # Reduce before topology
RIPSER_MAXDIM = 1          # H0 and H1
PERSISTENCE_IMAGE_SIZE = 50
PERSISTENCE_IMAGE_SPREAD = 0.1

# Output
RESULTS_DIR = "/home/duypham/Documents/Multi/topology_experiment/results"
