import os

AVS_ROOT = os.environ.get("PNV_AVS_ROOT", "data/avs")          # AVS dataset: MEG, fixation crops
DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

DIMENSIONS = [
    "metal / artificial", "food", "animal", "clothes", "furniture", "green / plant", "outdoors / garden",
    "transportation", "brown / wood", "body", "colorful", "gold / valuable", "technology", "sports", 
    "circular", "tools", "small patterns", "paper", "liquids", "long", "blue / water",
    "small", "red", "feminine", "bathroom", "black", "weapon", "instruments", 
    "sky", "spherical", "repetitive", "flat pattern", "white", "thin / flat", "disgusting", 
    "string", "skin-related", "shiny", "construction", "fire / heat", "face / head", "tall", 
    "wheels / sitting", "containers", "baby", "medicine", "grating", "handcraft", "cylindrical"
]

EVENT_TYPE = "fixation" #"fixation" "saccade" "scene" "sacc-fix"
SHIFT = False
SMOOTH = False
FIX_SIZE = "112"
FIX = ""

SESSIONS = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
MEG_DIR = f"{AVS_ROOT}/population_codes"
MEG_PREP_DIR = f"{DATA_ROOT}/{EVENT_TYPE}_{FIX_SIZE}{FIX}"

if EVENT_TYPE == "scene":
    FIXATION_DIMS = f"{DATA_ROOT}/dims_scene_{FIX_SIZE}"
else:
    FIXATION_DIMS = f"{DATA_ROOT}/dims_fixation_{FIX_SIZE}{FIX}"

if SHIFT:
    MEG_DIR_OUT = f"{DATA_ROOT}/{EVENT_TYPE}_{FIX_SIZE}{FIX}_shift"
else:
    MEG_DIR_OUT = f"{DATA_ROOT}/{EVENT_TYPE}_{FIX_SIZE}{FIX}"

if EVENT_TYPE == "scene":
    TIME_FROM, TIME_TO = (-0.3, 1.0)
else:
    TIME_FROM, TIME_TO = (-0.2, 0.5) #-0.05, 0.1


# Low-level (perceptual) and high-level (conceptual) dimensions, as in Fig. 2B of the paper (indices into DIMENSIONS)
cluster_visual = [10, 14, 16, 19, 22, 29, 30, 31, 32, 33, 41, 46, 5, 6, 8, 11, 17, 21, 25, 28, 35, 37, 20, 48]
cluster_semantic = [0, 1, 2, 3, 4, 7, 9, 12, 13, 15, 18, 38, 23, 24, 26, 27, 34, 36, 39, 40, 42, 43, 44, 45, 47]


# all mags ordered
MAGS = [
    "MEG0111",
    "MEG0121",
    "MEG0131",
    "MEG0141",
    "MEG0211",
    "MEG0221",
    "MEG0231",
    "MEG0241",
    "MEG0311",
    "MEG0321",
    "MEG0331",
    "MEG0341",
    "MEG0411",
    "MEG0421",
    "MEG0431",
    "MEG0441",
    "MEG0511",
    "MEG0521",
    "MEG0531",
    "MEG0541",
    "MEG0611",
    "MEG0621",
    "MEG0631",
    "MEG0641",
    "MEG0711",
    "MEG0721",
    "MEG0731",
    "MEG0741",
    "MEG0811",
    "MEG0821",
    "MEG0911",
    "MEG0921",
    "MEG0931",
    "MEG0941",
    "MEG1011",
    "MEG1021",
    "MEG1031",
    "MEG1041",
    "MEG1111",
    "MEG1121",
    "MEG1131",
    "MEG1141",
    "MEG1211",
    "MEG1221",
    "MEG1231",
    "MEG1241",
    "MEG1311",
    "MEG1321",
    "MEG1331",
    "MEG1341",
    "MEG1411",
    "MEG1421",
    "MEG1431",
    "MEG1441",
    "MEG1511",
    "MEG1521",
    "MEG1531",
    "MEG1541",
    "MEG1611",
    "MEG1621",
    "MEG1631",
    "MEG1641",
    "MEG1711",
    "MEG1721",
    "MEG1731",
    "MEG1741",
    "MEG1811",
    "MEG1821",
    "MEG1831",
    "MEG1841",
    "MEG1911",
    "MEG1921",
    "MEG1931",
    "MEG1941",
    "MEG2011",
    "MEG2021",
    "MEG2031",
    "MEG2041",
    "MEG2111",
    "MEG2121",
    "MEG2131",
    "MEG2141",
    "MEG2211",
    "MEG2221",
    "MEG2231",
    "MEG2241",
    "MEG2311",
    "MEG2321",
    "MEG2331",
    "MEG2341",
    "MEG2411",
    "MEG2421",
    "MEG2431",
    "MEG2441",
    "MEG2511",
    "MEG2521",
    "MEG2531",
    "MEG2541",
    "MEG2611",
    "MEG2621",
    "MEG2631",
    "MEG2641",
]
