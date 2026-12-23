from yacs.config import CfgNode as CN

_C = CN()
_C.METHOD = "DrugBAN"   # "DrugBAN" (baseline) | "HaTinh" | "EquiBAN" | "EquiBAN_v2" | "EquiBAN_v3" | "EquiBAN_v4"
_C.VERSION = "baseline"

# Drug feature extractor
_C.DRUG = CN()
_C.DRUG.NODE_IN_FEATS = 75  # DrugBAN baseline: 74 atom features + virtual-node bit. HaTinh uses 74 (no virtual nodes).

_C.DRUG.PADDING = True

_C.DRUG.HIDDEN_LAYERS = [128, 128, 128]
_C.DRUG.NODE_IN_EMBEDDING = 128
_C.DRUG.MAX_NODES = 290

# Protein feature extractor
_C.PROTEIN = CN()
_C.PROTEIN.NUM_FILTERS = [128, 128, 128]
_C.PROTEIN.KERNEL_SIZE = [3, 6, 9]
_C.PROTEIN.EMBEDDING_DIM = 128
_C.PROTEIN.PADDING = True

# BCN setting
_C.BCN = CN()
_C.BCN.HEADS = 2

# MLP decoder
_C.DECODER = CN()
_C.DECODER.NAME = "MLP"
_C.DECODER.IN_DIM = 256
_C.DECODER.HIDDEN_DIM = 512
_C.DECODER.OUT_DIM = 128
_C.DECODER.BINARY = 1

# SOLVER
_C.SOLVER = CN()
_C.SOLVER.MAX_EPOCH = 100
_C.SOLVER.BATCH_SIZE = 64
_C.SOLVER.NUM_WORKERS = 0
_C.SOLVER.LR = 5e-5
_C.SOLVER.DA_LR = 1e-3
_C.SOLVER.SEED = 2048
_C.SOLVER.DETERMINISTIC = True

# RESULT
_C.RESULT = CN()
_C.RESULT.OUTPUT_DIR = "./result"
_C.RESULT.SAVE_MODEL = True

# Domain adaptation
_C.DA = CN()
_C.DA.TASK = False
_C.DA.METHOD = "CDAN"
_C.DA.USE = False
_C.DA.INIT_EPOCH = 10
_C.DA.LAMB_DA = 1
_C.DA.RANDOM_LAYER = False
_C.DA.ORIGINAL_RANDOM = False
_C.DA.RANDOM_DIM = None
_C.DA.USE_ENTROPY = True

# HaTinh training recipe (ver1.1+)
_C.HATINH = CN()
_C.HATINH.RECIPE = False
_C.HATINH.WD = 0.01
_C.HATINH.WARMUP = 3          # epochs
_C.HATINH.COSINE = True
_C.HATINH.CLIP = 5.0
_C.HATINH.EMA = 0.999
_C.HATINH.LOSS_RANK = 0.0       # weight of the in-batch pairwise ranking loss (AUROC surrogate)
_C.HATINH.LABEL_SMOOTH = 0.0
_C.HATINH.TYPED_BONDS = False  # relational GCN over bond types (v1.4)
_C.HATINH.PROT_RES = False     # dilated residual protein CNN (v1.5)
_C.HATINH.AUG_PROT = 0.0       # train-time prob. of masking a protein residue with 'X' (v1.3)
_C.HATINH.ESM = False           # ver2.0: frozen ESM-2 residue embeddings
_C.HATINH.ESM_DIM = 480
_C.HATINH.ESM_MODEL = "facebook/esm2_t12_35M_UR50D"   # t30_150M -> dim 640
_C.HATINH.ESM_AUG = 0.1        # prob. of zeroing a residue embedding while training
_C.HATINH.AUG_ATOM = 0.0       # train-time prob. of zeroing an atom's feature row; bonds are kept (v1.3)

# EquiBAN (Round 1): see equiban.py / research_rounds/round_1/03_theorist_distilled_spec.md
_C.EQUIBAN = CN()
_C.EQUIBAN.DRUG_ARCH = "equi_gnn"            # "equi_gnn" (A3) | "gcn_ln" (A1/A2)
_C.EQUIBAN.ATTN_MODE = "grand_canonical"     # "grand_canonical" (A2/A3) | "ban_ln" (A1)
_C.EQUIBAN.SOLVENT_MODE = "length"           # "length" (Z = L_b e^mu) | "const" (Z = 400 e^mu)
_C.EQUIBAN.MU0 = 0.50
_C.EQUIBAN.S_MAX = 10.0
_C.EQUIBAN.LABEL_SMOOTH = 0.05
_C.EQUIBAN.WD = 0.01
_C.EQUIBAN.WARMUP = 3          # epochs
_C.EQUIBAN.CLIP = 2.0
_C.EQUIBAN.EMA = 0.999
_C.EQUIBAN.AUG_ATOM = 0.10     # inverted atom dropout (train only)
_C.EQUIBAN.TOKEN_DROP = 0.10   # inverted ESM token dropout (train only)
_C.EQUIBAN.DEC_DROP = 0.20
_C.EQUIBAN.ESM_DIM = 480
_C.EQUIBAN.ESM_MODEL = "facebook/esm2_t12_35M_UR50D"
_C.EQUIBAN.LAMBDA_NULL = 0.0   # EquiBAN_v2: weight of the non-cognate null-grounding loss (0 = ablation B1)
_C.EQUIBAN.GAMMA0 = 0.12       # EquiBAN_v2: occupancy hinge threshold for non-cognate pairs
# EquiBAN_v3 (Round 3): see equiban_v3.py (all keys below are ignored by EquiBAN / EquiBAN_v2)
_C.EQUIBAN.PROT_DROP = 0.20        # dropout inside the protein conv blocks and on the residual refinement
_C.EQUIBAN.ALPHA_MAX = 0.60        # alpha = ALPHA_MAX * sigmoid(raw_alpha), alpha(0) = 0.20
_C.EQUIBAN.SITE_TAU = 3.0          # site-measure logit scale: tau * tanh(s_site)
_C.EQUIBAN.OUT_DROP = 0.15         # dropout on the pooled interaction vector f
_C.EQUIBAN.PURITY_WEIGHT = True    # prior-preserving train-only entity-purity BCE weights (False = V3-A)
_C.EQUIBAN.CONTRA_LAMBDA = 0.25    # same-entity opposite-label contrast weight (0 = plain shuffle sampler, V3-A)
_C.EQUIBAN.CONTRA_TEMP = 1.0
_C.EQUIBAN.PAIR_FRAC = 0.125       # fraction of each batch's rows that are guaranteed contrast pairs (<= 2 * pair_frac * B)
_C.EQUIBAN.NULL_LAMBDA = 0.50      # weight of L_null^(3)
_C.EQUIBAN.NULL_GAM_VAR_W = 2.0    # weight of Var(gamma_cf) inside L_null^(3)
# EquiBAN_v4 (Round 4): see equiban_v4.py (ignored by EquiBAN / v2 / v3)
_C.EQUIBAN.R0 = 0.60               # head open-ball radius: u = z / sqrt(R0^2 + |z|^2)
_C.EQUIBAN.S_INIT = 5.5            # s = S_MAX * sigmoid(2 raw_s), s(0) = S_INIT
_C.EQUIBAN.WGAM_LO = 2.0           # w_gam = LO + (HI - LO) * sigmoid(2 raw_w_gam)
_C.EQUIBAN.WGAM_HI = 4.0
_C.EQUIBAN.WGAM_INIT = 2.5
_C.EQUIBAN.CONV_CAP = 18.0         # Frobenius cap of each dilated protein conv kernel
_C.EQUIBAN.ALPHA_INIT = 0.70       # alpha = sigmoid(2 raw_alpha), alpha(0) = ALPHA_INIT
# EquiBAN_v5 (Round 5): see equiban_v5.py (ignored by EquiBAN / v2 / v3 / v4; v5 reuses ALPHA_MAX with alpha = ALPHA_MAX sigmoid(2 raw))
_C.EQUIBAN.GAMMA_REF = 0.33        # head occupancy reference: logit = b0 + w_gam (gamma_bar - GAMMA_REF) + s c
_C.EQUIBAN.PURITY_FLOOR = 0.40     # purity weight w_tilde = FLOOR + (1 - FLOOR) sqrt(u_P u_D)
_C.EQUIBAN.CONTRA_MARGIN = 2.0     # finite-margin contrast: 0.25 relu(MARGIN - (l_pos - l_neg))^2

# Weights & Biases. MODE: "online" | "offline" | "disabled"
_C.WANDB = CN()
_C.WANDB.USE = True
_C.WANDB.PROJECT = "DrugBAN"
_C.WANDB.ENTITY = ""
_C.WANDB.GROUP = ""
_C.WANDB.MODE = "online"
_C.WANDB.TAGS = []

# Comet config (unused, kept so the original yaml files still merge).
_C.COMET = CN()
# Please change to your own workspace name on comet.
_C.COMET.WORKSPACE = "pz-white"
_C.COMET.PROJECT_NAME = "DrugBAN"
_C.COMET.USE = False
_C.COMET.TAG = None


def get_cfg_defaults():
    return _C.clone()
