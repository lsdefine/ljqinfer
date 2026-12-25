"""TP8 service geometry shared by HTTP admission and KV slot allocation."""
MAX_BATCH = 16
WINDOW = 6
MAX_SEQ = 1 << 20
POOL_TOKENS = 4 << 20
HEADROOM = WINDOW + 8
MAX_TOTAL_TOKENS = min(MAX_SEQ, POOL_TOKENS) - HEADROOM
