"""Fixed prefill dimensions, supported sequence lengths, and NVFP4 packing constants."""

IMG2_SEQ_LEN = 712
IMG3_SEQ_LEN = 968
SUPPORTED_SEQ_LENS = (IMG2_SEQ_LEN, IMG3_SEQ_LEN)

NUM_LAYERS = 18
HIDDEN_SIZE = 2048
FFN_SIZE = 16384
NUM_Q_HEADS = 8
HEAD_DIM = 256
QKV_OUT_SIZE = (NUM_Q_HEADS + 2) * HEAD_DIM

# Unified NVFP4 FC1 packed buffer layout: [SFA (4.0 MiB) | W_fp4 (32.0 MiB)] = 36.0 MiB.
FC1_SFA_BYTES = (2 * FFN_SIZE) * (HIDDEN_SIZE // 16)
FC1_W_FP4_BYTES = (2 * FFN_SIZE) * (HIDDEN_SIZE // 2)
FC1_PACKED_BYTES = FC1_SFA_BYTES + FC1_W_FP4_BYTES

# Unified NVFP4 FC2 packed buffer layout: [SFA (2.0 MiB) | W_fp4 (16.0 MiB)] = 18.0 MiB.
FC2_SFA_BYTES = HIDDEN_SIZE * (FFN_SIZE // 16)
FC2_W_FP4_BYTES = HIDDEN_SIZE * (FFN_SIZE // 2)
FC2_PACKED_BYTES = FC2_SFA_BYTES + FC2_W_FP4_BYTES

# Fixed orthogonal 16-point RHT sign pattern matching ckpt_trans.py (H_rht = diag(s) @ H_16 / 4).
RHT16_SIGNS = (1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1)
