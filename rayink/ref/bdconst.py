"""Blu-ray (BD-R/RE, 25 GB single layer) physical-format constants.

Every table here was cross-checked against a primary source; the source is
named next to each item so it can be re-verified.

Sources
-------
[WP]    BDA White Paper "1.A Physical Format Specifications for BD-RE", 5th ed. 2018
[P541]  US 6,496,541  (17PP table, Table 2)
[P030]  US 7,065,030  (Sony; FIG. 5A sync bodies/IDs, FIG. 5B sync order)
[P375]  US 7,836,375  (Sony; EDC/scrambler/LDC/interleave data flow)
[P393]  US 7,542,393  (LG; RUB = run-in + cluster + run-out, guard patterns)
[P698]  US 7,555,698  (BIS block layout, FIG. 1)
[P898]  US 2010/0214898 (FIG. 1: AUN = PSN[31:5] | in-cluster count << 1 | 0)
[RDMP]  redumper dvd/bd_scrambler.ixx, dvd/dvd_edc.ixx (validated on real discs)
"""

# ---- geometry (nominal, 25 GB layer) ------------------------------------
CHANNEL_BIT_NM = 74.5          # [WP] 25.0 GB: wobble 5.1405 um = 69 cbs
TRACK_PITCH_NM = 320.0         # [WP]
WOBBLE_CBS = 69                # channel bits per wobble period
DATA_ZONE_R0_MM = 24.0         # nominal start radius of the data zone
DATA_ZONE_R1_MM = 58.0

# ---- frame / cluster structure -------------------------------------------
FRAME_DATA_BITS = 1240         # 155 bytes
FRAME_BYTES = 155
SYNC_DATA_BITS = 20            # the sync occupies the slot of 20 data bits
SYNC_CBS = 30
DC_BLOCK_BITS = 45             # data (or sync-slot) bits per DC block, +1 DC bit
DC_BLOCKS_PER_FRAME = 28       # (1240 + 20) / 45
FRAME_MOD_BITS = 1288          # 28 * 46 bits fed to the modulator
FRAME_CBS = 1932               # 1288 * 3/2
FRAMES_PER_CLUSTER = 496
FRAMES_PER_AU = 31             # address unit ("physical sector" of frames)
AU_PER_CLUSTER = 16
CLUSTER_CBS = FRAME_CBS * FRAMES_PER_CLUSTER          # 958272
RUN_IN_CBS = 2760              # [P375] Guard_1 (1100) + PrA (1660)
RUN_OUT_CBS = 1104             # [P375] PoA (564) + Guard_2 (540)
RUB_CBS = CLUSTER_CBS + RUN_IN_CBS + RUN_OUT_CBS      # 962136 = 498 frames
assert RUB_CBS == 498 * FRAME_CBS == 13944 * WOBBLE_CBS

SECTOR_USER_BYTES = 2048
SECTOR_BYTES = 2052            # + 4 bytes EDC
SECTORS_PER_CLUSTER = 32
CLUSTER_USER_BYTES = SECTOR_USER_BYTES * SECTORS_PER_CLUSTER   # 65536

LDC_N, LDC_K = 248, 216        # RS(248,216,33) over GF(2^8)
LDC_CODEWORDS = 304
LDC_COLS = 152                 # LDC columns per frame (two codewords interleaved)
BIS_N, BIS_K = 62, 30          # RS(62,30,33)
BIS_CODEWORDS = 24
BIS_COLS = 3
# ECC-cluster row layout: 38 LDC | BIS | 38 LDC | BIS | 38 LDC | BIS | 38 LDC
BIS_BYTE_POS = (38, 77, 116)   # byte index of the BIS bytes inside a 155-byte row

# first PSN of the data zone on BD-R/RE single layer
DATA_ZONE_FIRST_PSN = 0x100000
# user capacity of a 25 GB layer without spare areas: 12 219 392 sectors
USER_CLUSTERS_25GB = 381856

# ---- 17PP modulation table [P541, Table 2] ---------------------------------
# data bits -> channel bits.  "11" -> 000 if the previous channel bit is 1,
# else 101.  All entries are parity preserving.
PP17_TABLE = {
    "00000000": "010100100100",
    "00001000": "000100100100",
    "000000": "010100000",
    "000001": "010100100",
    "000010": "000100000",
    "000011": "000100100",
    "0001": "000100",
    "0010": "010000",
    "0011": "010100",
    "01": "010",
    "10": "001",
    # "11": "*0*"  (context dependent, see modulator)
}
# RMTR substitution: 11 01 11 -> 001 000 000 when the NEXT channel bits are 010
PP17_SUBST_DATA = "110111"
PP17_SUBST_CODE = "001000000"
# termination table (used when a frame ends inside a word, just before a sync)
PP17_TERM = {"00": "000", "0000": "010100"}

# ---- frame sync [P030 FIG. 5A/5B] --------------------------------------------
# 24-bit sync body "#01 010 000 000 010 000 000 010" (2T, 9T, 9T) + 6-bit ID.
SYNC_BODY_TAIL = "01" "010" "000" "000" "010" "000" "000" "010"   # 23 bits after '#'
SYNC_ID = {
    0: "000001",
    1: "010010",
    2: "101000",
    3: "100001",
    4: "000100",
    5: "001001",
    6: "010000",
}
# frame number (0..30 inside an address unit) -> sync number
SYNC_ORDER = (0, 1, 2, 3, 3, 1, 4, 1, 5, 5, 4, 3, 4, 6, 6, 3,
              5, 3, 2, 2, 5, 6, 5, 1, 1, 6, 2, 6, 4, 4, 2)
assert len(SYNC_ORDER) == FRAMES_PER_AU
