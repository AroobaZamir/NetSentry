"""Paths and dataset facts used across the project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

FILE_NAMES = ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")

# Row counts of the official split, published by the dataset authors
TRAIN_ROWS = 175_341
TEST_ROWS = 82_332

CATEGORICAL_COLUMNS = ["proto", "service", "state"]

NUMERIC_COLUMNS = """
dur spkts dpkts sbytes dbytes rate sttl dttl sload dload sloss dloss
sinpkt dinpkt sjit djit swin stcpb dtcpb dwin tcprtt synack ackdat
smean dmean trans_depth response_body_len ct_srv_src ct_state_ttl
ct_dst_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm
is_ftp_login ct_ftp_cmd ct_flw_http_mthd ct_src_ltm ct_srv_dst
is_sm_ips_ports
""".split()

ID_COLUMN = "id"
LABEL_COLUMN = "label"          # 0 = normal, 1 = attack
CATEGORY_COLUMN = "attack_cat"

REQUIRED_COLUMNS = (
    [ID_COLUMN] + CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    + [CATEGORY_COLUMN, LABEL_COLUMN]
)
