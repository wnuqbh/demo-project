from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cybersecurity_intrusion_data.csv"

TARGET_COLUMN = "attack_detected"
ID_COLUMN = "session_id"

CATEGORICAL_COLUMNS = [
    "protocol_type",
    "encryption_used",
    "browser_type",
]

NUMERICAL_COLUMNS = [
    "network_packet_size",
    "login_attempts",
    "session_duration",
    "ip_reputation_score",
    "failed_logins",
    "unusual_time_access",
]