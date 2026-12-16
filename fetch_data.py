"""Fetch the two unmodified public CSV files from the author's pinned repository."""

from pathlib import Path
from urllib.request import urlopen
import hashlib

base = "https://raw.githubusercontent.com/JiShuWang/LearningChain/5086d6a5635bd3d3e05de73b7ab3cfc9a69a020d/"
for sub, digest in [
    (
        "TransactionArrivalRatePrediction/code/data/transaction_send_rates/ReserveSendRates_5minutes.csv",
        "a3fc1396adf967dcfb6962d119a1484c47f9c2812ab9171b24ed8f0e7fb178c4",
    ),
    (
        "BlockchainPerformancePrediction/data/HFBTP.csv",
        "f70fad156d595310913b7a4a219bd60fddfcd2f26106f16295d114e4aa49f899",
    ),
]:
    dest = Path("data") / Path(sub).name
    dest.parent.mkdir(exist_ok=True)
    buf = dest.read_bytes() if dest.exists() else urlopen(base + sub, timeout=60).read()
    if hashlib.sha256(buf).hexdigest() != digest:
        raise ValueError(f"CSV checksum mismatch: {dest}")
    if not dest.exists():
        dest.write_bytes(buf)
    print("Verified", dest)
