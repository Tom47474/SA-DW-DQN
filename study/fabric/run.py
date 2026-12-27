"""Live validation only. Requires an explicitly selected, isolated test channel."""

import argparse, csv, json, hashlib, os, platform, random, subprocess, tempfile, time
from pathlib import Path
from statistics import fmean
from uuid import uuid4

HERE = Path(__file__).resolve().parent
PLAN = HERE / "schedule.csv"
DURATION = 300


def invoke(*cmd, timeout=45, env=None):
    return subprocess.run(
        [str(x) for x in cmd],
        check=True,
        stdout=subprocess.PIPE,
        timeout=timeout,
        env=env,
    ).stdout


def proto(mode, kind, src, dst):
    invoke(
        "configtxlator",
        "proto_" + mode,
        "--type",
        "common." + kind,
        "--input",
        src,
        "--output",
        dst,
    )


def peer(*cmd):
    invoke(
        "peer",
        "channel",
        *cmd,
        "-c",
        os.environ["CHANNEL"],
        "-o",
        os.environ["ORDERER"],
        "--tls",
        "--cafile",
        os.environ["ORDERER_CA"],
        "--ordererTLSHostnameOverride",
        os.environ["ORDERER_HOST"],
    )


def read_config(d):
    peer("fetch", "config", d / "block.pb")
    proto("decode", "Block", d / "block.pb", d / "block.json")
    block = json.loads((d / "block.json").read_text())
    cfg = block["data"]["data"][0]["payload"]["data"]["config"]
    values = cfg["channel_group"]["groups"]["Orderer"]["values"]
    consensus = values["ConsensusType"]["value"]
    if consensus["type"] != "etcdraft" or len(consensus["metadata"]["consenters"]) != 3:
        raise RuntimeError("The archived plan requires three Raft orderers")
    return cfg, values["BatchSize"]["value"]


def current():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, batch = read_config(Path(tmp))
        return int(batch["max_message_count"]), int(cfg["sequence"])


def set_size(previous, desired):
    """Change only MaxMessageCount. Abort on concurrent config updates."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cfg, batch = read_config(d)
        actual = int(batch["max_message_count"])
        seq = int(cfg["sequence"])
        if actual != previous:
            raise RuntimeError(
                f"Expected {previous}, found {actual}. Check exclusive channel access."
            )
        if actual == desired:
            return 0.0, seq
        for tag, value in [("old", actual), ("new", desired)]:
            batch["max_message_count"] = value
            (d / (tag + ".json")).write_text(json.dumps(cfg))
            proto("encode", "Config", d / (tag + ".json"), d / (tag + ".pb"))
        channel = os.environ["CHANNEL"]
        invoke(
            "configtxlator",
            "compute_update",
            "--channel_id",
            channel,
            "--original",
            d / "old.pb",
            "--updated",
            d / "new.pb",
            "--output",
            d / "delta.pb",
        )
        proto("decode", "ConfigUpdate", d / "delta.pb", d / "delta.json")
        delta = json.loads((d / "delta.json").read_text())
        envelope = {
            "payload": {
                "header": {"channel_header": {"channel_id": channel, "type": 2}},
                "data": {"config_update": delta},
            }
        }
        (d / "envelope.json").write_text(json.dumps(envelope))
        proto("encode", "Envelope", d / "envelope.json", d / "envelope.pb")
        for signer in json.loads(os.environ.get("EXTRA_SIGNERS", "[]")):
            env = dict(
                os.environ,
                CORE_PEER_LOCALMSPID=signer["msp"],
                CORE_PEER_MSPCONFIGPATH=signer["dir"],
            )
            invoke("peer", "channel", "signconfigtx", "-f", d / "envelope.pb", env=env)
        peer("update", "-f", d / "envelope.pb")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            b, newseq = current()
            if (b, newseq) == (desired, seq + 1):
                return time.monotonic() - t0, newseq
            if newseq != seq:
                break
            time.sleep(0.5)
        raise RuntimeError("Could not confirm expected configuration block")


def load_window(rate, dest):
    meta = json.loads(
        invoke("node", HERE / "client.mjs", "send", rate, dest, timeout=DURATION + 180)
    )
    with dest.open() as f:
        events = [json.loads(line) for line in f]
    if len(events) + meta["dropped"] != meta["planned"] or len(
        {x["i"] for x in events}
    ) != len(events):
        raise RuntimeError("Incomplete client log")
    valid = [x for x in events if x["outcome"] == "VALID"]
    if len({x["tx"] for x in valid}) != len(valid) or not valid:
        raise RuntimeError("No valid commits or non-unique transaction IDs")
    times = sorted(x["latency_ms"] / 1000 for x in valid)
    meta.update(
        valid=len(valid),
        unconfirmed=sum(x["outcome"].startswith("UNCONFIRMED") for x in events),
        invalid=sum(x["outcome"].startswith("INVALID") for x in events),
        latency_s=fmean(times),
        p95_s=times[(95 * len(times) - 1) // 100],
        tps=sum(x["commit_ms"] <= 1000 * DURATION for x in valid) / DURATION,
    )
    return meta


def execute(args):
    with PLAN.open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for row in rows:
        if args.dataset and row["dataset"] != args.dataset:
            continue
        if args.method and row["method"] != args.method:
            continue
        groups.setdefault((row["dataset"], row["method"]), []).append(row)
    if not groups:
        raise ValueError("No matching schedule")
    for group in groups.values():
        if [int(x["window"]) for x in group] != list(range(1, 13)):
            raise ValueError("Expected 12 windows")
        prev = int(group[0]["previous_size"])
        for row in group:
            b = int(row["size"])
            if not (
                15 <= float(row["rate_tps"]) <= 185
                and b in range(10, 201, 10)
                and prev in range(10, 201, 10)
                and int(row["previous_size"]) == prev
                and abs(b - prev) <= 10
            ):
                raise ValueError(row)
            prev = b
    if args.repeat < 1:
        raise ValueError("repeat must be positive")
    for key in (
        "FABRIC_CFG_PATH",
        "CHANNEL",
        "CHAINCODE",
        "CORE_PEER_MSPCONFIGPATH",
        "CORE_PEER_LOCALMSPID",
        "ORDERER",
        "ORDERER_HOST",
        "ORDERER_CA",
        "USER_CERT",
        "USER_KEY",
        "USER_MSP",
        "ENDPOINT",
        "PEER_CA",
        "PEER_HOST",
    ):
        if not os.getenv(key):
            raise ValueError("Missing " + key)
    if os.getenv("TEST_ONLY") != "YES" or os.environ["CHANNEL"] != args.test_channel:
        raise ValueError("Specify the isolated test channel and TEST_ONLY=YES")
    original, seq = current()
    invoke("node", HERE / "client.mjs", "check")
    root = HERE / "runs" / uuid4().hex
    root.mkdir(parents=True, mode=0o700)
    print("Run directory", root, flush=True)
    manifest = dict(
        channel=args.test_channel,
        initial=original,
        initial_sequence=seq,
        repeat=args.repeat,
        sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        client=invoke("node", "--version").decode(),
        peer=invoke("peer", "version").decode(),
        platform=platform.platform(),
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    size = original
    try:
        for rep in range(args.repeat):
            cases = list(groups)
            random.Random(1729 + rep).shuffle(cases)
            for dataset, method in cases:
                group = groups[(dataset, method)]
                start = int(group[0]["previous_size"])
                setup, _ = set_size(size, start)
                size = start
                for x in group:
                    b = int(x["size"])
                    seconds, version = set_size(size, b)
                    size = b
                    file = root / f"{rep + 1}_{dataset}_{method}_{x['window']}.jsonl"
                    meta = load_window(x["rate_tps"], file)
                    if current() != (b, version):
                        raise RuntimeError("Configuration changed during measurement")
                    meta.update(
                        x,
                        rep=rep + 1,
                        change_s=seconds,
                        config_sequence=version,
                        setup_s=setup if x["window"] == "1" else 0.0,
                        source="FABRIC_GATEWAY",
                        log=file.name,
                    )
                    with (root / "windows.jsonl").open("a") as f:
                        f.write(json.dumps(meta) + "\n")
                    print(dataset, method, x["window"], meta["tps"], flush=True)
    finally:
        # Never overwrite a different administrator's intervening change.
        set_size(size, original)
        print("Restored MaxMessageCount", original, flush=True)
    (root / "COMPLETE").write_text("complete\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-channel", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--dataset")
    parser.add_argument("--method")
    execute(parser.parse_args())
