#!/usr/bin/env bash
# Build only on disposable GitHub-hosted Linux runners.
set -Eeuo pipefail
[[ ${GITHUB_ACTIONS:-} == true && $RUNNER_OS == Linux && $RUNNER_ARCH == X64 ]]
base=$(cd "$(dirname "$0")" && pwd)
dir="$RUNNER_TEMP/bench"
mkdir -p "$dir"
cd "$dir"
version=2.5.17
sample=5789681b4f4d24e58fa40f19a69f5496892374b6
curl -fsSL --retry 4 "https://github.com/hyperledger/fabric/releases/download/v$version/hyperledger-fabric-linux-amd64-$version.tar.gz" -o fabric.tgz
echo "a02488a6c08992f841f0b100c3654fb71f234a9daff67a3bb476fa3b6d59221c  fabric.tgz" | sha256sum --check
tar -xzf fabric.tgz
export PATH="$dir/bin:$PATH"
peer version
orderer version
mkdir -p sample
curl -fsSL --retry 4 "https://codeload.github.com/hyperledger/fabric-samples/tar.gz/$sample" | tar xz --strip-components=1 -C sample
(
 cd sample/asset-transfer-basic/chaincode-go
 cp "$base/service.go" server.go
 go build -mod=readonly -o "$dir/contract" server.go
)
cd "$base/.."
npm install --ignore-scripts --no-audit --no-fund
npm list --depth=0
