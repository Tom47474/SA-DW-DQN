#!/usr/bin/env bash
# Source this file inside the same shell as the measurement.
set -Eeuo pipefail
[[ ${GITHUB_ACTIONS:-} == true && $RUNNER_OS == Linux && $RUNNER_ARCH == X64 ]]
export DIR="$RUNNER_TEMP/bench" SRC="$GITHUB_WORKSPACE/study/fabric"
cd "$DIR"
export PATH="$DIR/bin:$PATH" FABRIC_CFG_PATH="$DIR/config" FABRIC_LOGGING_SPEC=warning
export TEST_ONLY=YES CHANNEL=bench CHAINCODE=basic
export ORDERER=127.0.0.1:7050 ORDERER_HOST=localhost PEER_HOST=localhost ENDPOINT=127.0.0.1:7051
cp "$SRC/ci/configtx.yaml" .
cryptogen generate --config="$SRC/ci/crypto.yaml" --output=crypto
configtxgen -configPath "$DIR" -profile Bench -channelID bench -outputBlock genesis.block
export ORDERORG="$DIR/crypto/ordererOrganizations/ordering.test"
export PEERORG="$DIR/crypto/peerOrganizations/org1.test"
export ORDERER_CA="$ORDERORG/orderers/osn1.ordering.test/tls/ca.crt"
export PEERDIR="$PEERORG/peers/peer0.org1.test" USER_MSP=Org1MSP
export USER_CERT=$(find "$PEERORG/users/User1@org1.test/msp/signcerts" -type f -print -quit)
export USER_KEY=$(find "$PEERORG/users/User1@org1.test/msp/keystore" -type f -print -quit)
export PEER_CA="$PEERDIR/tls/ca.crt"
retry() { local i; for i in {1..30}; do if "$@"; then return 0; fi; sleep 2; done; return 1; }
ready() { curl -fsS "http://127.0.0.1:$1/healthz" >/dev/null; }
for n in 1 2 3; do
 (
   f="$ORDERORG/orderers/osn$n.ordering.test"
   export ORDERER_GENERAL_LISTENADDRESS=127.0.0.1 ORDERER_GENERAL_LISTENPORT=$((6050+n*1000))
   export ORDERER_GENERAL_LOCALMSPID=OrdererMSP ORDERER_GENERAL_LOCALMSPDIR="$f/msp"
   export ORDERER_GENERAL_BOOTSTRAPMETHOD=none ORDERER_CHANNELPARTICIPATION_ENABLED=true
   export ORDERER_GENERAL_TLS_ENABLED=true ORDERER_GENERAL_TLS_PRIVATEKEY="$f/tls/server.key" ORDERER_GENERAL_TLS_CERTIFICATE="$f/tls/server.crt" ORDERER_GENERAL_TLS_ROOTCAS="[$f/tls/ca.crt]"
   export ORDERER_GENERAL_CLUSTER_CLIENTCERTIFICATE="$f/tls/server.crt" ORDERER_GENERAL_CLUSTER_CLIENTPRIVATEKEY="$f/tls/server.key" ORDERER_GENERAL_CLUSTER_ROOTCAS="[$f/tls/ca.crt]"
   export ORDERER_ADMIN_LISTENADDRESS="127.0.0.1:$((9440+n))" ORDERER_ADMIN_TLS_ENABLED=true ORDERER_ADMIN_TLS_CLIENTAUTHREQUIRED=true
   export ORDERER_ADMIN_TLS_CERTIFICATE="$f/tls/server.crt" ORDERER_ADMIN_TLS_PRIVATEKEY="$f/tls/server.key" ORDERER_ADMIN_TLS_CLIENTROOTCAS="[$f/tls/ca.crt]"
   export ORDERER_OPERATIONS_LISTENADDRESS="127.0.0.1:$((8440+n))"
   export ORDERER_FILELEDGER_LOCATION="$DIR/store$n/ledger" ORDERER_CONSENSUS_WALDIR="$DIR/store$n/wal" ORDERER_CONSENSUS_SNAPDIR="$DIR/store$n/snap"
   exec orderer
 ) >"osn$n.log" 2>&1 &
 echo "$!" >> nodes.pid
done
admin() {
 osnadmin channel "$2" -o "127.0.0.1:$((9440+$1))" --ca-file "$ORDERER_CA" --client-cert "$ORDERORG/orderers/osn1.ordering.test/tls/server.crt" --client-key "$ORDERORG/orderers/osn1.ordering.test/tls/server.key" --channelID bench "${@:3}"
}
for n in 1 2 3; do
 retry ready "$((8440+n))"
 admin "$n" join --config-block genesis.block | tee "join$n.txt"
 grep -q '201' "join$n.txt"
done
# Minimal external builder. Only the local contract is installed.
mkdir -p builder/bin chaincode
printf '#!/bin/sh\nset -eu\ngrep -q ccaas "$2/metadata.json"\n' >builder/bin/detect
printf '#!/bin/sh\nset -eu\ncp "$1/connection.json" "$3/"\n' >builder/bin/build
printf '#!/bin/sh\nset -eu\nmkdir -p "$2/chaincode/server"\ncp "$1/connection.json" "$2/chaincode/server/"\n' >builder/bin/release
chmod +x builder/bin/*
sed -i "s|/opt/hyperledger/ccaas_builder|$DIR/builder|g;s|/var/hyperledger/production|$DIR/peerdata|g" config/core.yaml
export CORE_LEDGER_SNAPSHOTS_ROOTDIR="$DIR/snapshots"
export CORE_PEER_ID=peer0.org1.test CORE_PEER_ADDRESS="$ENDPOINT" CORE_PEER_LISTENADDRESS="$ENDPOINT"
export CORE_PEER_LOCALMSPID=Org1MSP CORE_PEER_MSPCONFIGPATH="$PEERDIR/msp" CORE_PEER_FILESYSTEMPATH="$DIR/peerdata"
export CORE_PEER_TLS_ENABLED=true CORE_PEER_TLS_CERT_FILE="$PEERDIR/tls/server.crt" CORE_PEER_TLS_KEY_FILE="$PEERDIR/tls/server.key" CORE_PEER_TLS_ROOTCERT_FILE="$PEER_CA"
export CORE_PEER_GOSSIP_EXTERNALENDPOINT="$ENDPOINT" CORE_PEER_GOSSIP_BOOTSTRAP="$ENDPOINT"
export CORE_PEER_CHAINCODELISTENADDRESS=127.0.0.1:7052 CORE_OPERATIONS_LISTENADDRESS=127.0.0.1:8444
peer node start >peer.log 2>&1 &
echo "$!" >>nodes.pid
export CORE_PEER_MSPCONFIGPATH="$PEERORG/users/Admin@org1.test/msp"
retry ready 8444 || { head -n 12 peer.log; exit 1; }
retry peer channel join -b genesis.block
printf '{"type":"ccaas","label":"basic_1","path":""}\n' >metadata.json
printf '{"address":"127.0.0.1:19999","dial_timeout":"10s","tls_required":false}\n' >connection.json
tar czf code.tar.gz connection.json
tar czf basic.tgz metadata.json code.tar.gz
peer lifecycle chaincode install basic.tgz
CCID=$(peer lifecycle chaincode calculatepackageid basic.tgz)
export CCID
./contract >service.log 2>&1 &
echo "$!" >>nodes.pid
opts=(-o "$ORDERER" --tls --cafile "$ORDERER_CA" --channelID bench --name basic --version 1.0 --sequence 1)
retry peer lifecycle chaincode approveformyorg "${opts[@]}" --package-id "$CCID"
retry peer lifecycle chaincode commit "${opts[@]}" --peerAddresses "$ENDPOINT" --tlsRootCertFiles "$PEER_CA"
peer lifecycle chaincode querycommitted -C bench -n basic
export CORE_PEER_LOCALMSPID=OrdererMSP CORE_PEER_MSPCONFIGPATH="$ORDERORG/users/Admin@ordering.test/msp"
retry node "$SRC/client.mjs" check
for n in 1 2 3; do admin "$n" list; done
