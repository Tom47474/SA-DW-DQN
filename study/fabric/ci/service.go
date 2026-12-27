// Run the pinned Fabric Samples smart contract as a loopback-only external service.
package main

import (
    "log"
    "os"
    "github.com/hyperledger/fabric-chaincode-go/v2/shim"
    "github.com/hyperledger/fabric-contract-api-go/v2/contractapi"
    "github.com/hyperledger/fabric-samples/asset-transfer-basic/chaincode-go/chaincode"
)

func main() {
    cc, err := contractapi.NewChaincode(&chaincode.SmartContract{})
    if err != nil { log.Fatal(err) }
    server := &shim.ChaincodeServer{CCID:os.Getenv("CCID"), Address:"127.0.0.1:19999", CC:cc,
        TLSProps:shim.TLSProperties{Disabled:true}}
    if err := server.Start(); err != nil { log.Fatal(err) }
}
