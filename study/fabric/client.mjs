// A single 300-second offer window on a dedicated test channel.
// Report only transactions for which the Gateway confirms a VALID commit.
import * as grpc from '@grpc/grpc-js';
import { connect, signers } from '@hyperledger/fabric-gateway';
import { createPrivateKey, randomUUID } from 'node:crypto';
import { readFileSync, createWriteStream } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { setTimeout as wait } from 'node:timers/promises';
import { finished } from 'node:stream/promises';

const e = process.env;
const [mode, rateStr, file] = process.argv.slice(2);
const rate = Number(rateStr);
if (!['check', 'send', 'probe'].includes(mode) || e.TEST_ONLY !== 'YES' ||
    (mode !== 'check' && !(file && 0 < rate && rate <= 185))) {
    throw Error('Use run.py on an isolated benchmark channel');
}
const peer = new grpc.Client(e.ENDPOINT, grpc.credentials.createSsl(readFileSync(e.PEER_CA)),
    {'grpc.ssl_target_name_override': e.PEER_HOST, 'grpc.default_authority': e.PEER_HOST});
const gateway = connect({
    client: peer,
    identity: {mspId: e.USER_MSP, credentials: readFileSync(e.USER_CERT)},
    signer: signers.newPrivateKeySigner(createPrivateKey(readFileSync(e.USER_KEY))),
    evaluateOptions: () => ({deadline: Date.now() + 15000}),
    endorseOptions: () => ({deadline: Date.now() + 30000}),
    submitOptions: () => ({deadline: Date.now() + 30000}),
    commitStatusOptions: () => ({deadline: Date.now() + 60000})
});
const contract = gateway.getNetwork(e.CHANNEL).getContract(e.CHAINCODE);
const run = randomUUID();
try {
    // An absent asset is the expected answer. Also warm up the connection.
    await contract.evaluateTransaction('AssetExists', run);
    if (mode !== 'check') {
        const stream = createWriteStream(file, {flags: 'wx', mode: 0o600});
        const done = finished(stream);
        const duration = mode === 'probe' ? 4 : 300;
        const planned = Math.round(duration * rate);
        const pending = new Set();
        const start = performance.now();
        let dropped = 0;
        async function create(i) {
            const at = performance.now();
            let tx = '', block = '', outcome = 'UNCONFIRMED';
            try {
                const result = await contract.submitAsync('CreateAsset', {
                    arguments: [run + '-' + i, 'blue', '5', 'benchmark', '100']
                });
                tx = result.getTransactionId();
                const status = await result.getStatus();
                block = String(status.blockNumber);
                outcome = status.successful ? 'VALID' : 'INVALID_' + status.code;
            } catch (err) {
                outcome = 'UNCONFIRMED_' + (Number.isInteger(err.code) ? err.code : 'OTHER');
            }
            const end = performance.now();
            stream.write(JSON.stringify({i, tx, block, outcome, at_ms: at - start,
                commit_ms: end - start, latency_ms: end - at}) + '\n');
        }
        for (let i = 0; i < planned; i++) {
            const delay = start + (1000 * i / rate) - performance.now();
            if (delay > 0) await wait(delay);
            if (performance.now() >= start + duration * 1000 || pending.size >= 512) {
                dropped++;
                continue;
            }
            const task = create(i);
            pending.add(task);
            task.then(() => pending.delete(task));
        }
        await wait(Math.max(0, start + duration * 1000 - performance.now()));
        await Promise.all(pending);
        const elapsed_s = (performance.now() - start) / 1000;
        stream.end();
        await done;
        console.log(JSON.stringify({planned, dropped, elapsed_s}));
    }
} finally {
    gateway.close();
    peer.close();
}
