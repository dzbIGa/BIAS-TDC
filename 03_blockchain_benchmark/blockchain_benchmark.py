import json, os, time, statistics, hashlib
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

N_VALIDATORS=7
BLOCK_INTERVAL=0.5
RUNS=10
CAPACITIES=[64,128,256]

validator_priv=[ec.generate_private_key(ec.SECP256R1()) for _ in range(N_VALIDATORS)]
validator_pub=[k.public_key() for k in validator_priv]
cluster_priv=ec.generate_private_key(ec.SECP256R1())
cluster_pub=cluster_priv.public_key()
device_priv=ec.generate_private_key(ec.SECP256R1())
device_pub=device_priv.public_key()

# derive one session key for benchmark
shared=device_priv.exchange(ec.ECDH(), cluster_pub)
ks=HKDF(algorithm=hashes.SHA256(), length=32, salt=b'123456789012', info=b'BIAS-session').derive(shared)
aes=AESGCM(ks)

def make_tx(i):
    payload=(f'flow-{i}-'.encode()+os.urandom(192))[:256]
    nonce=i.to_bytes(12,'big',signed=False)
    aad=f'device-{i%100}|cluster-{i%10}'.encode()
    ct=aes.encrypt(nonce,payload,aad)
    rec={
      'device_hash': hashlib.sha256(f'device-{i%100}'.encode()).hexdigest(),
      'cluster_id': i%10,
      'timestamp_ms': 1700000000000+i,
      'nonce': nonce.hex(),
      'payload_hash': hashlib.sha256(payload).hexdigest(),
      'gcm_tag': ct[-16:].hex(),
    }
    body=json.dumps(rec,separators=(',',':'),sort_keys=True).encode()
    sig=cluster_priv.sign(body,ec.ECDSA(hashes.SHA256()))
    rec['signature']=sig.hex()
    return json.dumps(rec,separators=(',',':'),sort_keys=True).encode()

def consensus(block_bytes):
    digest=hashlib.sha256(block_bytes).digest()
    # pre-prepare leader signature and verification by replicas
    leader_sig=validator_priv[0].sign(digest,ec.ECDSA(hashes.SHA256()))
    for _ in validator_pub[1:]:
        validator_pub[0].verify(leader_sig,digest,ec.ECDSA(hashes.SHA256()))
    # prepare
    prepare=[k.sign(digest+b'prepare',ec.ECDSA(hashes.SHA256())) for k in validator_priv]
    for sig,p in zip(prepare,validator_pub):
        # each validator's vote verified by all other validators (simplified full-mesh)
        for _ in range(N_VALIDATORS-1):
            p.verify(sig,digest+b'prepare',ec.ECDSA(hashes.SHA256()))
    # commit
    commit=[k.sign(digest+b'commit',ec.ECDSA(hashes.SHA256())) for k in validator_priv]
    for sig,p in zip(commit,validator_pub):
        for _ in range(N_VALIDATORS-1):
            p.verify(sig,digest+b'commit',ec.ECDSA(hashes.SHA256()))

for cap in CAPACITIES:
    sizes=[]; proc=[]; auth=[]
    for r in range(RUNS):
        t0=time.perf_counter()
        txs=[make_tx(r*10000+i) for i in range(cap)]
        t1=time.perf_counter()
        header={'prev':'0'*64,'ts':1700000000+r,'validator_count':N_VALIDATORS,'tx_count':cap}
        block=json.dumps(header,separators=(',',':')).encode()+b'\n'+b'\n'.join(txs)
        c0=time.perf_counter(); consensus(block); c1=time.perf_counter()
        sizes.append(len(block)/1024)
        proc.append(c1-c0)
        auth.append((t1-t0)/cap*1000)
    mean_proc=statistics.mean(proc)
    lat=BLOCK_INTERVAL+mean_proc
    throughput=cap/lat
    print(cap, 'sizeKB', statistics.mean(sizes), statistics.stdev(sizes), 'consensus_ms', mean_proc*1000, statistics.stdev(proc)*1000, 'confirm_s', lat, 'throughput', throughput, 'auth_ms', statistics.mean(auth), statistics.stdev(auth))
