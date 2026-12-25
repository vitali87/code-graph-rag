"""Scratch only, never merged: which order of faiss and torch crashes on macOS."""
import subprocess
import sys

TORCH = "import torch; [torch.tril(torch.ones((1024,1024),dtype=torch.uint8)).view(1,1024,1024) for _ in range(20)]; m=torch.nn.Linear(768,768); [m(torch.randn(64,512,768)).sum().item() for _ in range(3)]\n"
FAISS = "import faiss, numpy as np; ix=faiss.IndexHNSWFlat(768,16); ix.add(np.random.rand(2000,768).astype('float32')); ix.search(np.random.rand(64,768).astype('float32'),5)\n"
FLAT = "import faiss, numpy as np; ix=faiss.IndexFlatIP(4); ix.add(np.random.rand(3,4).astype('float32')); ix.search(np.random.rand(1,4).astype('float32'),2)\n"
MILVUS = """
import tempfile, os
from pymilvus import MilvusClient, DataType
p=os.path.join(tempfile.mkdtemp(),'m.db')
c=MilvusClient(uri=p)
c.create_collection('x',dimension=4,metric_type='COSINE')
c.insert('x',[{'id':i,'vector':[1.0,0.1*i,0.0,0.0]} for i in range(5)])
print(len(c.search('x',data=[[1.0,0,0,0]],limit=2)[0]), end=' ')
c.close()
"""
THREAD = "import threading\ndef run():\n    " + TORCH.replace("\n", "\n    ") + "\nt=threading.Thread(target=run); t.start(); t.join()\n"
CASES = {
    "torch alone": (TORCH, {}),
    "faiss import, torch": ("import faiss\n" + TORCH, {}),
    "faiss flat search, torch": (FLAT + TORCH, {}),
    "faiss hnsw, torch": (FAISS + TORCH, {}),
    "torch import, faiss hnsw, torch": ("import torch\n" + FAISS + TORCH, {}),
    "torch, faiss hnsw, torch": (TORCH + FAISS + TORCH, {}),
    "milvus, torch": (MILVUS + TORCH, {}),
    "milvus, torch in a thread": (MILVUS + THREAD, {}),
    "torch import, milvus, torch": ("import torch\n" + MILVUS + TORCH, {}),
    "torch, milvus, torch": (TORCH + MILVUS + TORCH, {}),
    "milvus, torch 1 thread": (MILVUS + "import torch; torch.set_num_threads(1)\n" + TORCH, {}),
    "faiss 1 thread, milvus, torch": ("import faiss; faiss.omp_set_num_threads(1)\n" + MILVUS + TORCH, {}),
    "faiss 1 thread, hnsw, torch": ("import faiss; faiss.omp_set_num_threads(1)\n" + FAISS + TORCH, {}),
    "milvus, torch OMP_NUM_THREADS=1": (MILVUS + TORCH, {"OMP_NUM_THREADS": "1"}),
}
ROUNDS = 12


def main() -> None:
    import os
    from concurrent.futures import ThreadPoolExecutor

    def one(job):
        name, code, env = job
        r = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code], capture_output=True, text=True, timeout=300, env={**os.environ, **env}, check=False)
        return name, r.returncode, r.stderr[-1500:]

    jobs = [(n, c, e) for n, (c, e) in CASES.items() for _ in range(ROUNDS)]
    seen: dict[str, list] = {}
    with ThreadPoolExecutor(3) as pool:
        for name, code, err in pool.map(one, jobs):
            seen.setdefault(name, []).append((code, err))
    for name, results in seen.items():
        bad = [r for r in results if r[0]]
        print(f"RESULT {name}: {len(bad)} of {len(results)} died, codes {sorted({r[0] for r in bad})}")
    for name, results in seen.items():
        for code, err in [r for r in results if r[0]][:1]:
            print(f"--- {name} exit {code}\n{err}")


main()
