"""Use exact torch L2 neighbors in the pinned TALENT implementation."""

from pathlib import Path


def load_tabr(root):
    path = Path(root) / "TALENT/TALENT/model/models/tabr.py"
    src = (
        path.read_text()
        .replace("import faiss.contrib.torch_utils", "")
        .replace("import faiss", "")
    )
    i = src.index("            if self.search_index is None:")
    j = src.index("            if is_train:", i)
    src = (
        src[:i]
        + """            distances, context_idx = torch.cdist(k.float(), candidate_k.float()).square().topk(context_size+int(is_train), largest=False)
"""
        + src[j:]
    )
    env = {"__name__": "tabr_cpu"}
    exec(compile(src, str(path), "exec"), env)  # noqa: S102 - pinned source verified by restore.py
    return env["TabR"]
