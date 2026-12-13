"""One bounded host staging area. Device features live for one minibatch."""
import numpy as np
import torch

from ..protocol import N, SIZE, require

BATCH_SIZE = 16384


class Batches:
    def __init__(self):
        self.x = torch.empty(BATCH_SIZE, 12, 6, dtype=torch.float32, pin_memory=True)
        self.index = torch.empty(BATCH_SIZE, 3, dtype=torch.long, pin_memory=True)
        self.positions = torch.arange(12, device="cuda:0")

    def inputs(self, data, ids):
        n = len(ids)
        np.take(data["x"], ids, axis=0, out=self.x[:n].numpy())
        host = self.index[:n].numpy()
        host[:, 0] = ids % N
        host[:, 1] = (ids % SIZE) // N
        host[:, 2] = data["kinds"][ids // SIZE]
        # Blocking copy protects the reusable pinned buffers from premature reuse.
        node, start, kind = self.index[:n].to("cuda:0").unbind(1)
        return (self.x[:n].to("cuda:0"), node, start[:, None]+self.positions, kind[:, None].expand(-1, 12))


@torch.inference_mode()
def predict(model, data, batches):
    model.eval()
    scores = np.empty((len(data["x"]), 2), np.float32)
    for start in (day+j for day in range(0, len(scores), SIZE) for j in range(0, SIZE, BATCH_SIZE)):
        ids = np.arange(start, min(start+BATCH_SIZE, (start//SIZE+1)*SIZE))
        scores[ids] = model(*batches.inputs(data, ids)).cpu().numpy()
    require(np.isfinite(scores).all(), "nonfinite logits")
    z = scores.astype(np.float64)
    p = np.exp(z-z.max(1, keepdims=True))
    return scores, p/p.sum(1, keepdims=True), scores.argmax(1).astype(np.uint8)
