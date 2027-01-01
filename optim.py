import numpy as np, math

class AdamW:
    def __init__(self, params, lr=6e-3, betas=(0.9,0.95), eps=1e-8, weight_decay=0.02, clip=1.0):
        self.params = params  # list of (name, Tensor)
        self.lr = lr; self.betas = betas; self.eps = eps; self.wd = weight_decay; self.clip = clip
        self.m = {n: np.zeros_like(p.data) for n,p in params}
        self.v = {n: np.zeros_like(p.data) for n,p in params}
        self.t = 0
    def zero_grad(self):
        for _,p in self.params: p.grad = None
    def step(self, lr=None):
        if lr is not None: self.lr = lr
        self.t += 1
        # global norm clip
        total = 0.0
        for _,p in self.params:
            if p.grad is not None: total += float(np.sum(p.grad.astype(np.float64)**2))
        norm = math.sqrt(total)
        scale = 1.0
        if norm > self.clip and norm>0: scale = self.clip/norm
        b1,b2 = self.betas
        for name,p in self.params:
            if p.grad is None: continue
            g = p.grad * scale
            self.m[name] = b1*self.m[name] + (1-b1)*g
            self.v[name] = b2*self.v[name] + (1-b2)*(g*g)
            mhat = self.m[name]/(1-b1**self.t)
            vhat = self.v[name]/(1-b2**self.t)
            # decoupled wd only for 2D weights
            if p.data.ndim==2 and self.wd!=0:
                p.data -= self.lr * self.wd * p.data
            p.data -= self.lr * mhat/(np.sqrt(vhat)+self.eps)
            p.data = p.data.astype(np.float32)
        return norm

def get_lr(step, total_steps, base_lr, warmup=100, min_lr_ratio=0.1):
    if step < warmup:
        return base_lr * (step+1)/warmup
    if step >= total_steps:
        return base_lr * min_lr_ratio
    progress = (step-warmup)/max(1,(total_steps-warmup))
    cosine = 0.5*(1+math.cos(math.pi*progress))
    return base_lr * (min_lr_ratio + (1-min_lr_ratio)*cosine)
