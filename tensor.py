"""Hand-written reverse-mode autograd over float32 NumPy arrays. NumPy only."""
import numpy as np

def _unbroadcast(grad, shape):
    # sum grad to match shape (broadcasting-aware reduction)
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    axes = tuple(i for i, d in enumerate(shape) if d == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad.reshape(shape)

class Tensor:
    __slots__ = ('data','grad','_parents','_op','_ctx','_is_leaf')
    def __init__(self, data, _parents=(), _op='', _ctx=None):
        if isinstance(data, np.ndarray):
            self.data = data.astype(np.float32, copy=False) if data.dtype != np.float32 else data
        else:
            self.data = np.array(data, dtype=np.float32)
        self.grad = None
        self._parents = tuple(_parents)
        self._op = _op
        self._ctx = _ctx or {}
        self._is_leaf = len(self._parents) == 0
    # --- helpers ---
    @property
    def shape(self): return self.data.shape
    @property
    def ndim(self): return self.data.ndim
    def __repr__(self): return f"Tensor(shape={self.data.shape}, op={self._op})"
    def zero_grad(self): self.grad = None
    def _accum(self, parent, g):
        if g is None: return
        g = np.asarray(g, dtype=np.float32)
        if parent.grad is None:
            parent.grad = g.copy()
        else:
            parent.grad += g
    # --- binary ops ---
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        out = Tensor(self.data + other.data, (self, other), 'add')
        return out
    __radd__ = __add__
    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        out = Tensor(self.data - other.data, (self, other), 'sub')
        return out
    def __rsub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        return other.__sub__(self)
    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        out = Tensor(self.data * other.data, (self, other), 'mul')
        return out
    __rmul__ = __mul__
    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        out = Tensor(self.data / other.data, (self, other), 'div')
        return out
    def __rtruediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        return other.__truediv__(self)
    def __pow__(self, power):
        out = Tensor(np.power(self.data, power), (self,), 'pow', {'power': power})
        return out
    def __neg__(self):
        return self * -1.0
    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        out = Tensor(np.matmul(self.data, other.data), (self, other), 'matmul')
        return out
    # --- unary ---
    def exp(self):
        d = np.exp(self.data)
        return Tensor(d, (self,), 'exp', {'out': d})
    def log(self):
        return Tensor(np.log(self.data), (self,), 'log')
    def tanh(self):
        d = np.tanh(self.data)
        return Tensor(d, (self,), 'tanh', {'out': d})
    def sum(self, axis=None, keepdims=False):
        return Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), (self,), 'sum', {'axis': axis, 'keepdims': keepdims, 'shape': self.data.shape})
    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        else:
            if isinstance(axis, tuple):
                n = 1
                for a in axis: n *= self.data.shape[a]
            else:
                n = self.data.shape[axis]
        out = self.sum(axis=axis, keepdims=keepdims)
        # scale via mul by 1/n using Tensor mul? Instead directly scale data and ctx
        out.data = (out.data / np.float32(n)).astype(np.float32)
        out._ctx['scale'] = np.float32(1.0/n)
        out._op = 'mean'
        return out
    def reshape(self, *shape):
        if len(shape)==1 and isinstance(shape[0], (tuple,list)): shape = tuple(shape[0])
        return Tensor(self.data.reshape(shape), (self,), 'reshape', {'shape': self.data.shape})
    def transpose(self, *axes):
        if len(axes)==1 and isinstance(axes[0], (tuple,list)): axes = tuple(axes[0])
        if len(axes)==0: axes = tuple(reversed(range(self.data.ndim)))
        return Tensor(np.transpose(self.data, axes), (self,), 'transpose', {'axes': axes})
    def swapaxes(self, a1, a2):
        return Tensor(np.swapaxes(self.data, a1, a2), (self,), 'swapaxes', {'a1':a1,'a2':a2})
    def __getitem__(self, key):
        return Tensor(self.data[key], (self,), 'getitem', {'key': key})
    # --- composite fused ops ---
    def softmax(self, axis=-1):
        x = self.data - np.max(self.data, axis=axis, keepdims=True)
        e = np.exp(x)
        s = e / np.sum(e, axis=axis, keepdims=True)
        return Tensor(s.astype(np.float32), (self,), 'softmax', {'out': s, 'axis': axis})
    def gelu(self):
        # tanh approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
        x = self.data
        c = np.float32(np.sqrt(2.0/np.pi))
        inner = c * (x + np.float32(0.044715) * x**3)
        t = np.tanh(inner)
        out = np.float32(0.5) * x * (1.0 + t)
        return Tensor(out.astype(np.float32), (self,), 'gelu', {'x': x, 't': t, 'c': c})
    def layer_norm(self, weight=None, bias=None, eps=1e-5):
        # weight/bias are Tensor or None, over last axis
        x = self.data
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        inv = 1.0/np.sqrt(var+eps)
        xhat = (x-mean)*inv
        w = weight.data if isinstance(weight, Tensor) else (np.ones(x.shape[-1], dtype=np.float32) if weight is None else weight)
        b = bias.data if isinstance(bias, Tensor) else (np.zeros(x.shape[-1], dtype=np.float32) if bias is None else bias)
        out = xhat * w + b
        parents = (self,) + ((weight,) if isinstance(weight, Tensor) else ()) + ((bias,) if isinstance(bias, Tensor) else ())
        return Tensor(out.astype(np.float32), parents, 'layer_norm', {'x':x,'mean':mean,'inv':inv,'xhat':xhat,'w':w,'b':b,'eps':eps,'has_w':isinstance(weight,Tensor),'has_b':isinstance(bias,Tensor)})

def embedding_lookup(x_tensor, indices):
    # x_tensor: (V,D) Tensor, indices: np int array
    out_data = x_tensor.data[indices]
    return Tensor(out_data, (x_tensor,), 'embedding', {'indices': indices, 'shape': x_tensor.data.shape})

def concat(tensors, axis=0):
    datas = [t.data for t in tensors]
    out = np.concatenate(datas, axis=axis)
    return Tensor(out, tuple(tensors), 'concat', {'axis': axis, 'sizes': [d.shape[axis] for d in datas]})

def cross_entropy(logits, targets):
    # logits Tensor (...,V), targets np int array (...)
    x = logits.data
    V = x.shape[-1]
    flat_x = x.reshape(-1, V)
    flat_t = targets.reshape(-1)
    # logsumexp
    m = np.max(flat_x, axis=1, keepdims=True)
    e = np.exp(flat_x - m)
    s = np.sum(e, axis=1, keepdims=True)
    logsumexp = (m + np.log(s)).reshape(-1)
    n = flat_t.size
    correct = flat_x[np.arange(n), flat_t]
    loss = np.mean(logsumexp - correct)
    # softmax probs for backward
    probs = e / s
    return Tensor(np.array(loss, dtype=np.float32), (logits,), 'cross_entropy', {'probs': probs, 'targets': flat_t, 'n': n, 'shape': x.shape})

# backward dispatch
def _backward_node(node, grad_out):
    op = node._op
    ctx = node._ctx
    parents = node._parents
    if op == 'add':
        a,b = parents
        node._accum(a, _unbroadcast(grad_out, a.data.shape))
        node._accum(b, _unbroadcast(grad_out, b.data.shape))
    elif op == 'sub':
        a,b = parents
        node._accum(a, _unbroadcast(grad_out, a.data.shape))
        node._accum(b, _unbroadcast(-grad_out, b.data.shape))
    elif op == 'mul':
        a,b = parents
        node._accum(a, _unbroadcast(grad_out * b.data, a.data.shape))
        node._accum(b, _unbroadcast(grad_out * a.data, b.data.shape))
    elif op == 'div':
        a,b = parents
        node._accum(a, _unbroadcast(grad_out / b.data, a.data.shape))
        node._accum(b, _unbroadcast(grad_out * (-a.data/(b.data**2)), b.data.shape))
    elif op == 'pow':
        (a,) = parents; p = ctx['power']
        node._accum(a, grad_out * p * (a.data**(p-1)))
    elif op == 'matmul':
        a,b = parents
        # grad_a = grad_out @ b^T (swap last two axes), grad_b = a^T @ grad_out
        ga = np.matmul(grad_out, np.swapaxes(b.data, -1, -2))
        gb = np.matmul(np.swapaxes(a.data, -1, -2), grad_out)
        node._accum(a, _unbroadcast(ga, a.data.shape))
        node._accum(b, _unbroadcast(gb, b.data.shape))
    elif op == 'exp':
        (a,) = parents
        node._accum(a, grad_out * ctx['out'])
    elif op == 'log':
        (a,) = parents
        node._accum(a, grad_out / a.data)
    elif op == 'tanh':
        (a,) = parents
        node._accum(a, grad_out * (1 - ctx['out']**2))
    elif op == 'sum':
        (a,) = parents
        g = grad_out
        if not ctx['keepdims'] and ctx['axis'] is not None:
            # expand dims
            if isinstance(ctx['axis'], tuple):
                for ax in sorted(ctx['axis']):
                    g = np.expand_dims(g, ax)
            else:
                g = np.expand_dims(g, ctx['axis'])
        node._accum(a, np.broadcast_to(g, a.data.shape).copy())
    elif op == 'mean':
        (a,) = parents
        g = grad_out * ctx['scale']
        if not ctx['keepdims'] and ctx['axis'] is not None:
            if isinstance(ctx['axis'], tuple):
                for ax in sorted(ctx['axis']):
                    g = np.expand_dims(g, ax)
            else:
                g = np.expand_dims(g, ctx['axis'])
        node._accum(a, np.broadcast_to(g, a.data.shape).copy())
    elif op == 'reshape':
        (a,) = parents
        node._accum(a, grad_out.reshape(ctx['shape']))
    elif op == 'transpose':
        (a,) = parents
        axes = ctx['axes']
        inv = np.argsort(axes)
        node._accum(a, np.transpose(grad_out, inv))
    elif op == 'swapaxes':
        (a,) = parents
        node._accum(a, np.swapaxes(grad_out, ctx['a1'], ctx['a2']))
    elif op == 'getitem':
        (a,) = parents
        g = np.zeros_like(a.data)
        # np.add.at handles slices? Use it; for basic slicing it works in numpy>=1.?? fallback to direct add
        try:
            np.add.at(g, ctx['key'], grad_out)
        except Exception:
            g[ctx['key']] += grad_out
        node._accum(a, g)
    elif op == 'softmax':
        (a,) = parents
        s = ctx['out']; axis = ctx['axis']
        dot = np.sum(grad_out * s, axis=axis, keepdims=True)
        node._accum(a, s * (grad_out - dot))
    elif op == 'gelu':
        (a,) = parents
        x = ctx['x']; t = ctx['t']; c = ctx['c']
        # out = 0.5*x*(1+t), t=tanh(c*(x+0.044715 x^3))
        # dt/dx = (1-t^2)*c*(1+3*0.044715 x^2)
        dt = (1 - t**2) * c * (1 + 3*0.044715 * x**2)
        dout_dx = 0.5*(1+t) + 0.5*x*dt
        node._accum(a, grad_out * dout_dx)
    elif op == 'layer_norm':
        x = ctx['x']; mean = ctx['mean']; inv = ctx['inv']; xhat = ctx['xhat']; w = ctx['w']
        # grad wrt out
        gout = grad_out
        idx = 1  # parents[0] is x
        if ctx['has_w']:
            weight = parents[idx]; idx+=1
            gw = np.sum(gout * xhat, axis=tuple(range(gout.ndim-1)))
            node._accum(weight, gw)
        if ctx['has_b']:
            bias = parents[idx]; idx+=1
            gb = np.sum(gout, axis=tuple(range(gout.ndim-1)))
            node._accum(bias, gb)
        dxhat = gout * w
        N = x.shape[-1]
        c1 = np.sum(dxhat * xhat, axis=-1, keepdims=True)
        c2 = np.sum(dxhat, axis=-1, keepdims=True)
        dx = (inv / N) * (N * dxhat - c1 * xhat - c2)
        node._accum(parents[0], dx)
    elif op == 'embedding':
        (a,) = parents
        g = np.zeros_like(a.data)
        np.add.at(g, ctx['indices'], grad_out)
        node._accum(a, g)
    elif op == 'concat':
        axis = ctx['axis']; sizes = ctx['sizes']
        start = 0
        for parent, sz in zip(parents, sizes):
            sl = [slice(None)]*grad_out.ndim
            sl[axis] = slice(start, start+sz)
            node._accum(parent, grad_out[tuple(sl)])
            start += sz
    elif op == 'cross_entropy':
        (logits,) = parents
        probs = ctx['probs'].copy()
        n = ctx['n']
        probs[np.arange(n), ctx['targets']] -= 1.0
        probs /= n
        node._accum(logits, probs.reshape(ctx['shape']))
    else:
        raise ValueError(f"unknown op {op}")

# attach backward to Tensor class
def _backward(self, gradient=None):
    # topo sort
    topo = []
    visited = set()
    def build(v):
        if id(v) in visited: return
        visited.add(id(v))
        for p in v._parents:
            build(p)
        topo.append(v)
    build(self)
    if gradient is None:
        self.grad = np.ones_like(self.data)
    else:
        self.grad = np.array(gradient, dtype=np.float32)
    for node in reversed(topo):
        if node.grad is not None:
            if node._parents:
                _backward_node(node, node.grad)
            if not node._is_leaf:
                # free the intermediate gradient and its ctx right after consumption.
                # only true leaves (parameters, inputs) keep gradients -> halves peak RAM.
                node.grad = None
                node._ctx = {}
    # leaves keep grad

Tensor.backward = _backward
