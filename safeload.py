# Restricted reader for legacy (pre-1.6) torch checkpoints.
# Only OrderedDicts and tensor storages are allowed; any other global is refused, so no code can run.
import pickle, struct, collections, numpy as np, torch
_DT = {'FloatStorage': np.float32, 'LongStorage': np.int64, 'DoubleStorage': np.float64, 'IntStorage': np.int32}
class _ST:
    def __init__(s, name): s.name = name
class _Ref:
    def __init__(s, key, off, size, stride): s.key, s.off, s.size, s.stride = key, off, tuple(size), tuple(stride)
def _rebuild(key, off, size, stride, *a): return _Ref(key, off, size, stride)
class _Plain(pickle.Unpickler):
    def find_class(s, m, n): raise pickle.UnpicklingError(f'blocked {m}.{n}')
class _U(pickle.Unpickler):
    meta = {}
    def find_class(s, m, n):
        if (m, n) == ('collections', 'OrderedDict'): return collections.OrderedDict
        if m == 'torch._utils' and n in ('_rebuild_tensor_v2', '_rebuild_tensor'): return _rebuild
        if m == 'torch' and n in _DT: return _ST(n)
        raise pickle.UnpicklingError(f'blocked {m}.{n}')
    def persistent_load(s, pid):
        assert pid[0] == 'storage'
        st, key, loc, numel = pid[1:5]
        s.meta[key] = st.name
        return key
def load(path):
    with open(path, 'rb') as f:
        for _ in range(3): _Plain(f).load()
        u = _U(f); obj = u.load()
        keys = _Plain(f).load()
        data = {}
        for k in keys:
            n = struct.unpack('<q', f.read(8))[0]
            dt = _DT[u.meta[k]]
            data[k] = np.frombuffer(f.read(n * np.dtype(dt).itemsize), dtype=dt).copy()
    out = collections.OrderedDict()
    for name, r in obj.items():
        arr = np.lib.stride_tricks.as_strided(data[r.key][r.off:], shape=r.size,
              strides=tuple(s * data[r.key].itemsize for s in r.stride)) if r.size else data[r.key][r.off:r.off+1].reshape(())
        out[name] = torch.from_numpy(np.ascontiguousarray(arr))
    return out
