# MobileNetV3-Large definition (Howard et al., 2019), written for the SortWise AI proof of concept.
import torch.nn as nn
def _md(v, d=8):
    n = max(d, int(v + d / 2) // d * d)
    return n + d if n < 0.9 * v else n
class HSig(nn.Module):
    def __init__(s): super().__init__(); s.relu = nn.ReLU6(inplace=True)
    def forward(s, x): return s.relu(x + 3) / 6
class HSwish(nn.Module):
    def __init__(s): super().__init__(); s.sigmoid = HSig()
    def forward(s, x): return x * s.sigmoid(x)
class SE(nn.Module):
    def __init__(s, c):
        super().__init__(); s.avg_pool = nn.AdaptiveAvgPool2d(1)
        s.fc = nn.Sequential(nn.Linear(c, _md(c // 4)), nn.ReLU(inplace=True), nn.Linear(_md(c // 4), c), HSig())
    def forward(s, x):
        b, c, _, _ = x.size(); return x * s.fc(s.avg_pool(x).view(b, c)).view(b, c, 1, 1)
def cbn(i, o, k, st, act=True):
    L = [nn.Conv2d(i, o, k, st, (k - 1) // 2, bias=False), nn.BatchNorm2d(o)]
    if act: L.append(HSwish())
    return nn.Sequential(*L)
class IR(nn.Module):
    def __init__(s, i, h, o, k, st, se, hs):
        super().__init__(); s.identity = st == 1 and i == o
        act = (lambda: HSwish()) if hs else (lambda: nn.ReLU(inplace=True))
        if i == h:
            s.conv = nn.Sequential(nn.Conv2d(h, h, k, st, (k-1)//2, groups=h, bias=False), nn.BatchNorm2d(h), act(),
                                   SE(h) if se else nn.Identity(), nn.Conv2d(h, o, 1, 1, 0, bias=False), nn.BatchNorm2d(o))
        else:
            s.conv = nn.Sequential(nn.Conv2d(i, h, 1, 1, 0, bias=False), nn.BatchNorm2d(h), act(),
                                   nn.Conv2d(h, h, k, st, (k-1)//2, groups=h, bias=False), nn.BatchNorm2d(h),
                                   SE(h) if se else nn.Identity(), act(), nn.Conv2d(h, o, 1, 1, 0, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): return x + s.conv(x) if s.identity else s.conv(x)
CFG = [[3,1,16,0,0,1],[3,4,24,0,0,2],[3,3,24,0,0,1],[5,3,40,1,0,2],[5,3,40,1,0,1],[5,3,40,1,0,1],[3,6,80,0,1,2],
       [3,2.5,80,0,1,1],[3,2.3,80,0,1,1],[3,2.3,80,0,1,1],[3,6,112,1,1,1],[3,6,112,1,1,1],[5,6,160,1,1,2],[5,6,160,1,1,1],[5,6,160,1,1,1]]
class MobileNetV3Large(nn.Module):
    def __init__(s):
        super().__init__(); ic = 16; L = [cbn(3, ic, 3, 2)]
        for k, t, c, se, hs, st in CFG:
            oc = _md(c); ex = _md(ic * t); L.append(IR(ic, ex, oc, k, st, se, hs)); ic = oc
        s.features = nn.Sequential(*L); s.conv = cbn(ic, ex, 1, 1); s.avgpool = nn.AdaptiveAvgPool2d(1)
        s.classifier = nn.Sequential(nn.Linear(ex, 1280), HSwish(), nn.Dropout(0.2), nn.Linear(1280, 1000))
    def forward(s, x): return s.classifier(s.avgpool(s.conv(s.features(x))).flatten(1))
