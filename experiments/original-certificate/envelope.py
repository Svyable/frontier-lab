"""Last-query enclosure. Real operator derivation and FP contracts in README."""
import math
from norms import op, head_gain
import torch
import torch.nn.functional as F


SCALE = 65536
PAD = 66  # 0.001007080078125 per numerical interface
LIMIT = 256


def ticks(x, up=True):
    y = x.clamp(-LIMIT,LIMIT)*SCALE
    return (y.ceil() if up else y.floor()).long()


def divup(n, d):
    return (n+d-1)//d


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def sd(x):
    return (x.var(-1, unbiased=False)+1e-5).sqrt()


class Envelope:
    def __init__(self, m):
        self.m = m
        self.d = m.pos.shape[-1]
        self.gamma = m.ff[0].weight.double().abs().max()
        self.w1 = op(m.ff[1].weight)
        self.w2 = op(m.ff[3].weight)
        w = m.qkv.weight.double().view(3,3,self.d//3,self.d)
        self.q, self.k, self.v = w
        self.vnorm = op(self.v)
        self.out = op(m.out.weight)
        self.gain = head_gain(m.read[1].weight.double()*m.read[0].weight.double())
        self.temp = math.sqrt(self.d//3)

    def enclose(self, h, g, e, cached, audit=None):
        # h and g are the actual FP32 states after steps six and seven.
        # Work on the last query only. Never run the eighth block here.
        m = self.m
        qkv, pre = cached
        b = len(h)
        q, k, _ = qkv.double().view(b,-1,3,3,self.d//3).permute(2,0,3,1,4)
        old_scores = (k @ q[:,:,-1:, :].transpose(-1,-2)).squeeze(-1)/self.temp
        w = old_scores.softmax(-1)
        new_z = g+e
        x = m.norm(new_z).double()
        # Reassociate the key projection into one scalar direction per head.
        query = F.linear(x[:,-1], self.q.flatten(0,1)).view(b,3,-1)
        direction = torch.einsum("bhj,hjd->bhd", query, self.k)
        shift = (direction @ x.transpose(1,2))/self.temp - old_scores
        u = shift - (w*shift).sum(-1,keepdim=True)
        lin = w*(1+u+.5*u.square())
        lin = lin/lin.sum(-1, keepdim=True)
        bary = lin @ x
        proxy = torch.einsum("bhd,hjd->bhj", bary, self.v)
        # Subtract the normalized quadratic barycenter before bounding the
        # cubic remainder. The exact denominator is at least one by Jensen.
        dist = self.vnorm[None,:,None]*torch.cdist(bary,x,compute_mode="donot_use_mm_for_euclid_dist")
        rem = w*u.abs().pow(3)*u.clamp_min(0).exp()/6
        attention_error = self.out*norm((rem*dist).sum(-1))
        a = F.linear(proxy.flatten(1), m.out.weight.double())
        # Numerical contract at the attention output, in L2.
        a_ticks = ticks(attention_error)+PAD
        aerr = a_ticks.double()/SCALE
        z = new_z[:,-1]+a
        ff = m.ff
        p = F.linear(F.layer_norm(z,(self.d,),ff[0].weight.double(),
                                  ff[0].bias.double(),ff[0].eps),
                     ff[1].weight.double(),ff[1].bias.double())
        t = pre.double()
        dt = p-t
        density = (-.5*t.square()).exp()/math.sqrt(2*math.pi)
        slope = .5*(1+torch.erf(t/math.sqrt(2))) + t*density
        quadratic = .5*(2-t.square())*density*dt.square()
        # Use the old GELU value for the quadratic center, no new GELU.
        center = F.linear(F.gelu(t)+slope*dt+quadratic,ff[3].weight.double(),ff[3].bias.double())
        # Normalize augmented vectors (centered z, sqrt(d*eps)).
        # The denominator uses the geometric mean of the two stds.
        def ln_gain(x, radius):
            s = sd(x)
            lower = (s-radius/math.sqrt(self.d)).clamp_min(math.sqrt(1e-5))
            return 1/(s*lower).sqrt()
        remainder = self.w2*norm(dt.abs().pow(3))/3
        lip = self.w2*1.13*self.w1*self.gamma*ln_gain(z,aerr)
        target = .5*(g[:,-1].double()+a+center)
        f_ticks, lip_ticks = ticks(remainder)+1, ticks(lip)
        r_ticks = divup(SCALE*(a_ticks+f_ticks)+lip_ticks*a_ticks,2*SCALE)+PAD
        radius = r_ticks.double()/SCALE
        read_x = target+e[:,-1].double()
        read = m.read
        scores = F.linear(F.layer_norm(read_x,(self.d,),read[0].weight.double(),
                                       read[0].bias.double(),read[0].eps),
                          read[1].weight.double(),read[1].bias.double())
        gain = self.gain*ln_gain(read_x,radius)
        gain_ticks = ticks(gain)
        bound = divup(gain_ticks*r_ticks,SCALE)+PAD
        top, ids = ticks(scores, False).topk(2)
        margin = top[:,0]-top[:,1]
        move = norm(target-g[:,-1].double())
        prior = norm(g[:,-1].double()-h[:,-1].double())
        values = torch.stack((attention_error, remainder, lip, gain, move, prior, scores.abs().amax(1)))
        valid = (values >= 0).all(0) & (values <= LIMIT).all(0)
        contract = valid & (ticks(move)+r_ticks < ticks(prior,False))
        if audit is not None:
            audit.update(target=target,radius=radius,scores=scores,bound=bound,prior=prior,
                         movement=move+radius,a=a,aerr=aerr,valid=valid,x=x,
                         iatt=a_ticks,iff=f_ticks,ilp=lip_ticks,ir=r_ticks,ig=gain_ticks,
                         center=center,offset=ticks(move),prev=ticks(prior,False))
        return ids[:,0], valid & (margin > 2*bound), contract


def prefix(m, x):
    e = m.emb(x)+m.pos
    h = torch.zeros_like(e)
    for _ in range(6):
        h = m.step(h,e)
    cache = []
    def save(mod, args, value):
        cache.append(value if mod is m.qkv else value[:,-1])
    hooks = [layer.register_forward_hook(save) for layer in (m.qkv,m.ff[1])]
    try:
        g = m.step(h,e)
    finally:
        for hook in hooks:
            hook.remove()
    return h,g,e,cache
