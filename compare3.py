import json
def load(p): return json.load(open(p))
A=load('train_metrics_A2.json'); B=load('train_metrics_B.json'); C=load('train_metrics_B2.json')
def rets(d): return [round(e['return'],1) for e in d]
def roots(d): return [1 if e['return']>=100 else 0 for e in d]
def conv(d):
    r=roots(d)
    for i in range(len(r)):
        if all(r[i:]): return i+1
    return None
def cum(d):
    if 'real_steps_cumul' in d[0]: return [e['real_steps_cumul'] for e in d]
    s=0;out=[]
    for e in d: s+=e['length'];out.append(s)
    return out
for name,d in [('A',A),('B-naif',B),('B-enrichi',C)]:
    c=conv(d); cu=cum(d)
    print(name,'N',len(d),'conv_ep',c,'steps@conv',cu[c-1] if c else '?','total_steps',cu[-1],'fails',sum(1 for x in roots(d) if x==0))
print('C_ret',rets(C))
