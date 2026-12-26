import json
A=json.load(open('train_metrics_A2.json'))
B=json.load(open('train_metrics_B.json'))
print('A_keys',list(A[0].keys()))
print('B_keys',list(B[0].keys()))
def rets(d): return [round(e['return'],1) for e in d]
def roots(d): return [1 if e['return']>=100 else 0 for e in d]
def conv(d):
    r=roots(d)
    for i in range(len(r)):
        if all(r[i:]): return i+1
    return None
def cum(d):
    if 'real_steps_cumul' in d[0]: return [e['real_steps_cumul'] for e in d]
    if 'length' in d[0]:
        s=0;out=[]
        for e in d: s+=e['length'];out.append(s)
        return out
    return None
cA,cB=cum(A),cum(B)
print('A_conv_ep',conv(A),'B_conv_ep',conv(B))
print('A_total_steps', cA[-1] if cA else '?','B_total_steps', cB[-1] if cB else '?')
print('A_steps@conv', cA[conv(A)-1] if cA else '?','B_steps@conv', cB[conv(B)-1] if cB else '?')
print('A_fails', sum(1 for x in roots(A) if x==0),'B_fails', sum(1 for x in roots(B) if x==0))
