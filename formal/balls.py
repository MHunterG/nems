"""Independent, unsnapped interval checks of the strict-mode witnesses.
Run with python-flint 0.9.0. No imports from nems or the reference evaluator.
"""
import csv
import json
from pathlib import Path
from flint import acb, arb, ctx

HERE = Path(__file__).resolve().parent


def read_tree(word):
    # Work backwards from the root, so no RPN stack implementation is shared.
    stream = iter(reversed(word))
    def read():
        token = next(stream)
        if token in "1xy":
            return token
        if token != "E":
            raise ValueError(token)
        right = read()
        return (read(), right)
    tree = read()
    assert next(stream,None) is None
    return tree


def evaluate(tree, env, real):
    if isinstance(tree,str):
        return env[tree]
    left = tree[0]
    # An interval straddling a logarithm cut encloses both limiting arguments.
    # In complex mode, cancel only exp(L(t)), after checking t != 0.
    # L(t) has the exact tree (1, ((1,t),1)).
    if (not real and isinstance(left,tuple) and left[0]=='1'
        and isinstance(left[1],tuple) and left[1][1]=='1'
        and isinstance(left[1][0],tuple) and left[1][0][0]=='1'):
        ea = evaluate(left[1][0][1],env,real)
        assert not ea.contains(0)
    else:
        ea = evaluate(left,env,real).exp()
    b = evaluate(tree[1],env,real)
    if real:
        assert b > 0, b
    else:
        assert not b.contains(0), b
    v = ea-b.log()
    assert v.is_finite()
    return v


def cases(name):
    if name in ('pi', 'minus_pi', 'ln_pi', 'exp_pi'):
        p = arb.pi()
        target = {'pi': p, 'minus_pi': -p, 'ln_pi': p.log(), 'exp_pi': p.exp()}
        yield acb(0), acb(0), acb(target[name])
        return
    p = [arb(2)**k for k in (-24,-8,-2,-1,0,1,2,3)]
    p += [arb(1)+s*arb(2)**(-30) for s in (-1,1)]
    r = p + [-x for x in p] + [arb(0)]
    if name == 'log':
        for x in r:
            for y in (arb(0),arb(1),-arb(1),arb(2)**(-32),-arb(2)**(-32)):
                z = acb(x,y)
                if z!=0:
                    yield z,acb(0),z.log()
    if name == 'sqrt':
        for x in p:
            yield x,arb(0),x.sqrt()
    if name == 'inv':
        for x in r:
            if x!=0:
                yield x,arb(0),1/x
    if name == 'divide':
        for x in r:
            for y in r:
                if y!=0:
                    yield x,y,x/y
    if name in ('power','power_c'):
        for x in p:
            for y in r:
                if name == 'power_c':
                    yield acb(x),acb(y),acb(x**y)
                else:
                    yield x,y,x**y
    if name == 'logbase':
        for x in p:
            for y in p:
                if x!=1:
                    yield x,y,y.log()/x.log()


def main():
    ctx.prec = 768
    bound = arb(2)**(-300)
    out={}
    with (HERE.parent/'experiments/bounds/witnesses.tsv').open() as f:
        for item in csv.DictReader(f, delimiter='\t'):
            # The exact-axis switch in the three omitted rows is discontinuous.
            if item['name'] in ('root_at_zero','power_at_zero','complex_base') or item['sem'] not in ('R','C'):
                continue
            tree = read_tree(item['rpn'])
            name = item['name']
            count=0
            for x,y,target in cases(name):
                one = arb(1) if item['sem']=='R' else acb(1)
                got=evaluate(tree,{'x':x,'y':y,'1':one},item['sem']=='R')
                assert (got-target).contains(0), (name,x,y,got,target)
                assert abs(got-target) < bound * max(arb(1),abs(target)), (name,x,y,got,target)
                count+=1
            assert count>0
            out[name]=count
    print(json.dumps({'precision_bits':ctx.prec,'max_scaled_error':'< 2^-300',
        'cases':out,'total':sum(out.values())},indent=2))


if __name__=='__main__':
    main()
