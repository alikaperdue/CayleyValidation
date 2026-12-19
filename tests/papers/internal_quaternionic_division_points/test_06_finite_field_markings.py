# SPDX-License-Identifier: Apache-2.0
"""Exhaust finite-field plane orbits and certify spin-image incidence."""
import unittest
from collections import deque
from itertools import combinations, product

from .model import (CPU_MARK, G, action, determinant, eye, gram, inverse, mod, mul, mv,
                    pair, rank, reflection, transvection, transpose)

pytestmark = CPU_MARK


def planes(p):
    for i,j in combinations(range(5),2):
        free = [(0,k) for k in range(i+1,5) if k!=j]+[(1,k) for k in range(j+1,5)]
        for values in product(range(p),repeat=len(free)):
            rows = [list(eye(5)[i]),list(eye(5)[j])]
            for (r,c),value in zip(free,values):
                rows[r][c] = value
            yield tuple(map(tuple,rows))


def canonical(u,v,p):
    u,v = list(u),list(v)
    i = next(i for i in range(5) if u[i] or v[i])
    if not u[i]:
        u,v = v,u
    a = pow(u[i],-1,p)
    u = [a*x%p for x in u]
    v = [(y-v[i]*x)%p for x,y in zip(u,v)]
    j = next(j for j in range(i+1,5) if v[j])
    a = pow(v[j],-1,p)
    v = [a*x%p for x in v]
    return tuple((x-u[j]*y)%p for x,y in zip(u,v)),tuple(v)


def plane_type(T,p):
    H = gram(T)
    r = rank(H,p)
    if r==0:
        return (0,0)
    d = H[0][0]*H[1][1]-H[0][1]**2
    if r==1:
        d = next(x for x in (H[0][0],H[1][1],2*H[0][1]) if x%p)
    return r,pow(d%p,(p-1)//2,p)


def orbit(start,images,p):
    seen = {start}
    todo = deque([start])
    while todo:
        u,v = todo.popleft()
        for image in images:
            point = canonical(image[u],image[v],p)
            if point not in seen:
                seen.add(point)
                todo.append(point)
    return seen


def witt_extension(source, target, vectors, p):
    """Extend a matched Gram basis one independent source vector at a time."""
    source = list(source)
    for v in eye(5):
        if rank((*source,v),p) > len(source):
            source.append(v)
    H = gram(source)

    def extend(rows):
        i = len(rows)
        if i == 5:
            return rows
        for w in vectors[1:]:
            if (pair(w,w)-H[i][i]) % p:
                continue
            if any((pair(w,v)-H[i][j]) % p for j,v in enumerate(rows)):
                continue
            if rank((*rows,w),p) > i:
                result = extend((*rows,w))
                if result is not None:
                    return result
        return None

    completed = extend(target)
    if completed is None:
        raise ValueError("no extension of the plane isometry")
    return mod(mul(transpose(completed),inverse(transpose(source),p)),p)


def spinor_norm(g, p):
    """Reduce an isometry along the orthogonal axes by reflections."""
    norm = 1
    for i,e in enumerate(eye(5)):
        w = tuple(row[i] for row in g)
        if w == e:
            continue
        difference = tuple(x-y for x,y in zip(w,e))
        if pair(difference,difference) % p:
            corrections = (difference,)
        else:
            corrections = (tuple(x+y for x,y in zip(w,e)),e)
        for v in corrections:
            norm = norm*pair(v,v) % p
            g = mod(mul(reflection(v),g),p)
    if g != eye(5):
        raise ValueError("reflection decomposition failed")
    return norm


def spin_correct(g, target, vectors, p):
    if determinant(g) % p == p-1:
        v = next(v for v in vectors[1:] if pair(v,v)%p and
                 all(not pair(v,w)%p for w in target))
        g = mod(mul(reflection(v),g),p)
    if pow(spinor_norm(g,p),(p-1)//2,p)==1:
        return g
    radical = next((v for v in vectors[1:] if rank((*target,v),p)==2 and
                    all(not pair(v,w)%p for w in target)),None)
    if radical is None:
        r = next(v for v in vectors[1:] if not pair(v,v)%p and
                 all(not pair(v,w)%p for w in target))
        s = next(v for v in vectors if pair(r,v)%p and not pair(v,v)%p and
                 all(not pair(v,w)%p for w in target))
    else:
        r = radical
        a = next(v for v in target if rank((r,v),p)==2)
        s = next(v for v in vectors if pair(r,v)%p and not pair(v,v)%p and not pair(a,v)%p)
    z = next(z for z in range(1,p) if pow(z,(p-1)//2,p)!=1)
    u,v = tuple(x+y for x,y in zip(r,s)),tuple(x+z*y for x,y in zip(r,s))
    return mod(mul(mul(reflection(u),reflection(v)),g),p)


class FiniteFieldMarkings(unittest.TestCase):
    def test_all_planes_in_two_small_fields(self):
        for p in (3,5):
            universe = set(planes(p))
            self.assertEqual(len(universe),(p**5-1)*(p**4-1)//((p*p-1)*(p-1)))
            gens = [mod(action(transvection(v)),p) for v in (*eye(4),(1,1,0,0))]
            vectors = list(product(range(p),repeat=5))
            images = [{v:tuple(x%p for x in mv(g,v)) for v in vectors} for g in gens]
            reps = {}
            for T in sorted(universe):
                reps.setdefault(plane_type(T,p),T)
            remaining = set(universe)
            extensions = 0
            sizes = {}
            for kind,start in reps.items():
                component = orbit(start,images,p)
                self.assertTrue(component<=remaining)
                remaining -= component
                self.assertTrue(all(plane_type(T,p)==kind for T in component))
                sizes[kind] = len(component)
                for A in (center for key,center in reps.items() if key[0]==2):
                    witness = next(T for T in sorted(component)
                                   if rank(A+T,p)==4 and rank(gram(A+T),p)==3)
                    # Independent Witt extension from a matched target basis.
                    T = tuple(tuple((r*witness[0][i]+s*witness[1][i])%p for i in range(5))
                              for r,s in product(range(p), repeat=2) if r or s)
                    matched = next((u,v) for u,v in product(T,repeat=2)
                                   if mod(gram((u,v)),p)==mod(gram(start),p) and rank((u,v),p)==2)
                    raw = witt_extension(start,matched,vectors,p)
                    lifted = spin_correct(raw,matched,vectors,p)
                    self.assertEqual(mod(mul(mul(transpose(lifted),G),lifted),p),mod(G,p))
                    self.assertEqual(determinant(lifted)%p,1)
                    self.assertEqual(pow(spinor_norm(lifted,p),(p-1)//2,p),1)
                    image = canonical(*(tuple(x%p for x in mv(lifted,v)) for v in start),p)
                    self.assertEqual(image,witness)
                    extensions += 1
            self.assertFalse(remaining)
            # In the stabilizer of <r,a>, reflections in r+s and r+zs
            # correct a nonsquare spinor norm while preserving the plane.
            r,s = (1,0,0,1,0),(1,0,0,-1,0)
            a = eye(5)[1]
            z = next(z for z in range(1,p) if pow(z,(p-1)//2,p)!=1)
            u,v = tuple(x+y for x,y in zip(r,s)),tuple(x+z*y for x,y in zip(r,s))
            h = mod(mul(reflection(u),reflection(v)),p)
            self.assertEqual(mul(mul(transpose(h),G),h)[0][0]%p,1)
            self.assertEqual(rank((r,a,mv(h,r),mv(h,a)),p),2)
            self.assertEqual(pow((pair(u,u)*pair(v,v))%p,(p-1)//2,p),p-1)
            self.assertEqual(mod(mul(h,mod(mul(reflection(v),reflection(u)),p)),p),eye(5))
            print("field",p,"all target planes",len(universe),"orbit sizes",sizes,"Witt extensions",extensions)
