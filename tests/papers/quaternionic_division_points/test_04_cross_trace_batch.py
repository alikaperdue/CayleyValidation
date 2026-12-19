# SPDX-License-Identifier: Apache-2.0
"""Compare cross-trace workloads, with an opt-in device benchmark."""
import os
import unittest
from time import perf_counter

import CayleyKernel as ck

from .model import CPU_MARK, action, flat, mul, mv, orth_operator, pair, regular, trace, transvection

pytestmark = CPU_MARK


def encoded_products(x, y, backend, engine, complex_path, device=False):
    t = perf_counter()
    sign = ck.twist(1, 2)
    #basis = [1, 1, 1, sign]
    basis = backend.asarray([1, 1, 1, sign], dtype=x.dtype)
    if complex_path:
        factors = backend.asarray([1, complex(0,2**0.5), complex(0,3**0.5), -sign*6**0.5])
        left, right = x*factors, y*factors
    else:
        weighted = [[(-2 if r&s&1 else 1)*(-3 if r&s&2 else 1) for s in range(4)]
                    for r in range(4)]
        left = (x*basis)[...,None,:]*backend.eye(4,dtype=x.dtype)
        right = (y*basis)[...,None,:]*backend.asarray(weighted)
    if device:
        backend.cuda.get_current_stream().synchronize()
    packed = perf_counter()
    out = engine(left, right)
    if device:
        backend.cuda.get_current_stream().synchronize()
    multiplied = perf_counter()
    out = out/factors if complex_path else out.sum(axis=-2)*basis
    if device:
        backend.cuda.get_current_stream().synchronize()
    return out, (packed-t, multiplied-packed, perf_counter()-multiplied)


class CrossTraceBatch(unittest.TestCase):
    def test_four_cross_traces(self):
        import numpy as np

        blocks = [
            (((0,1,1,0),(0,2,-1,0)), ((0,3,-2,0),(0,-1,4,0))),
            (((0,3*10**6,2*10**6,0),(0,2,1,0)),
             ((0,10**6,-10**6,0),(0,10**6+1,-10**6,0))),
        ]
        x = np.array([[b for b in B for _ in P] for B,P in blocks], dtype=np.int64)
        y = np.array([[p for _ in B for p in P] for B,P in blocks], dtype=np.int64)
        bound = 24*int(np.abs(x).max())*int(np.abs(y).max())
        self.assertLess(bound,2**53)
        expected = np.array([[sum(m[i][i] for i in range(4))//4
                              for m in (mul(regular(tuple(map(int,a))),regular(tuple(map(int,b))))
                                        for a,b in zip(X,Y))]
                             for X,Y in zip(x,y)])
        def cpu_engine(a,b):
            return np.array([ck.cpu_multiply(u,v) for u,v in zip(a.reshape(-1,4),b.reshape(-1,4))]
                            ).reshape(a.shape)
        def complex_cpu_engine(a,b):
            return (cpu_engine(a.real,b.real)-cpu_engine(a.imag,b.imag)
                    +1j*(cpu_engine(a.real,b.imag)+cpu_engine(a.imag,b.real)))
        masked, timing = encoded_products(x,y,np,cpu_engine,False)
        complex_result, complex_time = encoded_products(x,y,np,complex_cpu_engine,True)
        np.testing.assert_allclose(complex_result,masked,rtol=0,atol=0.02)
        np.testing.assert_array_equal(masked[...,0],expected)

        B = ((1,0,0,0,0),(0,1,0,0,0))
        P = ((0,0,1,0,0),(0,0,0,1,0))
        self.assertEqual(len(set(flat(orth_operator(v)) for v in (*B,*P))),4)
        Y = action(transvection((1,0,1,0)))
        self.assertEqual(tuple(pair(b,mv(Y,p)) for b in B for p in P),
                         tuple(trace(mul(orth_operator(b),orth_operator(mv(Y,p))))/4
                               for b in B for p in P))
        print("cross traces", expected.tolist(), "intermediate bound",bound,
              "CPU masked/complex pack-product-decode seconds",timing,complex_time)
        if count := int(os.environ.get("CAYLEY_QM_GPU_REPEATS","0")):
            import cupy as cp

            for complex_path in (False,True):
                start = perf_counter()
                X,Y = cp.asarray(np.tile(x,(count,1,1))),cp.asarray(np.tile(y,(count,1,1)))
                cp.cuda.get_current_stream().synchronize()
                transfer = perf_counter()-start
                result, device_timing = encoded_products(X,Y,cp,ck.multiply,complex_path,True)
                np.testing.assert_allclose(cp.asnumpy(result[...,0]),np.tile(expected,(count,1)),
                                           rtol=0,atol=0.01)
                print("GPU complex",complex_path,"input transfer",transfer,"stages",device_timing)
            matrices_x = cp.asarray([regular(tuple(map(int,v))) for v in x.reshape(-1,4)])
            matrices_y = cp.asarray([regular(tuple(map(int,v))) for v in y.reshape(-1,4)])
            matrices_x = cp.tile(matrices_x.astype(cp.float64),(count,1,1))
            matrices_y = cp.tile(matrices_y.astype(cp.float64),(count,1,1))
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            baseline = cp.trace(matrices_x @ matrices_y,axis1=-2,axis2=-1)/4
            cp.cuda.get_current_stream().synchronize()
            print("GPU batched matrix multiply/trace",perf_counter()-start)
            np.testing.assert_array_equal(cp.asnumpy(baseline),np.tile(expected.ravel(),count))
