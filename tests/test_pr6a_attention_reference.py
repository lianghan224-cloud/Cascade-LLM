"""Pure NumPy audit: independent CPU numerical and structural gates."""
import math
import unittest
import numpy as np
from tools.pr6a_attention_reference import paged_reference,close_stats


class AttentionEvidence(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(104)
        self.q=rng.normal(size=(4,3,4)).astype("float32")
        self.k=rng.normal(size=(3,2,2,4)).astype("float32")
        self.v=rng.normal(size=self.k.shape).astype("float32")
        self.k[0,:,1]=np.nan
        self.v[0,:,1]=np.inf
        self.meta=dict(positions=[17,18,19],logical_positions=[17,18,19],
                       pages=[2,0],valid_tokens=[2,1],scale=.5,precision="fp64",origin=17)

    def run_ref(self,**override):
        return paged_reference(self.q,self.k,self.v,**dict(self.meta,**override))

    def test_nonzero_gqa_paged_against_scalar_oracle(self):
        out=self.run_ref()
        for h in range(4):
            for row in range(3):
                slots=[(2,0),(2,1),(0,0)][:row+1]
                scores=[math.fsum(float(a)*float(b) for a,b in
                                  zip(self.q[h,row],self.k[p,h//2,s]))*.5 for p,s in slots]
                exps=[math.exp(i-max(scores)) for i in scores]
                want=[math.fsum(e*float(self.v[p,h//2,s,j]) for e,(p,s) in zip(exps,slots))
                      /math.fsum(exps) for j in range(4)]
                np.testing.assert_allclose(out[h,row],want,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(self.run_ref(precision="fp32"),out,rtol=1e-6,atol=1e-6)

    def test_append_then_decode_and_no_future_leakage(self):
        whole=self.run_ref()
        for width in (1,2):
            kw=dict(self.meta,positions=[16+width],logical_positions=self.meta["positions"][:width],
                    pages=[2],valid_tokens=[width])
            one=paged_reference(self.q[:,width-1:width],self.k,self.v,**kw)
            np.testing.assert_array_equal(whole[:,width-1],one[:,0])
        single=paged_reference(self.q[:,-1:],self.k,self.v,**dict(self.meta,positions=[19]))
        np.testing.assert_array_equal(whole[:,-1],single[:,0])

    def test_wrong_k_group_detected_even_when_values_and_shapes_unchanged(self):
        ref=self.run_ref()
        obs=paged_reference(self.q,self.k[:,::-1],self.v,**self.meta)
        self.assertGreater(close_stats(obs,ref)["outside_frozen_element_gate"],0)

    def test_wrong_page_order_and_nonfinite_valid_slot_fail(self):
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            self.run_ref(pages=[0,2])
        self.k[2,0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            self.run_ref()

    def test_bad_indices_tail_positions_mask_and_geometry(self):
        for opt in (dict(pages=[2,2]),dict(pages=[2,3]),dict(pages=[True,False]),
                    dict(valid_tokens=[1,2]),dict(valid_tokens=[2,0]),dict(valid_tokens=[2,3]),
                    dict(positions=[17,19,20]),dict(logical_positions=[17,19,20]),
                    dict(scale=float("nan")),dict(precision="bf16")):
            with self.subTest(opt=opt),self.assertRaises(ValueError):
                self.run_ref(**opt)
        with self.assertRaisesRegex(ValueError,"GQA"):
            paged_reference(self.q[:3],self.k,self.v,**self.meta)
