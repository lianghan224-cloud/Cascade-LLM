"""Isolated production-sized indexer budget against actual CPU QSA, not 2K-model E2E."""
import math
import unittest
import torch
from layer_streaming.qwen4_text_cpu import _qsa


class QSABoundaryTest(unittest.TestCase):
    def test_real_qsa_uses_all_tails_and_excludes_exactly_group_17_at_2052(self):
        g, limit, excluded = 4, 512, 17
        c = dict(head_dim=2, num_attention_heads=1, num_key_value_heads=1, indexer_head_dim=2,
                 indexer_n_heads=1, indexer_compress_ratio=g, indexer_budget=g*limit,
                 rms_norm_eps=1.e-6, rope_parameters=dict(rope_type="default", rope_theta=10000))
        w = {"q_proj.weight":torch.zeros(4,2), "k_proj.weight":torch.zeros(2,2),
             "v_proj.weight":torch.tensor([[0.,0.],[1024.,0.]]), "o_proj.weight":torch.eye(2),
             "q_norm.weight":torch.ones(2), "k_norm.weight":torch.ones(2),
             "indexer.index_qk_proj.weight":torch.tensor([[1.,0.],[0.,0.],[-1.,0.],[0.,0.]]),
             "indexer.q_layernorm.weight":torch.ones(2),"indexer.k_layernorm.weight":torch.ones(2)}
        x=torch.tensor([[[1.,0.]]])
        for length in (3,4,5,15,16,17,31,32,33,*range(2047,2054)):
            with self.subTest(length=length):
                old=length-1
                # Force exactly one distinguishably low candidate. The real current
                # query rotates to angle old; the current group's key, if newly
                # pooled, rotates -e0 at angle old-3, hence its score is positive.
                direction=torch.tensor([math.cos(old),math.sin(old)])
                scores=torch.arange(old//g,dtype=torch.float32)*.001+4
                if len(scores)>excluded:
                    scores[excluded]=.01
                keys=(scores[:,None]*direction).unsqueeze(0)
                tail=torch.zeros(1,old%g,2)
                tail[...,0]=-1.
                v=torch.zeros(1,old,1,2)
                v[...,1]=0.
                v[:,g*excluded:g*(excluded+1),:,0]=4096.
                y,(knew,vnew,compressed,new_tail)=_qsa(
                    x,w.__getitem__,c,(torch.zeros_like(v),v,keys,tail),old)
                # Analytic oracle: attention logits are all zero, output gate is 1/2.
                # First output detects wrongly included group; second detects lost last token.
                keep=list(range(length))
                if length//g>limit:
                    del keep[g*excluded:g*(excluded+1)]
                vv=torch.cat((v,torch.tensor([[[[0.,1024.]]]])),dim=1)
                expected=vv[:,keep,0].mean(1)*.5
                torch.testing.assert_close(y[:,0],expected,rtol=2.e-5,atol=2.e-6)
                self.assertEqual(compressed.shape,(1,length//g,2))
                self.assertEqual(new_tail.shape,(1,length%g,2))
                self.assertEqual(knew.size(1),length)
                torch.testing.assert_close(vnew,vv)
                if length>=2052:
                    self.assertGreater(abs((vv[...,0].mean()*.5).item()-expected[0,0].item()),3)
