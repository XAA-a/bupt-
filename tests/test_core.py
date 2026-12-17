"""Independent autograd, finite differences, reductions, and local geometry."""
import json
import unittest
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit, logsumexp
from src.core import *

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path("results").mkdir(parents=True, exist_ok=True)

    def test_gradients(self):
        torch.set_default_dtype(torch.float64)
        rng=np.random.default_rng(322)
        errors=[]
        for kind in ['independent','coupled','low']:
            f=features(kind); ref=reference(REWARDS['graded'],.8)
            counts=sample_counts(REWARDS['graded'],'full',.2,1)
            weights=counts[WIN,LOSE][None].astype(float)/counts.sum()
            theta=rng.normal(size=(1,f.shape[1]))*.3
            for lam,shift,beta in [(0.,1.,1.),(.1,1.,.5),(0.,.95,2.)]:
                value,g=objective_grad(theta,f,ref,weights,beta,lam,shift)
                t=torch.tensor(theta,requires_grad=True)
                lp=torch.log_softmax(t @ torch.tensor(f.T)+torch.tensor(np.log(ref)),dim=1)
                q=lp-torch.tensor(np.log(ref))
                zz=beta*(q[:,WIN]-shift*q[:,LOSE])
                per=-torch.nn.functional.logsigmoid(zz)-lam*lp[:,WIN]
                loss=(per*torch.tensor(weights)).sum()
                loss.backward()
                autograd_error=float(np.max(np.abs(t.grad.numpy()-g)))
                fd=np.zeros_like(theta)
                for k in range(theta.shape[1]):
                    delta=np.zeros_like(theta); delta[0,k]=1e-6
                    fd[0,k]=(objective_grad(theta+delta,f,ref,weights,beta,lam,shift)[0][0]-objective_grad(theta-delta,f,ref,weights,beta,lam,shift)[0][0])/2e-6
                finite_error=float(np.max(np.abs(fd-g)))
                self.assertLess(autograd_error,1e-12)
                self.assertLess(finite_error,5e-9)
                self.assertAlmostEqual(value[0],loss.item(),places=12)
                errors.append(dict(feature=kind,lam=lam,shift=shift,beta=beta,autograd_error=autograd_error,finite_difference_error=finite_error))
        Path('results/gradient_checks.json').write_text(json.dumps(errors,indent=2))

    def test_count_aggregation(self):
        f=features(); ref=reference(REWARDS['graded']); theta=np.array([[.2,-.3,.1,0.,.1,-.1]])
        counts=sample_counts(REWARDS['graded'],'full',.1,0)
        weights=counts[WIN,LOSE][None]/counts.sum()
        for lam,s in [(0,1),(.1,1),(0,.95)]:
            val,g=objective_grad(theta,f,ref,weights,1,lam,s)
            w,l=np.where(counts)
            ww=np.repeat(w,counts[w,l]); ll=np.repeat(l,counts[w,l])
            t=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
            lp=torch.log_softmax(t@torch.tensor(f.T)+torch.tensor(np.log(ref)),dim=1)
            q=lp-torch.tensor(np.log(ref))
            loss=(-torch.nn.functional.logsigmoid(q[:,ww]-s*q[:,ll])-lam*lp[:,ww]).mean()
            loss.backward()
            np.testing.assert_allclose(g,t.grad.numpy(),atol=1e-12)
            self.assertAlmostEqual(val[0],loss.item(),places=12)

    def test_reductions_and_identities(self):
        f=features(); ref=reference(REWARDS['graded']); counts=sample_counts(REWARDS['graded'],'single',0,0)
        # Independent DPO recurrence omits anchor and shift code paths entirely.
        theta=np.zeros((1,f.shape[1])); weights=counts[WIN,LOSE][None]/counts.sum()
        for step in range(80):
            z=theta @ (f[WIN]-f[LOSE]).T
            grad=-(weights*expit(-z)) @ (f[WIN]-f[LOSE])
            theta-=.01*grad
        expected=policy(theta,f,ref)[1]
        for opts in [dict(lam=0.,shift=1.),dict(lam=0.),dict(shift=1.)]:
            actual=train(f,ref,counts,steps=80,**opts)[1][:,-1]
            np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
        for r in REWARDS.values():
            for beta in [.5,1.,2.]:
                ref=reference(r,.8)
                p=np.exp(np.log(ref)+r/beta-logsumexp(np.log(ref)+r/beta))
                m=metrics(p,r,ref,beta)
                self.assertAlmostEqual(m['ideal_gap'],0.,places=12)
                if set(r)=={0.,2.}: self.assertAlmostEqual(m['reward'],2*m['good_mass'],places=12)

    def test_first_order(self):
        rows=[]
        for kind in ['independent','coupled','low']:
            f=features(kind); ref=np.full(6,1/6); theta=np.zeros((1,f.shape[1]))
            counts=sample_counts(REWARDS['graded'],'single',0,0,deterministic=True)
            weights=counts[WIN,LOSE][None]/counts.sum()
            _,g=objective_grad(theta,f,ref,weights)
            h=f[0]-ref@f
            pred=float(-h@g[0]); denom=float(h@h)
            threshold=max(0.,-pred/denom) if denom>0 else None
            for lr in [1e-2,1e-3,1e-4,1e-5]:
                lp0,_=policy(theta,f,ref); lp1,_=policy(theta-lr*g,f,ref)
                delta=float(lp1[0,0]-lp0[0,0]); remainder=abs(delta-lr*pred)
                self.assertLess(remainder,10*lr*lr)
                self.assertEqual(np.sign(delta),np.sign(pred))
                rows.append(dict(feature=kind,lr=lr,predicted_derivative=pred,actual_delta=delta,remainder=remainder,remainder_over_lr2=remainder/lr**2,lambda_threshold=threshold))
            if threshold:
                _,ga=objective_grad(theta,f,ref,weights,lam=threshold*1.01)
                self.assertGreater(-h@ga[0],0)
        Path('results/first_order_checks.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__': unittest.main()
