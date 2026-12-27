"""Experimental TabICL internal adapters; no cache; fold-local fitting."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabicl_representation_modules import install

class TabICLInternalAdapter(ClassifierMixin, BaseEstimator):
    def __init__(self, mode='adapter', device='auto', model_path=None, epochs=25, lr=0.001, bottleneck=16, seed=42):
        self.mode=mode; self.device=device; self.model_path=model_path
        self.epochs=epochs; self.lr=lr; self.bottleneck=bottleneck; self.seed=seed
    def _build(self):
        import torch
        from tabicl import TabICLClassifier
        backend=TabICLClassifier(device=None if self.device=='auto' else self.device,model_path=self.model_path,kv_cache=False,checkpoint_version='tabicl-classifier-v2-20260212.ckpt')
        backend._load_model()
        device=('cuda' if torch.cuda.is_available() else 'cpu') if self.device=='auto' else self.device
        model=backend.model_.to(device)
        dim=backend.model_config_['embed_dim']*backend.model_config_['row_num_cls']
        self._hook=install(model,dim,self.bottleneck,self.mode)
        if hasattr(self,'adapter_state_'):
            state={k:torch.as_tensor(v,device=device) for k,v in self.adapter_state_.items()}
            model.experimental_representation_adapter.load_state_dict(state)
        model.eval(); self._model=model; self._device=device
    def fit(self,X,y):
        import torch
        from sklearn.model_selection import train_test_split
        X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=int)
        if set(np.unique(y))!={0,1}: raise ValueError('训练折需要两类')
        self.mask_=~np.isnan(X).all(axis=0)
        if not self.mask_.any(): raise ValueError('全部输入为空')
        self.imputer_=SimpleImputer(strategy='median'); z=self.imputer_.fit_transform(X[:,self.mask_])
        self.scaler_=StandardScaler().fit(z); z=np.clip(self.scaler_.transform(z),-10,10).astype('float32')
        self.context_=z; self.labels_=y.copy(); self.classes_=np.array([0,1]); self.n_features_in_=X.shape[1]
        if hasattr(self,'adapter_state_'): del self.adapter_state_
        torch.manual_seed(self.seed); self._build()
        if self.mode == 'identity':
            self._model.eval()
            self.adapter_state_={}
            self.training_diagnostics_=dict(训练样本数=len(y),训练失败数=int((y==0).sum()),
                更新步数=0,收到非零梯度=False,冻结主干=True,模式='恒等对照，不训练Adapter')
            return self
        optimizer=torch.optim.AdamW(self._model.experimental_representation_adapter.parameters(),lr=self.lr,weight_decay=0.01)
        rng=np.random.default_rng(self.seed)
        self._model.train()  # training path, not no-grad inference
        updates=0; connected=False
        for epoch in range(self.epochs):
            seed=int(rng.integers(0,2**31-1))
            try: ctx,q=train_test_split(np.arange(len(y)),test_size=0.25,random_state=seed,stratify=y)
            except ValueError: ctx,q=train_test_split(np.arange(len(y)),test_size=0.25,random_state=seed)
            if len(np.unique(y[ctx]))<2: continue
            xx=torch.as_tensor(z[np.r_[ctx,q]][None],device=self._device)
            yy=torch.as_tensor(y[ctx][None],device=self._device)
            target=torch.as_tensor(y[q],dtype=torch.long,device=self._device)
            optimizer.zero_grad(set_to_none=True)
            logits=self._model._train_forward(xx,yy)[0,:,:2]
            counts=np.bincount(y[ctx],minlength=2); weights=torch.as_tensor(len(ctx)/(2*counts),dtype=logits.dtype,device=self._device)
            loss=torch.nn.functional.cross_entropy(logits,target,weight=weights)
            if not torch.isfinite(loss): raise RuntimeError('Adapter训练损失非有限值')
            if not loss.requires_grad: raise RuntimeError('损失未连接梯度，请核对 TabICL 版本和训练模式')
            loss.backward()
            params=list(self._model.experimental_representation_adapter.parameters())
            if any(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad).item()>0 for p in params):
                connected=True
            torch.nn.utils.clip_grad_norm_(params,1.0); optimizer.step(); updates+=1
        if not updates: raise RuntimeError('训练折无法构造含两类的上下文，Adapter 未更新')
        if not self._model.experimental_representation_adapter.forward_calls:
            raise RuntimeError('Adapter钩子没有执行，请检查TabICL内部接口和版本')
        if not connected:
            raise RuntimeError('Adapter没有收到非零有限梯度，请检查TabICL内部接口和训练数据')
        self.training_diagnostics_=dict(训练样本数=len(y),训练失败数=int((y==0).sum()),更新步数=updates,
            hook调用次数=self._model.experimental_representation_adapter.forward_calls,收到非零梯度=connected,
            冻结主干=all(not p.requires_grad for n,p in self._model.named_parameters() if not n.startswith('experimental_representation_adapter.')))
        self._model.eval()
        self.adapter_state_={k:v.detach().cpu().numpy().copy() for k,v in self._model.experimental_representation_adapter.state_dict().items()}
        return self
    def predict_proba(self,X):
        import torch
        if not hasattr(self,'_model'): self._build()
        X=np.asarray(X,dtype=float); z=np.clip(self.scaler_.transform(self.imputer_.transform(X[:,self.mask_])),-10,10).astype('float32')
        xx=torch.as_tensor(np.concatenate([self.context_,z])[None],device=self._device)
        yy=torch.as_tensor(self.labels_[None],device=self._device)
        with torch.no_grad():
            logits=self._model._train_forward(xx,yy)[0,:,:2]
            return torch.softmax(logits.float(),dim=-1).cpu().numpy()
    def predict(self,X): return (self.predict_proba(X)[:,1]>=0.5).astype(int)
    def release_backend(self):
        hook=getattr(self,'_hook',None)
        if hook is not None: hook.remove()
        self.__dict__.pop('_hook',None)
        self.__dict__.pop('_model',None)
    def __getstate__(self):
        d=self.__dict__.copy(); d.pop('_model',None); d.pop('_hook',None); return d
