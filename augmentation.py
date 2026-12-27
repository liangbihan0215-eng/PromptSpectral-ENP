"""Fold-local minority augmentation. All labels of virtual samples are hypotheses."""
import hashlib
import inspect
import math
import warnings
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

PAIRS = [
    ('原始__pH下限', '原始__pH上限', 'pH'),
    ('原始__镀浴温度下限_C', '原始__镀浴温度上限_C', '温度_C'),
    ('原始__镀覆时间下限_min', '原始__镀覆时间上限_min', '镀覆时间_min'),
]

def seed_for(seed, method, train_ids):
    key = (str(seed)+'|'+method+'|'+','.join(map(str,sorted(train_ids)))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')

def select_fields(X, y, min_complete=5):
    """Point-valued pairs only. Fit ranges and intersection on failure training rows."""
    fail = X.iloc[np.flatnonzero(np.asarray(y) == 0)]
    fields=[]
    for lo,hi,name in PAIRS:
        if lo not in fail or hi not in fail: continue
        a=pd.to_numeric(fail[lo],errors='coerce').to_numpy(float)
        b=pd.to_numeric(fail[hi],errors='coerce').to_numpy(float)
        good=np.isfinite(a)&np.isfinite(b)&np.isclose(a,b,atol=1e-9,rtol=0)
        if good.sum() >= min_complete and np.ptp(a[good]) > 1e-10:
            fields.append((lo,hi,name,good))
    # Prefer the largest shared complete-case pool rather than borrowing test data.
    while fields:
        joint=np.logical_and.reduce([f[3] for f in fields])
        variable=[f for f in fields if np.ptp(fail.loc[joint,f[0]].to_numpy(float))>1e-10] if joint.sum()>=min_complete else fields
        if len(variable)<len(fields):
            fields=variable; continue
        if joint.sum()>=min_complete:
            return fail,fields,joint
        choices=[]
        for j in range(len(fields)):
            remaining=[f[3] for i,f in enumerate(fields) if i!=j]
            n=int(np.logical_and.reduce(remaining).sum()) if remaining else 0
            choices.append(n)
        del fields[int(np.argmax(choices))]
    return fail,[],np.zeros(len(fail),dtype=bool)

def _copula_sample(data, count, rng):
    """Gaussian copula with rank-based empirical marginals and shrinkage."""
    values=np.asarray(data,float); n,d=values.shape
    z=np.column_stack([ndtri((rankdata(values[:,j],method='average')-.5)/n) for j in range(d)])
    if d==1: corr=np.ones((1,1))
    else:
        corr=np.corrcoef(z,rowvar=False)
        if not np.isfinite(corr).all(): raise ValueError('Gaussian Copula秩相关矩阵无效')
        corr=.85*corr+.15*np.eye(d)
        eig,vec=np.linalg.eigh(corr)
        corr=(vec*np.clip(eig,1e-6,None))@vec.T
        diagonal=np.sqrt(np.diag(corr));corr=corr/np.outer(diagonal,diagonal)
    u=ndtr(rng.multivariate_normal(np.zeros(d),corr,size=count))
    # Empirical inverse CDF, interpolation confined to observed training range.
    q=(np.arange(n)+.5)/n
    return np.column_stack([np.interp(u[:,j],q,np.sort(values[:,j])) for j in range(d)])

def _mtd_sample(data, count, rng):
    """Conservative MTD triangular diffusion; bounds capped to observed range + 10%."""
    z=np.asarray(data,float); result=np.empty((count,z.shape[1])); tiny=1e-12
    for j in range(z.shape[1]):
        a=z[:,j]; low=float(a.min()); high=float(a.max()); center=(low+high)/2
        spread=high-low
        if spread<tiny:
            result[:,j]=low; continue
        nl=max(1,int(np.sum(a<=center)));nu=max(1,int(np.sum(a>center)))
        variance=float(np.var(a,ddof=1)); k=-2*np.log(1e-20)
        lcalc=center - (nl/(nl+nu))*np.sqrt(k*variance/nl)
        ucalc=center + (nu/(nl+nu))*np.sqrt(k*variance/nu)
        # Diffusion-style MTD bounds, then conservative cap based on training data.
        left=max(min(low,lcalc),low-.10*spread)
        right=min(max(high,ucalc),high+.10*spread)
        result[:,j]=rng.triangular(left,center,right,size=count)
    return result

def _ctgan_constrained_candidates(gan, values, n, rng, max_batches=20):
    """Use valid raw CTGAN rows; if too few, calibrate ranks to train marginals.

    Only `values` from this fit's training fold define the empirical ranges and
    marginals. The fallback is a post-processing transformation of GAN samples,
    not additional observations or a guarantee of a chemically valid recipe.
    """
    values=np.asarray(values,float)
    if values.ndim!=2 or values.shape[0]<2 or not np.isfinite(values).all():
        raise ValueError('CTGAN训练数据必须是至少两行的有限数值矩阵')
    lo=values.min(axis=0);hi=values.max(axis=0)
    finite_batches=[];sampled=0;finite_count=0;valid_count=0;attempts=0
    for attempt in range(max_batches):
        raw=np.asarray(gan.sample(max(20,n*8)).to_numpy(),dtype=float)
        if raw.ndim!=2 or raw.shape[1]!=values.shape[1]:
            raise RuntimeError('CTGAN生成数据的维度与训练数据不一致。')
        attempts=attempt+1;sampled+=len(raw)
        raw=raw[np.isfinite(raw).all(axis=1)]
        if len(raw):
            finite_batches.append(raw);finite_count+=len(raw)
            valid_count+=int(((raw>=lo)&(raw<=hi)).all(axis=1).sum())
        if valid_count>=n:break
    if finite_count<n:
        raise RuntimeError(f'CTGAN有限候选不足：{finite_count}/{n}；请检查CTGAN训练和数据，无法安全继续。')
    raw=np.concatenate(finite_batches,axis=0)
    inside=((raw>=lo)&(raw<=hi)).all(axis=1)
    if valid_count>=n:
        chosen=np.flatnonzero(inside)[:n]
        generated=raw[chosen].copy(); mode='原始范围筛选';mapped_count=0
    else:
        # Rank calibration uses a single finite CTGAN candidate pool. Monotone
        # per-column mapping retains candidate rank order but replaces marginal
        # distributions with the current training fold's empirical marginals.
        spans=np.ptp(raw,axis=0)
        tol=np.finfo(float).eps * np.maximum(1.,np.maximum(np.abs(lo),np.abs(hi))) * 32
        if np.any(spans<=tol):
            bad=np.flatnonzero(spans<=tol).tolist()
            raise RuntimeError(f'CTGAN输出缺乏数值变化，疑似模式坍塌，无法进行分位数校正（字段索引{bad}）。')
        rank_q=np.column_stack([(rankdata(raw[:,j],method='average')-.5)/len(raw)
                                for j in range(raw.shape[1])])
        train_q=(np.arange(len(values))+.5)/len(values)
        mapped=np.column_stack([np.interp(rank_q[:,j],train_q,np.sort(values[:,j]))
                                for j in range(values.shape[1])])
        chosen=rng.choice(len(raw),size=n,replace=False)
        generated=mapped[chosen];mode='训练折经验分位数映射';mapped_count=n
        warnings.warn(
            f'CTGAN原始范围内候选仅{valid_count}/{n}；已对CTGAN输出做训练折经验分位数映射。'
            '请查看增强训练日志，比较时注明该后处理。',RuntimeWarning)
    chosen_raw=raw[chosen]
    info={'CTGAN候选抽样次数':attempts,'CTGAN原始候选数':sampled,
          'CTGAN有限候选数':finite_count,'CTGAN原始范围内候选数':valid_count,
          'CTGAN原始范围内比例':float(valid_count/finite_count),
          'CTGAN处理方式':mode,'CTGAN分位映射条数':mapped_count}
    return generated,chosen_raw,inside[chosen],info

def augment(X,y,method,seed,ratio=.25,ctgan_epochs=100,device='cpu',*,wgan_steps=150):
    if method=='none':
        return X.reset_index(drop=True),np.asarray(y).copy(),[],{'方法':method,'实际生成数':0,'状态':'无增强'}
    if method=='random25':
        y=np.asarray(y,dtype=int)
        failed=X.iloc[np.flatnonzero(y==0)]
        if not len(failed):
            raise ValueError('随机过采样要求训练折存在未镀上记录')
        count=int(math.ceil(.25*len(failed)))
        indices=np.random.default_rng(seed).integers(len(failed),size=count)
        copies=failed.iloc[indices]
        audit=[{'方法':method,'合成序号':i,'供体记录ID':str(record_id),
                '类别假设':'原记录标签0，随机复制'} for i,record_id in enumerate(copies.index,1)]
        info={'方法':method,'训练失败数':len(failed),'目标生成数':count,'实际生成数':count,
              '随机种子':int(seed),'状态':'完成；按失败记录数25%随机复制'}
        return pd.concat([X,copies],ignore_index=True),np.r_[y,np.zeros(count,dtype=int)],audit,info
    if method not in {'ctgan','copula','mtd','wgan25','wgan50'}:
        raise ValueError('未知增强方法: '+method)
    ratio={'wgan25':.25,'wgan50':.50}.get(method,ratio)
    y=np.asarray(y,dtype=int); fail,fields,common=select_fields(X,y)
    n=int(math.ceil((y==0).sum()*ratio))
    if n<=0: raise ValueError('增强比例应大于0')
    if not fields: raise RuntimeError(f'{method} 无足够完整的失败样本/变量，停止而不是冒充增强结果。')
    names=[f[0] for f in fields]
    pool=fail.iloc[np.flatnonzero(common)]
    values=pool[names].to_numpy(float)
    rng=np.random.default_rng(seed)
    ctgan_raw=None;ctgan_in_range=None;ctgan_info={}
    if method=='copula': generated=_copula_sample(values,n,rng)
    elif method=='mtd': generated=_mtd_sample(values,n,rng)
    elif method in {'wgan25','wgan50'}:
        from wgan_legacy import generate_wgan
        generated=generate_wgan(values,n,seed,steps=wgan_steps,device=device)
    else:
        try:
            import torch
            from ctgan import CTGAN
        except ImportError as exc: raise RuntimeError('CTGAN需要安装 torch 和 ctgan。') from exc
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CTGAN要求CUDA但当前不可用')
        devices=[torch.cuda.current_device()] if device=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if device=='cuda': torch.cuda.manual_seed_all(seed)
            device_option = 'enable_gpu' if 'enable_gpu' in inspect.signature(CTGAN).parameters else 'cuda'
            gan = CTGAN(epochs=ctgan_epochs, batch_size=20, pac=10, verbose=False,
                        **{device_option: device == 'cuda'})
            if hasattr(gan,'set_random_state'): gan.set_random_state(seed)
            gan.fit(pd.DataFrame(values,columns=names),discrete_columns=[])
            generated,ctgan_raw,ctgan_in_range,ctgan_info=_ctgan_constrained_candidates(
                gan,values,n,rng)
    if not np.isfinite(generated).all(): raise ValueError('增强结果含非有限值')
    # Physical lower limits; range in pH is empirical, not hard-coded to 0-14.
    for j,(_,_,name,_) in enumerate(fields):
        if name=='温度_C': generated[:,j]=np.maximum(generated[:,j],-273.15)
        if name=='镀覆时间_min': generated[:,j]=np.maximum(generated[:,j],0.)
    scale=np.ptp(values,axis=0);scale=np.where(scale>1e-9,scale,1.)
    dist=((generated[:,None,:]-values[None,:,:])/scale)**2
    donor=np.argmin(dist.sum(axis=2),axis=1)
    synth=pool.iloc[donor].copy().reset_index(drop=True)
    audit=[]
    for i in range(n):
        rec={'方法':method,'合成序号':i+1,'供体记录ID':str(pool.index[donor[i]]),'类别假设':'未镀上(假设)',
             '生成字段':','.join(f[2] for f in fields)}
        for j,(lo,hi,name,_) in enumerate(fields):
            synth.loc[i,lo]=generated[i,j];synth.loc[i,hi]=generated[i,j]
            rec[name]=float(generated[i,j])
            if ctgan_raw is not None:rec['CTGAN原始_'+name]=float(ctgan_raw[i,j])
        if ctgan_raw is not None:
            rec['CTGAN处理方式']=ctgan_info['CTGAN处理方式']
            rec['CTGAN原始是否在训练范围']=int(ctgan_in_range[i])
        audit.append(rec)
    info={'方法':method,'训练失败数':int((y==0).sum()),'共同完整失败数':len(pool),'生成字段':','.join(f[2] for f in fields),
          '目标生成数':n,'实际生成数':n,'随机种子':int(seed),'状态':'完成'}
    info.update(ctgan_info)
    return pd.concat([X.reset_index(drop=True),synth],ignore_index=True),np.r_[y,np.zeros(n,dtype=int)],audit,info
