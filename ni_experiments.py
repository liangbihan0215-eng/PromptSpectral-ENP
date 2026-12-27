"""PI chemical nickel: grouped nested validation with synthetic-data ablations."""
import os
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from pathlib import Path
from datetime import datetime
import argparse, gc, hashlib, importlib.util, json, sys, warnings
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut
import ni_predict_fusion_adapter_gate as base
from process_ablation_features import process_features
from augmentation import augment, seed_for, select_fields
from fold_preprocessing import FoldPreprocessor, outer_fold_diagnostics
from source_balance import source_balanced_scores, source_feature_audit

HERE=Path(__file__).resolve().parent
TARGET=base.TARGET
# weights are (component, weight); fixed before evaluation, no outer-fold tuning.
SPECS={
 'Logistic45_TabICL55':('none',{'logistic':.45,'tabicl':.55}),
 'SVC25_TabICL75':('none',{'svc':.25,'tabicl':.75}),
 'SVC50_TabICL50':('none',{'svc':.50,'tabicl':.50}),
 'TabICLv2':('none',{'tabicl':1.}),
 'TabICLv2_SourceBalanced':('none',{'tabicl_balanced':1.}),
 'SVC_RBF':('none',{'svc':1.}),
 'Logistic_C0p1':('none',{'logistic':1.}),
 'CatBoost':('none',{'catboost':1.}),
 'SVC20_TabICL60_CatBoost20':('none',{'svc':.20,'tabicl':.60,'catboost':.20}),
 'CTGAN_SVC20_TabICL60_CatBoost20':('ctgan',{'svc':.20,'tabicl':.60,'catboost':.20}),
 'GaussianCopula_SVC20_TabICL60_CatBoost20':('copula',{'svc':.20,'tabicl':.60,'catboost':.20}),
 'MTD_SVC20_TabICL60_CatBoost20':('mtd',{'svc':.20,'tabicl':.60,'catboost':.20}),
 'TabICLv2_InternalAdapter':('none',{'adapter':1.}),
 'SmallProcessMLP':('none',{'small_mlp':1.}),
 'SVC25_TabICL75_Base70_SmallMLP30':('none',{'svc':.175,'tabicl':.525,'small_mlp':.30}),
 'SVC25_TabICL75_Base85_SmallResidual15':('none',{'svc':.2125,'tabicl':.6375,'small_residual':.15}),
 'TabICLv2_InternalAdapterGate':('none',{'adapter_gate':1.}),
 'Logistic45_TabICL55_AdapterGate10':('none',{'logistic':.405,'tabicl':.495,'adapter_gate':.10}),
 'SVC25_TabICL75_AdapterGate10':('none',{'svc':.225,'tabicl':.675,'adapter_gate':.10}),
 'SVC25_TabICL75_Random25':('random25',{'svc':.25,'tabicl':.75}),
 'SVC25_TabICL75_WGANGP25':('wgan25',{'svc':.25,'tabicl':.75}),
 'SVC25_TabICL75_WGANGP50':('wgan50',{'svc':.25,'tabicl':.75}),
 'SVC20_Adapter60_CatBoost20':('none',{'svc':.20,'adapter':.60,'catboost':.20}),
 'RealMLP_PLR':('none',{'realmlp':1.}),
 'NODE':('none',{'node':1.}),
}
SPECS_OPTIONAL={
 'CTGAN_Adapter':('ctgan',{'adapter':1.}),
 'GaussianCopula_Adapter':('copula',{'adapter':1.}),
 'MTD_Adapter':('mtd',{'adapter':1.}),
}
CORE_MODELS=('TabICLv2','Logistic45_TabICL55','SVC25_TabICL75')
ADAPTER_MODES={'adapter':'adapter','adapter_gate':'combined'}
SMALL_NETWORKS={'small_mlp':'mlp','small_residual':'residual'}

def save(df,path): pd.DataFrame(df).to_csv(path,index=False,encoding='utf-8-sig')

def prediction_inputs(d):
    rawx=base.features(d)
    cols=[c for c in rawx if c.startswith(('原始__','工艺__','扩充__')) or c in ('路线_NiB','路线_NiP','路线_CNT')]
    x=rawx[cols].copy()
    x=pd.concat([x,process_features(d)],axis=1)
    for c in ['激光聚焦','未活化明确','有机胺表面处理_明确','基底厚度_um']:
        x['补充__'+c]=base.exact_number(base.series(d,c)).astype(float)
    substrate=base.series(d,'基底').fillna('').astype(str)
    no_derivative=substrate.str.contains('不含羧基衍生基|无羧基衍生基',regex=True)
    yes_derivative=substrate.str.contains('羧基衍生基',regex=False)&~no_derivative
    x['补充__PI含羧基衍生基']=np.where(no_derivative,0.,np.where(yes_derivative,1.,np.nan))
    # Features/IDs never include source, record id, labels, summaries, post-plating measurements or OOF scores.
    if x.columns.duplicated().any():raise ValueError('重复特征列')
    x=x.replace([np.inf,-np.inf],np.nan).astype(float)
    x.index=d['记录ID'].astype(str).to_numpy()
    return x

def read_data(path,cohort='all',exclude_ids=()):
    raw=base.read_csv(path)
    if TARGET not in raw: raise ValueError('缺少目标列 '+TARGET+'；请使用原始数据CSV。')
    if '记录ID' not in raw or raw['记录ID'].isna().any() or raw['记录ID'].astype(str).duplicated().any():
        raise ValueError('记录ID必须完整且唯一；禁止把记录ID作为输入特征。')
    raw['本次原始CSV行号']=np.arange(len(raw))+2
    d,audit=base.apply_label_policy(raw,'recommended')
    if d['分组ID'].isna().any() or d['分组ID'].astype(str).str.strip().eq('').any(): raise ValueError('存在缺失分组ID')
    if cohort=='conventional':
        route=base.series(d,'沉积体系').fillna('').astype(str)
        substrate=base.series(d,'基底').fillna('').astype(str)
        expanded=route.str.contains('激光|laser|选择性|图案',case=False,regex=True) | substrate.str.contains(r'(?:^Si[/上]|硅晶圆|PI片材)',case=False,regex=True)
        d=d.loc[~expanded].reset_index(drop=True)
    elif cohort=='previous102':
        batch=base.series(d,'扩充批次').fillna('').astype(str)
        d=d.loc[~batch.eq('2026-11-13失败样本补充')].reset_index(drop=True)
    exclude_ids={str(i).strip() for i in exclude_ids if str(i).strip()}
    if exclude_ids:
        available=set(d['记录ID'].astype(str))
        missing=exclude_ids-available
        if missing:raise ValueError('排除记录ID不在当前数据口径中: '+','.join(sorted(missing)))
        d=d.loc[~d['记录ID'].astype(str).isin(exclude_ids)].reset_index(drop=True)
    y=d[TARGET].astype(int).to_numpy(); g=d['分组ID'].astype(str).str.strip().to_numpy()
    if set(np.unique(y))!={0,1} or len(np.unique(g))<3: raise ValueError('需两类标签且至少三个来源')
    x=prediction_inputs(d)
    # Do not silently delete duplicate or contradictory inputs. Audit them for source review.
    keys=x.fillna(-9.87654321e99).astype(str).agg('|'.join,axis=1)
    duplicate=keys.duplicated(keep=False)
    temporary=pd.DataFrame({'key':keys.to_numpy(),'y':y})
    conflicts=temporary.groupby('key')['y'].transform('nunique').gt(1).to_numpy()
    check=pd.DataFrame({'记录ID':d['记录ID'].to_numpy(),'分组ID':g,'标签':y,
         '模型输入与其他行相同':duplicate.to_numpy().astype(int),'相同输入但标签不同':conflicts.astype(int)})
    counts={'原始行数':len(raw),'有效样本数':len(d),'未镀上数':int((y==0).sum()),'镀上数':int((y==1).sum()),
            '来源数':len(np.unique(g)),'同输入行数':int(duplicate.sum()),'冲突行数':int(conflicts.sum()),'特征数':len(x.columns),
            '手动排除记录ID':','.join(sorted(exclude_ids))}
    return d,x,y,g,audit,check,counts

def version_info():
    out={}
    for name in ['numpy','pandas','scipy','scikit-learn','torch','tabicl','tabpfn','catboost','ctgan','pytabkit']:
        try: out[name]=version(name)
        except PackageNotFoundError: out[name]='未安装'
    return out

def augmentation_coverage(x,y,g):
    """Precheck every outer and inner training fold using no held-out observations."""
    logo=LeaveOneGroupOut();rows=[]
    for tr,te in logo.split(x,y,g):
        for a,b in logo.split(x.iloc[tr],y[tr],g[tr]):
            ind=tr[a];pool,fields,common=select_fields(x.iloc[ind],y[ind])
            rows.append({'外层留出来源':str(g[te][0]),'内层留出来源':str(g[tr[b]][0]),
                '训练失败数':int((y[ind]==0).sum()),'生成字段':','.join(t[2] for t in fields),
                '共同完整失败数':int(common.sum()),'可增强':int(bool(fields))})
    return rows

def resolve_specs(args):
    specs=dict(SPECS)
    if args.adapter_augment:specs.update(SPECS_OPTIONAL)
    if args.models:
        names=[v.strip() for v in args.models.split(',') if v.strip()]
        unknown=set(names)-set(specs)
        if unknown:raise ValueError('未知模型: '+','.join(sorted(unknown)))
        specs={n:specs[n] for n in names}
    elif not getattr(args,'all_models',False) and not args.adapter_augment:
        specs={n:specs[n] for n in CORE_MODELS}
    if not specs:raise ValueError('未选择模型')
    return specs

def check_deps(specs, device):
    components={k for _,w in specs.values() for k in w};methods={m for m,_ in specs.values()}
    needed=set()
    if components & {'tabicl','tabicl_balanced',*ADAPTER_MODES}:needed|={'torch','tabicl'}
    if components & {'realmlp','node',*SMALL_NETWORKS} or methods & {'wgan25','wgan50'}:needed.add('torch')
    if 'realmlp' in components:needed.add('pytabkit')
    if 'catboost' in components:needed.add('catboost')
    if 'tabpfn' in components:needed|={'tabpfn','torch'}
    if 'ctgan' in methods:needed|={'ctgan','torch'}
    missing=sorted(k for k in needed if importlib.util.find_spec(k) is None)
    if missing:raise RuntimeError('缺少依赖：'+', '.join(missing)+'。请在env_tracker中按使用说明安装。')
    actual=device
    if 'torch' in needed:
        import torch
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('指定CUDA但当前PyTorch无法使用CUDA')
        if device=='auto':actual='cuda' if torch.cuda.is_available() else 'cpu'
        if actual=='cuda':
            try:
                probe=torch.ones((8,8),device='cuda');assert float((probe@probe)[0,0].item())==8.;torch.cuda.synchronize()
            except Exception as exc:raise RuntimeError('CUDA已发现，但矩阵计算未通过；请检查PyTorch与显卡驱动。') from exc
        if components & ADAPTER_MODES.keys() and version('tabicl')!='2.2.0':
            warnings.warn('内部Adapter依赖TabICL私有接口，主要面向tabicl 2.2.0；请先运行 --preflight。')
    elif device=='auto':actual='cpu'
    return actual

def one_component(name,X,y,Xtest,args):
    """Every imputer/scaler/model is fit on this training fold only."""
    if set(np.unique(y))!={0,1}:raise ValueError('当前训练折不是两类，停止运行，不伪造预测')
    preprocessor=FoldPreprocessor(getattr(args,'preprocess','legacy'))
    train=preprocessor.fit_transform(X.to_numpy(float))
    test=preprocessor.transform(Xtest.to_numpy(float))
    model=None
    try:
        if name=='logistic':
            model=LogisticRegression(C=.1,class_weight='balanced',max_iter=3000,random_state=args.seed)
            model.fit(train,y);out=model.predict_proba(test)[:,list(model.classes_).index(1)]
        elif name=='svc':
            model=SVC(C=1,kernel='rbf',class_weight='balanced',random_state=args.seed)
            model.fit(train,y);out=expit(model.decision_function(test))
        elif name=='catboost':
            from catboost import CatBoostClassifier
            model=CatBoostClassifier(iterations=args.catboost_iterations,depth=3,learning_rate=.04,
                    l2_leaf_reg=8,loss_function='Logloss',class_weights=[2.,1.],verbose=False,
                    random_seed=args.seed,thread_count=args.threads,allow_writing_files=False,task_type='CPU')
            model.fit(train,y);out=model.predict_proba(test)[:,list(model.classes_).index(1)]
        elif name=='tabicl':
            from tabicl import TabICLClassifier
            model=TabICLClassifier(checkpoint_version='tabicl-classifier-v2-20260212.ckpt',
                    model_path=args.tabicl_path,device=args.actual_device,n_estimators=args.tabicl_estimators,
                    random_state=args.seed)
            model.fit(train,y);out=model.predict_proba(test)[:,list(model.classes_).index(1)]
        elif name == 'tabpfn':
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
            version_name = {'3.5': 'V3_5', '3': 'V3', '2.5': 'V2_5'}[args.tabpfn_version]
            if not hasattr(ModelVersion, version_name):
                raise RuntimeError(f'当前 tabpfn 不支持 {args.tabpfn_version}，请更新该包')
            options = {'device': args.actual_device, 'random_state': args.seed,
                       'n_estimators': args.tabpfn_estimators, 'n_preprocessing_jobs': args.threads}
            if args.tabpfn_path is not None:
                options['model_path'] = args.tabpfn_path
            model = TabPFNClassifier.create_default_for_version(getattr(ModelVersion, version_name), **options)
            model.fit(train, y)
            out = model.predict_proba(test)[:, list(model.classes_).index(1)]
        elif name in ADAPTER_MODES:
            from tabicl_adapter_estimator import TabICLInternalAdapter
            model=TabICLInternalAdapter(mode=ADAPTER_MODES[name],device=args.actual_device,model_path=args.tabicl_path,
                    epochs=args.adapter_epochs,lr=args.adapter_lr,bottleneck=args.adapter_bottleneck,seed=args.seed)
            if name=='adapter_gate':
                # The archived combined module fitted its own preprocessor on the legacy columns.
                columns=[column for column in X if column.startswith('原始__')]
                model.fit(X[columns],y);out=model.predict_proba(Xtest[columns])[:,1]
            else:
                model.fit(train,y);out=model.predict_proba(test)[:,1]
            if not model.training_diagnostics_['收到非零梯度'] or not model.training_diagnostics_['冻结主干']:
                raise RuntimeError('Adapter梯度或冻结检查未通过')
        elif name in SMALL_NETWORKS:
            # Archived width, optimizer, and feature categories for the small networks.
            # The two process fields now use the explicit audited values from this dataset.
            columns=[column for column in X if column.startswith('原始__')]
            columns += ['消融__催化Pd_mmolL','消融__潜像时间_min']
            model=base.SmallProcessNetwork(architecture=SMALL_NETWORKS[name],width=8,
                epochs=args.small_network_epochs,lr=.001,weight_decay=.05,dropout=.15,
                device=args.actual_device,seed=args.seed,input_columns=columns)
            model.fit(X,y);out=model.predict_proba(Xtest)[:,1]
        elif name=='realmlp':
            from new_models import fit_realmlp_plr
            out=fit_realmlp_plr(train,y,test,args)
        elif name=='node':
            from new_models import fit_node
            out=fit_node(train,y,test,args)
        else:raise ValueError(name)
        out=np.asarray(out,dtype=float)
        if out.shape!=(len(Xtest),) or not np.isfinite(out).all() or ((out<0)|(out>1)).any():
            raise RuntimeError(name+'输出无效分数')
        return out
    finally:
        if model is not None and hasattr(model,'release_backend'):model.release_backend()
        del model
        gc.collect()
        if args.actual_device=='cuda':
            import torch
            torch.cuda.empty_cache()

class FoldRunner:
    def __init__(self,d,x,y,g,args,component_fn=None):
        self.d,self.x,self.y,self.g,self.args=d,x,y,g,args
        self.component_fn=component_fn or one_component
        self.pred_cache={};self.aug_cache={};self.aug_log=[];self.synthetic=[];self.balance_log=[]
    def score(self,method,component,tr,te,outer):
        tr=np.asarray(tr,int);te=np.asarray(te,int)
        if set(tr)&set(te) or set(self.g[tr])&set(self.g[te]):raise AssertionError('来源泄漏')
        key=(method,component,tuple(sorted(tr.tolist())),tuple(sorted(te.tolist())))
        if key in self.pred_cache:return self.pred_cache[key].copy()
        augkey=(method,tuple(sorted(tr.tolist())))
        if augkey not in self.aug_cache:
            seed=seed_for(self.args.seed,method,self.d.iloc[tr]['记录ID'].astype(str).tolist())
            X,y,rows,info=augment(self.x.iloc[tr],self.y[tr],method,seed,self.args.ratio,
                self.args.ctgan_epochs,self.args.actual_device,
                wgan_steps=getattr(self.args,'wgan_steps',150))
            info.update(训练来源数=len(set(self.g[tr])),训练来源=';'.join(sorted(set(self.g[tr]))),
                        训练真实记录数=len(tr),首次产生于外层折=int(outer))
            self.aug_log.append(info)
            for row in rows:row.update(随机种子=seed,首次产生于外层折=int(outer),训练来源=info['训练来源'])
            self.synthetic.extend(rows);self.aug_cache[augkey]=(X,y)
        X,y=self.aug_cache[augkey]
        if component=='tabicl_balanced':
            if method!='none' or len(X)!=len(tr) or not np.array_equal(y,self.y[tr]):
                raise ValueError('来源均衡模型仅支持原始训练数据')
            result, logs=source_balanced_scores(
                X,y,self.g[tr],self.d.iloc[tr]['记录ID'],self.x.iloc[te],
                self.args,self.component_fn,outer)
            outer_source=str(np.unique(self.g)[int(outer)-1])
            current_test_sources=','.join(sorted(set(self.g[te])))
            for entry in logs:
                entry['外层留出来源']=outer_source
                entry['本次预测来源']=current_test_sources
                entry['验证层级']='外层' if current_test_sources==outer_source else '内层'
            self.balance_log.extend(logs)
        else:
            result=self.component_fn(component,X,y,self.x.iloc[te],self.args)
        self.pred_cache[key]=np.asarray(result,float)
        return self.pred_cache[key].copy()

def threshold(y,s,success_floor=.85,*,fine=False):
    if set(np.unique(y))!={0,1} or not np.isfinite(s).all():raise ValueError('内层阈值数据无效')
    rows=[]
    thresholds = np.arange(101) / 100 if fine else np.arange(0,1.001,.05)
    for t in np.r_[thresholds,1.000001]:
        m=base.metrics(y,(s>=t).astype(int),s)
        rows.append({'阈值':float(round(t,6)),'满足成功召回约束':m['镀上召回率']>=success_floor,**m})
    feasible=[r for r in rows if r['满足成功召回约束']]
    if not feasible:raise RuntimeError('没有达到成功召回约束的阈值，请检查分数')
    best=max(feasible,key=lambda r:(r['未镀上召回率'],r['准确率'],r['宏平均F1'],-abs(r['阈值']-.5)))
    return best,rows

def accuracy_constrained_threshold(candidates, fallback, fail_floor=.60, success_floor=.85):
    """Maximize inner accuracy only among thresholds meeting both recall floors.

    If no candidate qualifies, use the original failure-priority threshold.
    The fallback is explicitly labeled as infeasible, never as passing.
    """
    feasible=[r for r in candidates if r['未镀上召回率']>=fail_floor and r['镀上召回率']>=success_floor]
    if not feasible:
        return fallback, False, 0
    best=max(feasible,key=lambda r:(r['准确率'],r['未镀上召回率'],r['镀上召回率'],r['宏平均F1'],-abs(r['阈值']-.5)))
    return best, True, len(feasible)

def fine_threshold_choices(y, scores, success_floor, accuracy_floor):
    """Select the fine-grid variants on the same inner OOF data."""
    best, candidates = threshold(y, scores, success_floor, fine=True)
    feasible = [row for row in candidates if row['满足成功召回约束'] and row['准确率'] >= accuracy_floor]
    constrained = max(feasible, key=lambda row: (
        row['未镀上召回率'], row['准确率'], row['宏平均F1'], -abs(row['阈值'] - .5),
    )) if feasible else best
    return best, constrained, len(feasible), candidates


def run(d,x,y,g,args,specs,out,component_fn=None,runner=None,linear_heads=None,head_scorer=None):
    if runner is None:
        runner=FoldRunner(d,x,y,g,args,component_fn)
    linear_heads = linear_heads or ()
    details=[];folds=[];grids=[];inner_detail=[]
    head_audit = []
    refined_folds = []
    refine = getattr(args, "refine_thresholds", False)
    logo=LeaveOneGroupOut(); outer_splits=list(logo.split(x,y,g))
    limit=args.smoke_folds if args.smoke_folds else len(outer_splits)
    for fold,(tr,te) in enumerate(outer_splits[:limit],1):
        held=str(g[te][0]); print(f'外层 {fold}/{len(outer_splits)}：留出 {held}；训练 {len(tr)} / 测试 {len(te)}',flush=True)
        inner_splits=[(tr[a],tr[b]) for a,b in logo.split(x.iloc[tr],y[tr],g[tr])]
        for a,b in inner_splits:
            if set(g[a])&set(g[b]) or set(g[te])&(set(g[a])|set(g[b])):raise AssertionError('内外层来源泄漏')
        for name,(method,weights) in specs.items():
            print('  '+name,flush=True)
            if name in linear_heads:
                inner, score, coefficients = head_scorer.score_fold(method, weights, tr, te, inner_splits, fold)
                head_audit.append({'模型': name, '外层折': fold, '外层留出来源': held, **coefficients})
            else:
                inner=np.full(len(y),np.nan)
                for inner_no,(a,b) in enumerate(inner_splits,1):
                    if inner_no==1 or inner_no%5==0 or inner_no==len(inner_splits):
                        print(f'    内层 {inner_no}/{len(inner_splits)}',flush=True)
                    inner[b]=sum(w*runner.score(method,c,a,b,fold) for c,w in weights.items())
            if not np.isfinite(inner[tr]).all():raise RuntimeError('内层OOF未覆盖全部真实训练记录')
            best,candidates=threshold(y[tr],inner[tr],args.min_success_recall)
            fail_floor=getattr(args,'min_failure_recall',.60)
            constrained,feasible,feasible_count=accuracy_constrained_threshold(
                candidates,best,fail_floor,args.min_success_recall)
            for i in tr:
                inner_detail.append({'模型':name,'外层折':fold,'外层留出来源':held,'记录ID':d.iloc[i]['记录ID'],
                    '真实标签':int(y[i]),'内层OOF成功分数':float(inner[i])})
            for v in candidates:
                grids.append({'模型':name,'外层折':fold,'外层留出来源':held,
                    **({'阈值步长': .05} if refine else {}),
                    '满足双召回约束':bool(v['未镀上召回率']>=fail_floor and v['镀上召回率']>=args.min_success_recall),**v})
            if name not in linear_heads:
                score=sum(w*runner.score(method,c,tr,te,fold) for c,w in weights.items())
            folds.append({'模型':name,'外层折':fold,'外层留出来源':held,'内层阈值':best['阈值'],
                '内层成功召回率':best['镀上召回率'],'内层未镀上召回率':best['未镀上召回率'],
                '外层训练真实条数':len(tr),'外层测试真实条数':len(te),
                '准确率优先阈值':constrained['阈值'],'双约束是否可行':feasible,'双约束可行候选数':feasible_count,
                '准确率优先内层准确率':constrained['准确率'],
                '准确率优先内层成功召回率':constrained['镀上召回率'],
                '准确率优先内层未镀上召回率':constrained['未镀上召回率'],
                '准确率优先状态':'满足双约束' if feasible else '无可行阈值，回退原失败优先方案'})
            strategy_name=f'成功召回{args.min_success_recall:.0%}_失败优先'
            accuracy_name=f'失败召回{fail_floor:.0%}_成功召回{args.min_success_recall:.0%}_准确率优先'
            strategies = [
                ('默认0.5', .5, '固定阈值'),
                (strategy_name, best['阈值'], '内层满足成功召回约束'),
                (accuracy_name, constrained['阈值'],
                 '内层满足双召回约束' if feasible else '内层双约束不可行，回退原失败优先'),
            ]
            if refine:
                accuracy_floor = args.min_accuracy
                fine_best, fine_constrained, fine_count, fine_grid = fine_threshold_choices(
                    y[tr], inner[tr], args.min_success_recall, accuracy_floor,
                )
                fine_name = strategy_name + '_步长0.01'
                fine_accuracy_name = (
                    f'准确率{accuracy_floor:.0%}_成功召回{args.min_success_recall:.0%}_失败优先_步长0.01'
                )
                fine_state = ('内层满足准确率和成功召回约束' if fine_count
                              else '内层无满足双条件的阈值，回退细网格失败优先')
                selections = (
                    (fine_name, fine_best, '内层满足成功召回约束'),
                    (fine_accuracy_name, fine_constrained, fine_state),
                )
                for selected_name, selected, state in selections:
                    strategies.append((selected_name, selected['阈值'], state))
                    refined_folds.append({
                        '模型': name, '外层折': fold, '外层留出来源': held, '阈值方案': selected_name,
                        '内层双条件可行阈值数': fine_count, '阈值选择状态': state, **selected,
                    })
                for row in fine_grid:
                    grids.append({
                        '模型': name, '外层折': fold, '外层留出来源': held, '阈值步长': .01,
                        '满足准确率及成功召回约束': (
                            row['满足成功召回约束'] and row['准确率'] >= accuracy_floor
                        ), **row,
                    })
            for strategy,t,state in strategies:
                for ix,val in zip(te,score):
                    pred=int(val>=t);actual=int(y[ix]);details.append({'模型':name,'增强方法':method,'阈值方案':strategy,
                        '外层折':fold,'记录ID':d.iloc[ix]['记录ID'],'分组ID':g[ix], '真实标签':actual,
                        '预测标签':pred,'成功分数':float(val),'所用阈值':float(t),'阈值选择状态':state,
                        '误判类型':'正确' if pred==actual else ('失败误判成功' if actual==0 else '成功误判失败')})
        # Crash-safe partial files are never presented as a completed evaluation.
        save(details,out/'逐条OOF_进行中.csv');save(folds,out/'各折阈值.csv')
        save(runner.aug_log,out/'增强训练日志.csv');save(runner.synthetic,out/'合成样本审计.csv')
        if refined_folds:
            save(refined_folds, out / '各折细网格阈值.csv')
        if runner.balance_log:save(runner.balance_log,out/'来源均衡采样日志.csv')
    partial=args.smoke_folds>0 and limit<len(outer_splits)
    q=pd.DataFrame(details)
    save(inner_detail,out/'内层OOF阈值依据.csv');save(grids,out/'内层阈值候选.csv')
    if head_audit:
        save(head_audit,out/'各折线性分类头系数.csv')
    if partial:
        print('仅完成部分外层折：这是冒烟检查，不生成总体模型对比。',flush=True)
        return False
    expected=len(y)
    if not q.groupby(['模型','阈值方案']).size().eq(expected).all():raise AssertionError('OOF样本数不完整')
    if q.duplicated(['模型','阈值方案','记录ID']).any():raise AssertionError('同一记录重复OOF预测')
    save(q,out/'逐条OOF预测.csv');save(q[q['误判类型']!='正确'],out/'全部误判记录.csv')
    summary=[];source=[];intervals=[]
    for (name,strategy),part in q.groupby(['模型','阈值方案'],sort=False):
        summary.append({'模型':name,'阈值方案':strategy,**base.metrics(part['真实标签'].to_numpy(),part['预测标签'].to_numpy(),part['成功分数'].to_numpy())})
        if args.bootstrap_repeats:
            intervals.extend({'模型':name,'阈值方案':strategy,**r} for r in base.source_bootstrap(
                part['真实标签'].to_numpy(),part['预测标签'].to_numpy(),part['成功分数'].to_numpy(),
                part['分组ID'].to_numpy(),repeats=args.bootstrap_repeats,seed=args.seed))
        for group,z in part.groupby('分组ID',sort=False):
            source.append({'模型':name,'阈值方案':strategy,'来源':group,'样本数':len(z),
                **base.metrics(z['真实标签'].to_numpy(),z['预测标签'].to_numpy(),z['成功分数'].to_numpy())})
    save(summary,out/'各模型独立嵌套验证对比.csv');save(source,out/'各来源表现.csv')
    feasibility=[]
    for name,z in pd.DataFrame(folds).groupby('模型',sort=False):
        feasible=int(z['双约束是否可行'].sum())
        feasibility.append({'模型':name,'外层总折数':len(z),'内层有可行阈值折数':feasible,
                            '无可行阈值回退折数':len(z)-feasible,
                            '说明':'约束只在内层OOF上判断，不表示外层或新来源达到目标'})
    save(feasibility,out/'双约束可行性汇总.csv')
    source_frame=pd.DataFrame(source); source_balanced=[]
    for (name,strategy),part in source_frame.groupby(['模型','阈值方案'],sort=False):
        fails=part[(part['TN']+part['FP'])>0]
        successes=part[(part['TP']+part['FN'])>0]
        source_balanced.append({'模型':name,'阈值方案':strategy,'含未镀上来源数':len(fails),
          '未镀上至少识别一条的来源数':int((fails['TN']>0).sum()),
          '按来源平均未镀上召回率':float(fails['未镀上召回率'].mean()) if len(fails) else np.nan,
          '含镀上来源数':len(successes),
          '按来源平均镀上召回率':float(successes['镀上召回率'].mean()) if len(successes) else np.nan,
          '说明':'仅对该类样本非空的来源取等权平均；单来源样本少时波动较大。'})
    save(source_balanced,out/'来源均衡汇总.csv')
    if intervals:save(intervals,out/'来源Bootstrap区间.csv')
    (out/'逐条OOF_进行中.csv').unlink(missing_ok=True)
    return True

def preflight(d,x,y,g,args,specs):
    """One real split only; exercises every selected backend without reporting metrics."""
    splits=list(LeaveOneGroupOut().split(x,y,g));tr,te=splits[0]
    runner=FoldRunner(d,x,y,g,args)
    for method,weights in specs.values():
        for comp in weights:
            pred=runner.score(method,comp,tr,te,1)
            print(f'检查通过: {method} + {comp}, 测试分数数={len(pred)}',flush=True)
    print('依赖及单折运行检查完成；不是模型性能评估。',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(HERE/'PI_nickel_data_completed.csv'))
    p.add_argument('--out',default=None)
    p.add_argument('--cohort',choices=['all','previous102','conventional'],default='all')
    p.add_argument('--exclude-ids',default='',help='逗号分隔的记录ID；用于完整重训敏感性分析，不修改数据文件')
    p.add_argument('--preprocess',choices=['legacy','unclipped','observed'],default='legacy',
                   help='训练折预处理方案；建议通过 run_ablation.py 比较三种方案')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--tabicl-path',default=None)
    p.add_argument('--tabicl-estimators',type=int,default=4)
    p.add_argument('--source-cap',type=int,default=6,help='来源均衡模型中每个训练来源最多抽取的真实记录数')
    p.add_argument('--source-repeats',type=int,default=2,help='来源均衡模型重复抽样并平均分数的次数')
    p.add_argument('--adapter-epochs',type=int,default=12)
    p.add_argument('--adapter-lr',type=float,default=.001)
    p.add_argument('--adapter-bottleneck',type=int,default=16)
    p.add_argument('--small-network-epochs',type=int,default=80)
    p.add_argument('--wgan-steps',type=int,default=150)
    p.add_argument('--ctgan-epochs',type=int,default=100)
    p.add_argument('--catboost-iterations',type=int,default=150)
    p.add_argument('--realmlp-epochs',type=int,default=120,help='RealMLP每个训练折的固定轮数')
    p.add_argument('--node-epochs',type=int,default=120,help='NODE每个训练折的固定轮数')
    p.add_argument('--node-trees',type=int,default=16,help='NODE每层树数')
    p.add_argument('--node-depth',type=int,default=3,help='NODE树深，范围1到8')
    p.add_argument('--node-layers',type=int,default=2,help='NODE层数，范围1到4')
    p.add_argument('--node-fail-weight',type=float,default=2.0,help='NODE中标签0的损失权重')
    p.add_argument('--ratio',type=float,default=.25)
    p.add_argument('--min-success-recall',type=float,default=.85)
    p.add_argument('--min-failure-recall',type=float,default=.60,help='双约束准确率优先方案的训练侧失败召回底线')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--bootstrap-repeats',type=int,default=200,help='固定OOF预测做来源簇bootstrap；0为不计算')
    p.add_argument('--models',default=None,help='逗号分隔的精确模型名；--list-models查看')
    p.add_argument('--all-models',action='store_true',help='运行全部主候选，耗时很长')
    p.add_argument('--adapter-augment',action='store_true',help='另加三种增强+Adapter，计算量较大')
    p.add_argument('--check-data',action='store_true')
    p.add_argument('--preflight',action='store_true',help='检查选定模型单折能否运行，不代表模型评估')
    p.add_argument('--smoke-folds',type=int,default=0,help='只跑前N个外层折检查流程，不生成总体对比')
    p.add_argument('--list-models',action='store_true')
    args=p.parse_args()
    if args.list_models:
        for name,(method,weights) in {**SPECS,**SPECS_OPTIONAL}.items():print(name,method,weights)
        return
    if not Path(args.data).is_file():p.error('数据文件不存在：'+args.data)
    if not (0<args.ratio<=1) or not (0<args.min_success_recall<=1) or not (0<args.min_failure_recall<=1) or args.smoke_folds<0 or args.bootstrap_repeats<0 or min(args.threads,args.ctgan_epochs,args.catboost_iterations,args.tabicl_estimators,args.adapter_epochs,args.adapter_bottleneck,args.realmlp_epochs,args.node_epochs,args.node_trees)<1 or not (1<=args.node_depth<=8) or not (1<=args.node_layers<=4) or not (0<args.node_fail_weight<100):
        p.error('比例、阈值或整数参数无效')
    specs=resolve_specs(args)
    if args.source_cap < 2 or min(args.source_repeats,args.small_network_epochs,args.wgan_steps) < 1:
        p.error('--source-cap必须至少为2，重复次数与训练轮数必须为正整数')
    excluded=[v.strip() for v in args.exclude_ids.split(',') if v.strip()]
    d,x,y,g,audit,check,counts=read_data(args.data,args.cohort,excluded)
    print('数据统计:',counts,flush=True)
    print('预处理方案:',args.preprocess,flush=True)
    cov=augmentation_coverage(x,y,g)
    unavailable=[r for r in cov if not r['可增强']]
    if unavailable:
        print(f'注意：{len(unavailable)} 个内层训练折无法形成增强数据；示例：{unavailable[0]}',flush=True)
    if args.check_data:
        # An auditable data check writes into a dedicated non-overwriting result directory.
        pass
    else:
        if unavailable and any(method not in {'none','random25'} for method,_ in specs.values()):
            raise RuntimeError('选定数据口径中有内层折无法增强，请先运行 --check-data 并检查增强可行性；不会将无增强伪称为增强。')
        args.actual_device=check_deps(specs,args.device)
        print('运行设备:',args.actual_device,'；CatBoost固定CPU',flush=True)
        if args.preflight:
            preflight(d,x,y,g,args,specs);return
    out=Path(args.out) if args.out else HERE/('results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    save(audit,out/'标签纳入审核.csv');save(check,out/'相同输入核查.csv')
    save(d,out/'有效真实记录.csv');save(x.reset_index(drop=True),out/'模型输入特征.csv')
    save(cov,out/'增强可行性_内层.csv')
    diag_summary,diag_cells=outer_fold_diagnostics(x,y,g)
    save(diag_summary,out/'预处理逐折汇总.csv')
    save(diag_cells,out/'预处理异常单元格.csv')
    support, conflicts = source_feature_audit(d,x,y,g,args.preprocess)
    save(support,out/'逐折特征跨来源覆盖.csv')
    save(conflicts,out/'逐折测试输入冲突.csv')
    save([{'特征':c,'已知样本数':int(x[c].notna().sum()),'已知来源数':len(set(g[x[c].notna()]))} for c in x],out/'特征覆盖.csv')
    config={'参数':vars(args),'数据SHA256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        '样本统计':counts,'模型':specs,'软件版本':version_info(),'状态':'数据检查完成' if args.check_data else '运行中',
        '说明':'SVC决策值经sigmoid压缩；融合分数未经校准；合成未镀上标签为假设，不是真实实验。'}
    def write_config():(out/'实验配置.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    write_config()
    if not args.check_data:
        try:
            complete=run(d,x,y,g,args,specs,out)
            config['状态']='完成' if complete else '仅冒烟检查，结果不完整'
        except Exception as exc:
            config.update(状态='失败或中断',错误=repr(exc));raise
        finally:write_config()
    print('结果目录:',out.resolve(),flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\n运行已中断，部分结果保存在输出目录。',file=sys.stderr);raise
