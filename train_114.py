"""114 条 PI 化学镀镍数据的留来源评估与新配方预测。"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run_targeted_ablation as r

HERE = Path(__file__).resolve().parent
DATA = HERE / 'PI_nickel_data_filtered.csv'
REF, JOINT = r.RANDOM_PRETREATMENT, r.COMBINED
STRATEGY = '成功召回85%_失败优先'
MODEL_NAMES = {'原联合版': JOINT, '等权融合候选': 'blend'}


def load_training():
    data, x, y, groups, *_ = r.exp.read_data(DATA)
    if (len(y), sum(y == 0), len(set(groups))) != (114, 25, 22):
        raise ValueError('需要原筛后114条数据（25条未镀上、22个来源）')
    return data, x, y, groups


def cutoff(y, score, blend):
    # Only called on inner OOF scores or on whole-cohort OOF for future prediction.
    original, grid = r.exp.threshold(y, score, .85)
    if not blend:
        return original['阈值'], '失败优先'
    selected, feasible, _ = r.exp.accuracy_constrained_threshold(grid, original, .88, .85)
    return selected['阈值'], '双召回约束下准确率优先' if feasible else '内层无可行阈值，回退失败优先'


def align(table, keys, score):
    data = table[table['模型'].isin([JOINT, REF])]
    result = data.pivot(index=keys, columns='模型', values=score).reset_index()
    if not np.isfinite(result[[REF, JOINT]].to_numpy()).all():
        raise ValueError('特征版本分数缺失或无穷')
    result['blend'] = .5 * result[JOINT] + .5 * result[REF]
    return result


def summarize(folder, training, y, groups):
    keys = ['外层折','记录ID','真实标签']
    detail = pd.read_csv(folder / '逐条OOF预测.csv')
    test = align(detail[detail['阈值方案'].eq(STRATEGY)], keys + ['分组ID'], '成功分数')
    inner = align(pd.read_csv(folder / '内层OOF阈值依据.csv'), keys + ['外层留出来源'], '内层OOF成功分数')
    truth = dict(zip(training['记录ID'].astype(int), zip(y, groups)))
    if len(test) != 114 or test['记录ID'].nunique() != 114 or test['外层折'].nunique() != 22:
        raise ValueError('外层结果不完整')
    for row in test.itertuples():
        if truth[row.记录ID] != (row.真实标签, row.分组ID):
            raise ValueError('评估数据版本不匹配')
    records = []
    for fold, held in test.groupby('外层折'):
        source, = held['分组ID'].unique()
        train = inner[inner['外层折'].eq(fold)]
        expected = {i for i, (_, s) in truth.items() if s != source}
        if set(train['记录ID']) != expected or len(train) != len(expected) or not train['外层留出来源'].eq(source).all():
            raise ValueError('内外层来源划分不一致')
        for name, col in MODEL_NAMES.items():
            t, status = cutoff(train['真实标签'].to_numpy(), train[col].to_numpy(), col=='blend')
            out = held[keys+['分组ID']].copy()
            out['模型'], out['成功分数'], out['阈值'], out['阈值策略'] = name, held[col], t, status
            out['预测标签'] = (held[col]>=t).astype(int)
            records.append(out)
    details = pd.concat(records, ignore_index=True)
    old = detail[detail['阈值方案'].eq(STRATEGY) & detail['模型'].eq(JOINT)].set_index('记录ID').sort_index()
    reproduced = details[details['模型'].eq('原联合版')].set_index('记录ID').sort_index()
    if not np.array_equal(old['预测标签'], reproduced['预测标签']):
        raise ValueError('基线复算不一致')
    rows = []
    for name, f in details.groupby('模型',sort=False):
        fail=f['真实标签'].eq(0)
        ok=f['预测标签'].eq(f['真实标签'])
        rows.append({'模型':name,'准确率':ok.mean(),'未镀上召回率':ok[fail].mean(),
                     '判对数':int(ok.sum()),'漏判':int((~ok&fail).sum()),'误报':int((~ok&~fail).sum())})
    metrics = pd.DataFrame(rows).set_index('模型')
    a,b=metrics.loc['原联合版'],metrics.loc['等权融合候选']
    use_blend = b['判对数']>a['判对数'] and b['漏判']<=a['漏判']
    chosen = '原联合版'  # 预先固定基线，用于新工况的盲预测。
    use_blend = False
    col=MODEL_NAMES[chosen]
    t, _=cutoff(test['真实标签'].to_numpy(), test[col].to_numpy(), use_blend)
    decision={'模型':chosen,'新配方阈值':float(t),'训练数据SHA256':sha256(DATA.read_bytes()).hexdigest()}
    details.to_csv(folder/'114条逐条评估.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(folder/'准确率与漏判对照.csv',encoding='utf-8-sig')
    (folder/'预测配置.json').write_text(json.dumps(decision,indent=2,ensure_ascii=False),encoding='utf-8')
    print(metrics.to_string()); print('新配方使用',chosen,'结果目录',folder)


def predict(args, training, x, y):
    decision=json.loads((args.results/'预测配置.json').read_text(encoding='utf-8'))
    if decision['训练数据SHA256']!=sha256(DATA.read_bytes()).hexdigest():
        raise ValueError('预测配置和训练数据不匹配')
    new=r.exp.base.read_csv(args.predict)
    if new.empty:
        raise ValueError('新配方文件没有数据行')
    if '记录ID' not in new:
        new['记录ID']=np.arange(1,len(new)+1)
    if new['记录ID'].isna().any() or new['记录ID'].astype(str).duplicated().any():
        raise ValueError('新配方记录ID须唯一且非空')
    nx=r.exp.prediction_inputs(new).reindex(columns=x.columns)
    if nx.isna().all(axis=1).any():
        raise ValueError('有配方未能读取任何镀前特征，请使用训练数据中的字段名和单位')
    pre=r.pretreatment_features(training,x); query=r.pretreatment_features(new,nx)
    cues=r.process_text_cues(training,x.index); qc=r.process_text_cues(new,nx.index)
    ext=r.FoldFeatureExtractor({'modalfreq'}).fit(pre,cues)
    seed=r.exp.seed_for(42,'random25',x.index)
    _,labels,donors,_=r.exp.augment(x,y,'random25',seed,.25,100,'cpu')
    aug=pd.concat([pre,pre.loc[[row['供体记录ID'] for row in donors]]])
    params=SimpleNamespace(actual_device=r.exp.check_deps({r.TRIPLE:r.SPECS[r.TRIPLE]},args.device),
                           seed=42,preprocess='legacy',tabicl_path=args.checkpoint,
                           catboost_iterations=150,threads=1,tabicl_estimators=4)
    def score(train, test):
        return sum(weight*r.exp.one_component(c,train,labels,test,params) for c,weight in r.SPECS[r.TRIPLE][1].items())
    s=score(ext.transform('modalfreq',aug,cues.loc[aug.index]),ext.transform('modalfreq',query,qc))
    if decision['模型']=='等权融合候选':
        s=.5*s+.5*score(aug,query)
    t=decision['新配方阈值']
    output=pd.DataFrame({'记录ID':new['记录ID'],'模型':decision['模型'],'成功分数':s,'阈值':t,
                         '预测结果':np.where(s>=t,'镀上','未镀上')})
    dest=args.results / ('新配方预测_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
    output.to_csv(dest,index=False,encoding='utf-8-sig');print(dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--predict',type=Path,help='含镀前输入列的新配方CSV')
    parser.add_argument('--results',type=Path,help='评估的新输出目录，或预测时已有的结果目录')
    args=parser.parse_args()
    training,x,y,g=load_training()
    if args.predict:
        if args.results is None: parser.error('预测时需指定 --results 已完成评估的结果目录')
        predict(args,training,x,y);return
    folder=args.results or HERE/('results_114_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if folder.exists():
        from uuid import uuid4
        suffix = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
        folder = folder.with_name(folder.name + '_' + suffix)
    print('本次训练结果目录：', folder.resolve(), flush=True)
    cmd=[sys.executable,str(HERE/'run_targeted_ablation.py'),'--models',REF+','+JOINT,
         '--data',str(DATA),'--out',str(folder),'--device',args.device]
    if args.checkpoint: cmd.extend(['--checkpoint',str(args.checkpoint)])
    subprocess.run(cmd,check=True)
    summarize(folder,training,y,g)


if __name__=='__main__':
    main()
