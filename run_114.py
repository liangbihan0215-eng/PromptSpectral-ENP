"""PI 镀镍 114 条数据的基模型、PromptSpectral 配对和三模型融合比较。"""
import argparse
import hashlib
import itertools
import json
import os
import platform
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import base_inputs as base
from evaluation import collect_predictions, reports, save_csv
from models import FUSION, MODELS, TABICL_FILE, TABPFN_FILE, WEIGHTS, estimator, success_score
from preprocess import FoldPreprocessor
from process_prompt_spectral import FoldFeatureExtractor, process_text_cues
from recipe import prediction_inputs, pretreatment_features

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_data(path):
    raw = base.read_csv(path)
    required = {'记录ID', '分组ID', base.TARGET, '本轮建议纳入训练', '本轮建议标签_任意镍沉积'}
    if missing := required - set(raw):
        raise ValueError(f'数据缺列 {sorted(missing)}')
    if raw['记录ID'].isna().any() or raw['记录ID'].duplicated().any():
        raise ValueError('记录ID缺失或重复')
    data, audit = base.apply_label_policy(raw)
    groups = data['分组ID'].astype('string').str.strip()
    if groups.isna().any() or groups.eq('').any():
        raise ValueError('分组ID缺失')
    data['分组ID'] = groups
    labels = data[base.TARGET].to_numpy(int)
    stats = (len(data), sum(labels == 0), sum(labels == 1), groups.nunique())
    if stats != (114, 25, 89, 22):
        raise ValueError(f'此包预期（114,25,89,22），实际 {stats}')
    x = pretreatment_features(data, prediction_inputs(data))
    cues = process_text_cues(data, x.index)
    return data, labels, np.unique(groups.to_numpy(), return_inverse=True)[1], x, cues, audit


def one_split(name, held, x, cues, labels, groups, device, paths, cache):
    # 一组或两组来源整体留出。两组分别预测，复用完全相同的训练集。
    tests = [np.flatnonzero(groups == h) for h in held]
    test = np.concatenate(tests)
    cache_path = cache / (name + '_' + '_'.join(map(str, held)) + '.npz')
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as f:
            scores = f['scores']
            if (not np.array_equal(f['test'], test) or scores.shape != (2,len(test))
                    or not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any()):
                raise ValueError(f'缓存无效，请移走该文件再续跑 {cache_path}')
    else:
        tr = np.flatnonzero(~np.isin(groups, held))
        if len(np.unique(labels[tr])) != 2 or np.intersect1d(groups[tr], groups[test]).size:
            raise ValueError('训练折标签或来源隔离异常')
        train = x.iloc[tr]
        seed_text = '42|random25|' + ','.join(sorted(train.index))
        seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:4], 'big')
        fail = tr[labels[tr] == 0]
        donors = fail[np.random.default_rng(seed).integers(len(fail), size=int(np.ceil(.25 * len(fail))))]
        # 新增特征只在真实训练记录拟合，复制行仅用于分类器训练。
        aug = np.r_[tr, donors]
        with threadpool_limits(limits=1):
            extractor = FoldFeatureExtractor({'modalfreq'}).fit(train, cues.iloc[tr])
            scores = []
            for added in [False, True]:
                def frame(ix):
                    return extractor.transform('modalfreq', x.iloc[ix], cues.iloc[ix]) if added else x.iloc[ix]
                pre = FoldPreprocessor('legacy')
                values = pre.fit_transform(frame(aug).to_numpy(float))
                clf = estimator(name, device, *paths)
                clf.fit(values, labels[aug])
                scores.append(np.concatenate([success_score(clf, pre.transform(frame(ix).to_numpy(float)))
                                              for ix in tests]))
                del clf
        scores = np.array(scores)
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            np.savez_compressed(tmp, test=test, scores=scores)
        Path(tmp.name).replace(cache_path)
    parts = np.split(scores, np.cumsum([len(t) for t in tests])[:-1], axis=1)
    return {(held[-1-i], h): part for i, (h, part) in enumerate(zip(held, parts))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=HERE/'PI_nickel_data_filtered(2).csv')
    p.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    p.add_argument('--out', type=Path, help='新目录或相同配置的续跑目录')
    p.add_argument('--tabicl-checkpoint', type=Path)
    p.add_argument('--tabpfn-checkpoint', type=Path)
    p.add_argument('--jobs', type=int, default=1, help='仅用于 SVC / CatBoost 并行')
    p.add_argument('--fixed-only', action='store_true', help='只做外层固定0.5阈值')
    args = p.parse_args()
    if args.jobs < 1 or len(set(args.models)) != len(args.models):
        p.error('jobs 须为正整数，模型名不能重复')
    paths = [args.tabicl_checkpoint, args.tabpfn_checkpoint]
    for path, filename in zip(paths, [TABICL_FILE, TABPFN_FILE]):
        if path and (not path.is_file() or path.name != filename):
            p.error(f'本地权重请使用官方文件名 {filename}')
    data, labels, groups, x, cues, audit = read_data(args.data)
    needs_torch = bool(set(args.models) & {'TabICLv2', 'TabPFN3.5'})
    device = 'cpu'
    if needs_torch:
        import torch
        device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
        if device == 'cuda' and not torch.cuda.is_available():
            p.error('当前 PyTorch 无法使用 CUDA')
        torch.set_num_threads(1)
    versions = {'python':platform.python_version()}
    for pkg in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','catboost','tabicl','tabpfn','torch']:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    signature = {'输入SHA256':sha(args.data),'设备':device,'模型':list(args.models),
                 '仅固定阈值':args.fixed_only,'版本':versions,
                 '代码摘要':{p.name:sha(p) for p in sorted(HERE.glob('*.py'))},
                 '本地权重SHA256':[sha(p) if p else None for p in paths],
                 '自动权重文件名':[TABICL_FILE,TABPFN_FILE]}
    out = args.out or HERE / ('结果_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=True)
    config = out/'实验配置.json'
    if config.exists():
        if json.loads(config.read_text(encoding='utf-8')) != signature:
            p.error('此目录中保存的是其他配置，请选择新的 --out 目录')
    elif any(out.iterdir()):
        p.error('指定目录包含其他文件，请选择新的 --out 目录')
    else:
        config.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding='utf-8')
    cache = out/'fold_cache'
    cache.mkdir(exist_ok=True)
    save_csv(audit[['记录ID','分组ID','本轮建议纳入训练','训练采用标签','标签审核排除原因']], out/'样本纳入审计.csv')
    held = list(range(groups.max()+1))
    splits = [(g,) for g in held]
    if not args.fixed_only:
        splits.extend(itertools.combinations(held,2))
    print(f'114 条，22 个来源，每个模型 {len(splits)} 种训练划分。输出 {out.resolve()}', flush=True)
    all_scores, results = {}, []
    status = {m:'待运行' for m in args.models}
    if set(WEIGHTS).issubset(args.models):
        status[FUSION]='待运行'
    def write_status():
        save_csv(pd.DataFrame(status.items(),columns=['模型','状态']), out/'运行状态.csv')
    def publish(name, scores):
        results.append(collect_predictions(data, labels, groups, name, scores, args.fixed_only))
        reports(pd.concat(results,ignore_index=True), data, out)
        status[name]='完成'
        write_status()
    write_status()
    for name in args.models:
        try:
            status[name]='运行中'
            write_status()
            jobs = args.jobs if name in ('SVC','CatBoost') else 1
            parallel = Parallel(n_jobs=jobs, return_as='generator')
            tasks = (delayed(one_split)(name,s,x,cues,labels,groups,device,paths,cache) for s in splits)
            scores = {}
            for i, batch in enumerate(parallel(tasks),1):
                scores.update(batch)
                if i==1 or i%20==0 or i==len(splits):
                    print(f'{name} {i}/{len(splits)}',flush=True)
            all_scores[name] = scores
            publish(name,scores)
            if status.get(FUSION)=='待运行' and WEIGHTS.keys() <= all_scores.keys():
                fused = {k:sum(w*all_scores[m][k] for m,w in WEIGHTS.items()) for k in scores}
                publish(FUSION,fused)
        except Exception as exc:
            status[name] = '失败：'+str(exc)
            write_status()
            raise
    print('评估完成。请打开 各模型指标.csv 和 PromptSpectral配对增益.csv。')


if __name__ == '__main__':
    main()
