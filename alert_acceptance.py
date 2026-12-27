"""Summarize matched outer-fold predictions under the prespecified alert policy."""
import sys
from pathlib import Path
import pandas as pd

def alert_report(out):
    scores = pd.read_csv(out / '逐条OOF预测.csv', encoding='utf-8-sig')
    policy = scores[scores['阈值方案'].eq('成功召回85%_失败优先')]
    models = dict(tuple(policy.groupby('模型')))
    name = next(name for name in models if name.endswith('_PromptSpectral'))
    keys = ['记录ID', '真实标签', '分组ID']
    ref = models[name].set_index(keys, verify_integrity=True)['预测标签'].sort_index()
    if len(ref) != 114 or not ref.index.get_level_values('记录ID').is_unique:
        raise ValueError('验收需要完整114条记录')
    rows = []
    for model, group in models.items():
        pred = group.set_index(keys, verify_integrity=True)['预测标签'].sort_index()
        if not ref.index.equals(pred.index):
            raise ValueError('模型评估记录、来源或标签不一致')
        fail = pred.index.get_level_values('真实标签') == 0
        outside = pred.index.get_level_values('分组ID') != 'JP2007077439_family'
        assert fail.sum() == 25
        found = int((fail & pred.eq(0)).sum())
        alarms = int((~fail & pred.eq(0)).sum())
        def ids(mask):
            return ', '.join(map(str,pred[mask].index.get_level_values('记录ID')))
        rows.append({'模型':model, '识别失败':found, '漏报':25-found, '误报':alarms,
                     '准确率':(found+89-alarms)/114,
                     '预警精确率':found/(found+alarms) if found+alarms else None,
                     '相对同轮旧模型找回失败ID':ids(fail & ref.eq(1) & pred.eq(0)),
                     '相对同轮旧模型新增漏报ID':ids(fail & ref.eq(0) & pred.eq(1)),
                     '其他来源误报':int((outside & ~fail & pred.eq(0)).sum()),
                     '其他来源漏报':int((outside & fail & pred.eq(1)).sum()),
                     '达到22与8计数目标':found>=22 and alarms<=8})
    pd.DataFrame(rows).to_csv(out/'失败预警验收.csv',encoding='utf-8-sig',index=False)
if __name__ == '__main__':
    alert_report(Path(sys.argv[1]))
