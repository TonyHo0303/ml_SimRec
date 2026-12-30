"""Combine the course report components, including the interpretation for this run."""
from pathlib import Path
import hashlib
import json

REPORT = Path(__file__).resolve().parent / 'report'


def text(filename):
    return (REPORT/filename).read_text().strip()


def compose():
    record = json.loads(text('本次实验.json'))
    if hashlib.sha256((REPORT/'扩展结果.csv').read_bytes()).hexdigest() != record['csv_sha256']:
        raise ValueError('New results require a fresh interpretation and summary.')
    methods = text('methods.md').split('## 4 扩展实验')[0].split('\n',1)[1].strip()
    methods = methods.replace('进一步通过消融检验逐节点调整对比正则是否有益，并探索能否在不重新训练的条件下改善学生排序。','我们进一步研究两个问题。将不同教师的偏好判断用于学生训练，能否在保持推理结构的同时改善排序？在少量候选上观察到的收益能否延伸到整个物品库？')
    methods = methods.replace('本次所有最佳权重','初次复现中所有最佳权重').replace('各训练阶段最多 100 轮','首轮复现各训练阶段最多 100 轮')
    methods = methods.replace('本文衡量的是框架数据集上的采样排序效果，不能据此直接验证原论文表格的绝对数值。','我们同时评估框架采样和全物品排序。两组实验沿用课程框架的划分和数据集，因此不可把绝对数值与原论文表格直接对比。')
    links = ['[初次复现与消融记录](SimRec课程报告.md)','[全体模型的数值与训练轮次](扩展结果.csv)',
             '[频次与命中变化分析](分组分析.md)','[冻结模型推理计时](推理耗时.md)',
             '[验证集排序分歧的前期诊断](../exploration/创新方案.md)']
    ref = text('references.md') + '\n' + '\n'.join('- '+x for x in links)
    sections = ['# 图知识能否迁移到无图学生？基于 ReChorus 的 SimRec 复现与混合教师蒸馏',
                '**本组代码仓库**　[TonyHo0303/ml_SimRec](https://github.com/TonyHo0303/ml_SimRec)',
                '**摘要**　'+record['abstract'], methods, text('改进方法.md'),text('扩展结果.md'),
                text('扩展讨论.md'),ref]
    (REPORT/'SimRec课程报告_扩展版.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':
    compose()
