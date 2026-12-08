"""Deterministic split-local 2,000-case storage groups, not learning subsets."""
import re
from pathlib import Path
from .contracts import ensure_output_path
BLOCK_CASES=2000
SPLITS=('train','validation','test')

def block_for_case(case):
    split=case.get('split')
    if split not in SPLITS:raise ValueError('explicit split required')
    ordinal=case.get('split_index')
    supplied=case.get('block_id')
    if ordinal is None:
        if supplied is None:raise ValueError('split-local case ordinal/block_id is missing; old cases require explicit migration')
        if not re.fullmatch(re.escape(split)+r'-[0-9]{5}',supplied):raise ValueError('block ID/split mismatch')
        return supplied
    if isinstance(ordinal,bool) or not isinstance(ordinal,int) or ordinal<0:raise ValueError('nonnegative integer split_index required')
    block=f'{split}-{ordinal//BLOCK_CASES:05d}'
    if supplied is not None and supplied!=block:raise ValueError('block ID contradicts split-local ordinal')
    return block


def block_directory(run_root,case):return ensure_output_path(Path(run_root)/'blocks'/block_for_case(case))


def case_directory(run_root,case,generation):
    if isinstance(generation,bool) or not isinstance(generation,int) or generation<0 or (generation and case['split']!='train'):raise ValueError('invalid generation/split')
    case_id=case.get('id')
    if not isinstance(case_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',case_id):raise ValueError('unsafe case ID')
    return ensure_output_path(block_directory(run_root,case)/'generations'/f'{generation:03d}'/case_id)


def block_count(case_count):
    if isinstance(case_count,bool) or not isinstance(case_count,int) or case_count<0:raise ValueError('nonnegative integer case count required')
    return (case_count+BLOCK_CASES-1)//BLOCK_CASES
