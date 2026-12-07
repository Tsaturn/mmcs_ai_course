"""Run the unchanged v1 scorer against the frozen additional v2 dataset."""
import argparse
from . import evaluate as evaluator
from .dataset_v2 import EXPERIMENT

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--split',choices=['dev','test'],default='test')
    parser.add_argument('--adapter')
    args=parser.parse_args()
    evaluator.ROOT=EXPERIMENT
    evaluator.evaluate(args)
