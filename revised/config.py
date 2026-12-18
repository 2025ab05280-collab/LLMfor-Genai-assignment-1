"""Paths and prompts for the supplied regulatory compliance experiment."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('ACI_ROOT',Path(__file__).resolve().parent))
MODEL_NAME='Qwen/Qwen2.5-0.5B'
SEED=167
DATA_DIR=ROOT/'data'
SFT_DIR=DATA_DIR
CPT_DIR=ROOT/'checkpoints'/'cpt_final'
CKPT_DIR=ROOT/'checkpoints'
LOG_DIR=ROOT/'logs'
PLOT_DIR=ROOT/'plots'
OUTPUT_DIR=ROOT/'outputs'
for d in (DATA_DIR,SFT_DIR,CPT_DIR,CKPT_DIR,LOG_DIR,PLOT_DIR,OUTPUT_DIR):d.mkdir(parents=True,exist_ok=True)
DOMAIN_PROMPTS=[
 'Under the RBI Master Direction on KYC, the requirements for opening a small account are',
 'SEBI LODR Regulation 17 requires that the board of directors of a listed entity',
 'Under Basel III, the minimum Common Equity Tier 1 capital requirement is']
GENERAL_PROMPTS=['The capital of France is','Water boils at','The speed of light is approximately']
