"""Offline package/API import preflight only (no GPU or MPI communication claim)."""
import hashlib,importlib.metadata as md,sys
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here/'src'))
from ep_runner import run_model
from transformers import Qwen3MoeForCausalLM
from mpi4py import MPI
from aicomm_benchmark.comm import collectives
import torch
from binding import need,REG
need(__debug__ and md.version('transformers')=='4.57.3' and torch.version.hip and not torch.version.cuda and torch.distributed.is_nccl_available(),'requires ROCm torch + c10d NCCL API and transformers 4.57.3');need(hashlib.sha256(Path(collectives.__file__).read_bytes()).hexdigest()==REG,'actual registry source')
print(sys.version,sys.executable,torch.__version__,torch.version.hip,MPI.Get_library_version()); print(sorted((k,md.version(k)) for k in ['numpy','transformers','torch','mpi4py','omegaconf','tokenizers','safetensors','huggingface-hub']));print('Registry:',collectives.__file__)
