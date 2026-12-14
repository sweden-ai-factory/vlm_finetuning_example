#!/bin/bash -l
#SBATCH -J qwen2vl_lora_vqarad_arrhenius
#SBATCH -A <insert_allocation>   # the GPU allocation, e.g. naissXXXX-X-XXX-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1                     # ONE task, accelerate starts one process per GPU itself
#SBATCH --gpus=4                 # an Arrhenius GPU node has 4 x GH200 (~96 GB GPU memory each)
#SBATCH --cpus-per-task=32       # 8 cores per GPU
#SBATCH --mem=96G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out

# Submit from the repository folder: sbatch run_arrhenius.slurm

# The model to fine-tune. Any image-text-to-text model on the HF hub should work,
# e.g. Qwen/Qwen2.5-VL-3B-Instruct or HuggingFaceTB/SmolVLM2-2.2B-Instruct (see README).
MODEL=Qwen/Qwen2-VL-2B-Instruct

# Two ways to get the packages (see README):
#   default:   the container image finetuning.sif, built in the repo folder from container/finetuning.def
#   your venv: VENV=.venv-arrhenius sbatch run_arrhenius.slurm
if [[ -n "${VENV}" ]]; then
    # The GPU nodes are ARM (aarch64) while the login node is x86_64: a venv made
    # on the login node does NOT work here. Create it on a GPU node (see README).
    module load GPU/Python/3.13.5-bare-gcc-2025b-eb
    source ${VENV}/bin/activate
    RUN=""
else
    # /nobackup (project storage) is not visible inside the container unless it is bound
    IMG=${IMG:-$PWD/finetuning.sif}
    BINDS=/nobackup
    [[ -n "${SCRATCH}" ]] && BINDS="${BINDS},${SCRATCH}"
    RUN="apptainer exec --nv --bind ${BINDS} ${IMG}"
fi

# Clone the repo in your project storage so the cache ends up there.
export HF_HOME=${SCRATCH:-$PWD}/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN

${RUN} python tools/check_env.py

# Arrhenius compute nodes have internet, so we can fetch model and data here.
# It is a no-op if they are already there.
${RUN} python tools/prefetch.py --model_name ${MODEL}

# Optional: with --mlflow, also start the MLflow viewer on this node while the job runs,
# so you can follow the training live through an SSH tunnel
if [[ " $* " == *" --mlflow "* ]]; then
    MLFLOW_PORT=$((5000 + SLURM_JOB_ID % 1000))
    ${RUN} mlflow ui --backend-store-uri ${MLFLOW_TRACKING_URI:-sqlite:///mlflow.db} \
        --host 0.0.0.0 --port ${MLFLOW_PORT} > logs/mlflow_ui_${SLURM_JOB_ID}.log 2>&1 &
    MLFLOW_PID=$!
    echo "MLflow viewer: on your computer run"
    echo "  ssh -N -L localhost:38888:$(hostname):${MLFLOW_PORT} ${USER}@login.hpc.arrhenius.naiss.se"
    echo "and open http://localhost:38888 in your browser (if 38888 is busy on your computer, use another number in both places)"
fi

# One process per GPU. Each process has its own DataLoader workers, so share the
# cores between them and leave one per process for the main thread.
NUM_GPUS=${SLURM_GPUS}
WORKERS=$(( SLURM_CPUS_PER_TASK / NUM_GPUS - 1 ))

${RUN} accelerate launch --multi_gpu --num_processes ${NUM_GPUS} --num_machines 1 \
    src/train.py \
    --model_name ${MODEL} \
    --bf16 \
    --output_dir outputs/$(basename ${MODEL})_lora_vqarad_arrhenius \
    --per_device_batch_size 4 \
    --epochs 6 \
    --num_workers ${WORKERS} \
    "$@"
STATUS=$?                                       
[[ -n "${MLFLOW_PID}" ]] && kill ${MLFLOW_PID}   # stop the viewer, so the job ends
exit ${STATUS}