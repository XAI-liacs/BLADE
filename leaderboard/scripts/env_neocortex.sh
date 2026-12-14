# Neocortex (Qwen3.5-9B/4B experiments): source before any iohblade
# command. Keeps every cache on the local /data disk (ext4, 4.5 TB free)
# rather than in the home directory.
C=/data/neocortex/blade-qwen35/cache
export UV_CACHE_DIR=$C/uv
export UV_PYTHON_INSTALL_DIR=$C/uv-python
export IOHBLADE_CACHE_DIR=$C/iohblade
export XDG_CACHE_HOME=$C/xdg
export PIP_CACHE_DIR=$C/pip
export MPLCONFIGDIR=$C/mpl
export TMPDIR=$C/tmp
export HF_HOME=$C/huggingface
mkdir -p "$IOHBLADE_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"
# Evaluations run in many subprocesses in parallel (64 cores): keep
# BLAS/OpenMP thread pools at one thread per process.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
unset C
