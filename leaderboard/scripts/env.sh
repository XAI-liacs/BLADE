# Source before any iohblade command: keeps every cache on /local, because
# the home directory (NFS) is nearly full and has a quota.
export PATH=/local/steinnvan/cache/bin:$PATH
export UV_CACHE_DIR=/local/steinnvan/cache/uv
export UV_PYTHON_INSTALL_DIR=/local/steinnvan/cache/uv-python
export IOHBLADE_CACHE_DIR=/local/steinnvan/cache/iohblade
export XDG_CACHE_HOME=/local/steinnvan/cache/xdg
export PIP_CACHE_DIR=/local/steinnvan/cache/pip
export MPLCONFIGDIR=/local/steinnvan/cache/mpl
export TMPDIR=/local/steinnvan/cache/tmp
mkdir -p "$IOHBLADE_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"
# The user slice allows only 2048 tasks (threads) in total, shared with
# every other job of this user, and BLAS/OpenMP otherwise start one thread
# per core (288) in every process: keep them small.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
