#!/usr/bin/env bash

# Multi-node NCCL defaults for the A800/InfiniBand training cluster.
# Every value remains externally overridable for machines with different NIC/HCA names.
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET,ENV}"

# InfiniBand/RoCE data plane. IB_DISABLE=0 allows RDMA but permits Socket fallback.
# To require the built-in IB verbs transport, export NCCL_NET=IB before launching
# on BOTH nodes (the SSH launcher forwards it). Missing RDMA support then fails
# NCCL initialization instead of falling back. This does not install RDMA support:
# check libibverbs.so.1 loading, /dev/infiniband access and ibv_devinfo in each
# training container. Match NCCL_IB_HCA to its actual active, connected adapters.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-2}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_6,mlx5_7,mlx5_8,mlx5_9}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-23}"
export NCCL_IB_RETRY_CNT="${NCCL_IB_RETRY_CNT:-7}"

# Socket bootstrap/Gloo interfaces; also used by NCCL's Socket fallback.
# Keep a reachable IP interface even with NCCL_NET=IB. Override if it is not eth0.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-4}"
export NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-4}"

# Collective failure detection. The overall process-group timeout is configured
# by TORCH_DISTRIBUTED_TIMEOUT_SECONDS in the Python trainer; these are the
# supported NCCL/PyTorch watchdog controls rather than ad-hoc timeout names.
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-1}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

echo "[NCCL] NET=${NCCL_NET:-auto} IB_DISABLE=${NCCL_IB_DISABLE} IB_HCA=${NCCL_IB_HCA} IB_TIMEOUT=${NCCL_IB_TIMEOUT} IB_RETRY_CNT=${NCCL_IB_RETRY_CNT} SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}; verify cross-node channels use NET/IB"