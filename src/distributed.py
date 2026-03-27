"""
Core distributed training utilities for PyTorch DDP.

Handles process group initialization, gradient synchronization,
and distributed communication primitives.
"""

import os
import socket
from typing import Optional, Dict, Any, Callable
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


class DistributedTrainer:
    """
    Production-grade distributed training manager.
    
    Handles NCCL process group initialization, rank management,
    and distributed communication setup.
    """
    
    def __init__(
        self,
        backend: str = "nccl",
        init_method: str = "env://",
        timeout_minutes: int = 30,
    ) -> None:
        """
        Initialize distributed training environment.
        
        Args:
            backend: Communication backend ('nccl' for GPU, 'gloo' for CPU)
            init_method: Initialization method ('env://', 'tcp://', or 'file://')
            timeout_minutes: Timeout for distributed operations
            
        Raises:
            RuntimeError: If distributed initialization fails
        """
        self.backend = backend
        self.init_method = init_method
        self.timeout = timedelta(minutes=timeout_minutes)
        
        # Initialize process group
        self._init_process_group()
        
        # Set device
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.device = torch.device("cpu")
            
        self.is_master = self.rank == 0
        
    def _init_process_group(self) -> None:
        """Initialize distributed process group with error handling."""
        try:
            if not dist.is_initialized():
                dist.init_process_group(
                    backend=self.backend,
                    init_method=self.init_method,
                    timeout=self.timeout,
                )
                
                if self.backend == "nccl":
                    # Verify NCCL is working
                    self._verify_nccl()
                    
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize distributed process group: {e}\n"
                f"Backend: {self.backend}, Init method: {self.init_method}"
            ) from e
            
    def _verify_nccl(self) -> None:
        """Verify NCCL communication is working."""
        try:
            # Simple all-reduce test
            tensor = torch.ones(1).cuda()
            dist.all_reduce(tensor)
            expected = float(dist.get_world_size())
            
            if not torch.isclose(tensor, torch.tensor([expected]).cuda()):
                raise RuntimeError(
                    f"NCCL verification failed: expected {expected}, got {tensor.item()}"
                )
        except Exception as e:
            raise RuntimeError(f"NCCL communication test failed: {e}") from e
            
    def wrap_model(
        self,
        model: torch.nn.Module,
        find_unused_parameters: bool = False,
        gradient_as_bucket_view: bool = True,
        bucket_cap_mb: int = 25,
    ) -> DDP:
        """
        Wrap model with DistributedDataParallel.
        
        Args:
            model: PyTorch model to wrap
            find_unused_parameters: Whether to find unused parameters (slower)
            gradient_as_bucket_view: Use bucket view for gradients (faster)
            bucket_cap_mb: Bucket size for gradient communication
            
        Returns:
            DDP-wrapped model
        """
        model = model.to(self.device)
        
        ddp_model = DDP(
            model,
            device_ids=[self.local_rank] if torch.cuda.is_available() else None,
            output_device=self.local_rank if torch.cuda.is_available() else None,
            find_unused_parameters=find_unused_parameters,
            gradient_as_bucket_view=gradient_as_bucket_view,
            bucket_cap_mb=bucket_cap_mb,
        )
        
        return ddp_model
        
    def register_comm_hook(
        self,
        model: DDP,
        hook: Optional[Callable] = None,
        state: Optional[Any] = None,
    ) -> None:
        """
        Register communication hook for gradient synchronization.
        
        Args:
            model: DDP-wrapped model
            hook: Communication hook function
            state: State to pass to hook
        """
        if hook is None:
            # Use default FP16 compression hook
            hook = self._fp16_compress_hook
            
        model.register_comm_hook(state=state, hook=hook)
        
    @staticmethod
    def _fp16_compress_hook(state: Any, bucket: dist.GradBucket) -> torch.futures.Future:
        """
        FP16 gradient compression hook.
        
        Compresses gradients to FP16 for communication, reducing bandwidth.
        """
        buffer = bucket.buffer()
        
        # Compress to FP16
        compressed = buffer.to(torch.float16)
        
        # All-reduce in FP16
        fut = dist.all_reduce(compressed, async_op=True).get_future()
        
        # Decompress back to original dtype
        def decompress(fut):
            decompressed = fut.value()[0].to(buffer.dtype)
            return [decompressed]
            
        return fut.then(decompress)
        
    def barrier(self) -> None:
        """Synchronize all processes."""
        dist.barrier()
        
    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: dist.ReduceOp = dist.ReduceOp.SUM,
    ) -> torch.Tensor:
        """
        All-reduce operation across all processes.
        
        Args:
            tensor: Tensor to reduce
            op: Reduction operation
            
        Returns:
            Reduced tensor
        """
        dist.all_reduce(tensor, op=op)
        return tensor
        
    def all_gather(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        """
        Gather tensors from all processes.
        
        Args:
            tensor: Tensor to gather
            
        Returns:
            List of tensors from all processes
        """
        gathered = [torch.zeros_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(gathered, tensor)
        return gathered
        
    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """
        Broadcast tensor from source rank to all processes.
        
        Args:
            tensor: Tensor to broadcast
            src: Source rank
            
        Returns:
            Broadcasted tensor
        """
        dist.broadcast(tensor, src=src)
        return tensor
        
    def reduce_dict(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Reduce dictionary of tensors across all processes.
        
        Args:
            input_dict: Dictionary of tensors to reduce
            
        Returns:
            Dictionary with reduced tensors
        """
        if self.world_size == 1:
            return input_dict
            
        with torch.no_grad():
            names = sorted(input_dict.keys())
            values = [input_dict[k] for k in names]
            
            # Stack and reduce
            stacked = torch.stack(values, dim=0)
            dist.all_reduce(stacked)
            
            # Average
            stacked /= self.world_size
            
            # Unpack
            reduced_dict = {k: v for k, v in zip(names, stacked)}
            
        return reduced_dict
        
    def print_once(self, *args, **kwargs) -> None:
        """Print only on master process."""
        if self.is_master:
            print(*args, **kwargs)
            
    def get_hostname(self) -> str:
        """Get hostname of current node."""
        return socket.gethostname()
        
    def get_info(self) -> Dict[str, Any]:
        """
        Get distributed training information.
        
        Returns:
            Dictionary with rank, world size, device, etc.
        """
        return {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "world_size": self.world_size,
            "device": str(self.device),
            "backend": self.backend,
            "hostname": self.get_hostname(),
            "is_master": self.is_master,
        }
        
    def cleanup(self) -> None:
        """Clean up distributed process group."""
        if dist.is_initialized():
            dist.destroy_process_group()


def setup_distributed(
    backend: str = "nccl",
    init_method: str = "env://",
) -> DistributedTrainer:
    """
    Convenience function to set up distributed training.
    
    Args:
        backend: Communication backend
        init_method: Initialization method
        
    Returns:
        Initialized DistributedTrainer
    """
    return DistributedTrainer(backend=backend, init_method=init_method)


def is_distributed() -> bool:
    """Check if running in distributed mode."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Get current process rank (0 if not distributed)."""
    if is_distributed():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get total number of processes (1 if not distributed)."""
    if is_distributed():
        return dist.get_world_size()
    return 1


def is_master() -> bool:
    """Check if current process is master (rank 0)."""
    return get_rank() == 0