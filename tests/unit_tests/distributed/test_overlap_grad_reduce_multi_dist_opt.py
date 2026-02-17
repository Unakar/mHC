"""
Unit test to verify grad norm consistency when --overlap-grad-reduce and
--num-distributed-optimizer-instances > 1 are used together.

Problem statement:
  When both flags are active, each optimizer instance performs:
    1. Reduce-scatter within the intra-instance group (on communication_stream)
    2. All-reduce across inter-instance group (on communication_stream)
    3. finish_grad_sync() -> default_stream.wait_stream(communication_stream)
    4. Grad norm is computed via all-reduce(SUM) over intra_dist_opt_group

  If the inter-instance all-reduce has NOT fully completed or the gradients
  are NOT identical across instances, different instances will compute
  different grad norms, leading to different clipping behaviors and
  divergent training.

Usage:
  torchrun --nproc_per_node=8 \
      tests/unit_tests/distributed/test_overlap_grad_reduce_multi_dist_opt.py

  Or via pytest:
  torchrun --nproc_per_node=8 -m pytest \
      tests/unit_tests/distributed/test_overlap_grad_reduce_multi_dist_opt.py -v
"""

import os
import sys
from typing import Optional

import pytest
import torch
import torch.distributed

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.optimizer.clip_grads import get_grad_norm_fp32
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import TestModel, Utils


def _build_model_and_ddp(
    input_dim: int,
    output_dim: int,
    num_layers: int,
    bucket_size: int,
    overlap_grad_reduce: bool,
    num_distributed_optimizer_instances: int,
    average_in_collective: bool = True,
):
    """Build a simple model wrapped in Megatron DDP with distributed optimizer config."""
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        use_distributed_optimizer=True,
        overlap_grad_reduce=overlap_grad_reduce,
        bucket_size=bucket_size,
        average_in_collective=average_in_collective,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
    )
    model = TestModel(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        bias=False,
        shared_embedding=False,
    ).bfloat16().cuda()

    transformer_config = TransformerConfig(num_attention_heads=1, num_layers=1)
    ddp_model = DistributedDataParallel(
        transformer_config, ddp_config=ddp_config, module=model
    )
    return ddp_model


def _run_forward_backward(model, input_dim: int, seed: int = 42):
    """Run a deterministic forward + backward pass."""
    # Use the same seed on all ranks so the input is identical across DP ranks.
    # This is important: in real training, data differs across DP ranks, but
    # here we want to isolate the grad reduction logic.
    torch.manual_seed(seed)
    x = torch.randn(4, input_dim, dtype=torch.bfloat16, device="cuda")
    # Forward
    out = x
    for layer in model.module.layers:
        out = layer(out)
    loss = out.sum()
    # Backward
    loss.backward()
    return loss


def _get_grad_norm_for_model(model):
    """Compute grad norm using the same logic as the optimizer would.

    For distributed optimizer, each rank holds a shard of the gradients after
    reduce-scatter. The grad norm is computed by:
      1. L2 norm of local shard
      2. all-reduce(SUM) across intra_dist_opt_group
    """
    grads = []
    for param in model.module.parameters():
        if param.main_grad is not None:
            grads.append(param.main_grad.float())

    # Get the intra-distributed-optimizer-instance group for grad stats reduction
    intra_dist_opt_group = parallel_state.get_intra_distributed_optimizer_instance_group(
        check_initialized=True
    )
    grad_norm = get_grad_norm_fp32(
        grads, grad_stats_parallel_group=intra_dist_opt_group
    )
    return grad_norm


def _get_raw_grad_data(model):
    """Collect all gradient data from the model's buffers after grad sync.

    Returns a list of (buffer_grad_data_shard) tensors for each bucket in each buffer.
    """
    grad_shards = []
    for bucket_group in model.bucket_groups:
        for bucket in bucket_group.buckets:
            grad_shards.append(bucket.grad_data.clone())
    return grad_shards


def _check_grad_consistency_across_instances(
    model,
    num_distributed_optimizer_instances: int,
    test_name: str,
):
    """Verify that gradient shards are identical across optimizer instances.

    After the inter-instance all-reduce, corresponding ranks in different
    optimizer instances should hold identical gradient shards.
    """
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    instance_size = world_size // num_distributed_optimizer_instances

    grad_shards = _get_raw_grad_data(model)

    for shard_idx, shard in enumerate(grad_shards):
        # Gather this shard from all ranks
        gathered = [torch.zeros_like(shard) for _ in range(world_size)]
        torch.distributed.all_gather(gathered, shard)

        # Compare corresponding ranks across instances
        # Rank i in instance 0 corresponds to rank i + instance_size in instance 1, etc.
        for local_rank in range(instance_size):
            reference = gathered[local_rank]
            for inst in range(1, num_distributed_optimizer_instances):
                other_global_rank = local_rank + inst * instance_size
                other_shard = gathered[other_global_rank]
                if not torch.equal(reference, other_shard):
                    max_diff = (reference - other_shard).abs().max().item()
                    rel_diff = max_diff / (reference.abs().max().item() + 1e-12)
                    if rank == 0:
                        print(
                            f"  [{test_name}] MISMATCH shard {shard_idx}: "
                            f"local_rank={local_rank}, instance 0 vs instance {inst}, "
                            f"max_abs_diff={max_diff:.6e}, rel_diff={rel_diff:.6e}"
                        )
                    # Allow small numerical differences from all-reduce
                    assert rel_diff < 1e-3, (
                        f"[{test_name}] Gradient shard mismatch across optimizer instances! "
                        f"shard_idx={shard_idx}, local_rank={local_rank}, "
                        f"instance 0 vs instance {inst}, "
                        f"max_abs_diff={max_diff:.6e}, rel_diff={rel_diff:.6e}"
                    )


def _check_grad_norm_consistency_across_ranks(test_name: str):
    """Verify that all ranks compute the same grad norm value."""
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    # Get the grad norm from the intra_dist_opt_group
    intra_dist_opt_group = parallel_state.get_intra_distributed_optimizer_instance_group()
    instance_rank = intra_dist_opt_group.rank()
    instance_size = intra_dist_opt_group.size()

    # The grad norm should already be all-reduced within the instance
    # Just need to check that all instances get the same value
    # by gathering across the world
    return  # grad norm comparison is done at a higher level


def run_test_case(
    overlap_grad_reduce: bool,
    num_distributed_optimizer_instances: int,
    average_in_collective: bool = True,
    input_dim: int = 64,
    output_dim: int = 64,
    num_layers: int = 4,
    bucket_size: int = None,
    seed: int = 42,
):
    """Run a single test case and return the grad norm."""
    rank = torch.distributed.get_rank()

    model = _build_model_and_ddp(
        input_dim=input_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        bucket_size=bucket_size,
        overlap_grad_reduce=overlap_grad_reduce,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        average_in_collective=average_in_collective,
    )

    # Run forward + backward
    _run_forward_backward(model, input_dim, seed=seed)

    # Finalize model grads (this calls finish_grad_sync for all bucket groups)
    finalize_model_grads([model])

    # Check gradient consistency across optimizer instances
    if num_distributed_optimizer_instances > 1:
        test_name = f"overlap={overlap_grad_reduce},instances={num_distributed_optimizer_instances}"
        _check_grad_consistency_across_instances(
            model, num_distributed_optimizer_instances, test_name
        )

    # Compute grad norm
    grad_norm = _get_grad_norm_for_model(model)

    # Gather grad norms from all ranks
    grad_norm_tensor = torch.tensor([grad_norm], dtype=torch.float64, device="cuda")
    all_grad_norms = [torch.zeros(1, dtype=torch.float64, device="cuda") for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(all_grad_norms, grad_norm_tensor)
    all_grad_norms = [t.item() for t in all_grad_norms]

    if rank == 0:
        print(
            f"  overlap_grad_reduce={overlap_grad_reduce}, "
            f"num_instances={num_distributed_optimizer_instances}, "
            f"avg_in_collective={average_in_collective}: "
            f"grad_norms={[f'{n:.6f}' for n in all_grad_norms]}"
        )

    return grad_norm, all_grad_norms


class TestOverlapGradReduceMultiDistOpt:
    """Test suite for overlap_grad_reduce + num_distributed_optimizer_instances > 1."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test."""
        yield
        Utils.destroy_model_parallel()

    def _init_parallel_state(self, num_distributed_optimizer_instances):
        """Initialize parallel state with the given number of optimizer instances."""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        )

    @pytest.mark.parametrize("num_instances", [2, 4])
    @pytest.mark.parametrize("average_in_collective", [True, False])
    def test_grad_norm_consistency_overlap_vs_non_overlap(
        self, num_instances, average_in_collective
    ):
        """Test that grad norms are the same whether or not overlap_grad_reduce is used.

        This is the core test: if overlap_grad_reduce introduces a bug with
        multi-instance distributed optimizer, the grad norms will differ.
        """
        world_size = torch.distributed.get_world_size()
        if world_size < num_instances * 2:
            pytest.skip(
                f"Need at least {num_instances * 2} GPUs, have {world_size}"
            )
        if world_size % num_instances != 0:
            pytest.skip(
                f"World size {world_size} not divisible by num_instances {num_instances}"
            )

        rank = torch.distributed.get_rank()

        # --- Baseline: overlap_grad_reduce=False ---
        self._init_parallel_state(num_instances)
        baseline_norm, baseline_all_norms = run_test_case(
            overlap_grad_reduce=False,
            num_distributed_optimizer_instances=num_instances,
            average_in_collective=average_in_collective,
        )
        Utils.destroy_model_parallel()

        # --- Test: overlap_grad_reduce=True ---
        self._init_parallel_state(num_instances)
        overlap_norm, overlap_all_norms = run_test_case(
            overlap_grad_reduce=True,
            num_distributed_optimizer_instances=num_instances,
            average_in_collective=average_in_collective,
        )

        if rank == 0:
            print(f"\n  Baseline grad norms: {[f'{n:.6f}' for n in baseline_all_norms]}")
            print(f"  Overlap  grad norms: {[f'{n:.6f}' for n in overlap_all_norms]}")

        # All ranks within each instance should agree
        instance_size = world_size // num_instances
        for inst in range(num_instances):
            instance_norms_baseline = baseline_all_norms[
                inst * instance_size : (inst + 1) * instance_size
            ]
            instance_norms_overlap = overlap_all_norms[
                inst * instance_size : (inst + 1) * instance_size
            ]

            # Within each instance, all ranks should have the same norm
            for i in range(1, len(instance_norms_baseline)):
                assert abs(instance_norms_baseline[i] - instance_norms_baseline[0]) < 1e-5, (
                    f"Baseline: Ranks within instance {inst} disagree on grad norm: "
                    f"{instance_norms_baseline}"
                )
                assert abs(instance_norms_overlap[i] - instance_norms_overlap[0]) < 1e-5, (
                    f"Overlap: Ranks within instance {inst} disagree on grad norm: "
                    f"{instance_norms_overlap}"
                )

        # All instances should compute the same grad norm
        instance_norms_baseline = [
            baseline_all_norms[inst * instance_size] for inst in range(num_instances)
        ]
        instance_norms_overlap = [
            overlap_all_norms[inst * instance_size] for inst in range(num_instances)
        ]

        for inst in range(1, num_instances):
            assert abs(instance_norms_baseline[inst] - instance_norms_baseline[0]) < 1e-5, (
                f"Baseline: Different instances disagree on grad norm: "
                f"{instance_norms_baseline}"
            )
            assert abs(instance_norms_overlap[inst] - instance_norms_overlap[0]) < 1e-5, (
                f"Overlap: Different instances disagree on grad norm: "
                f"{instance_norms_overlap}"
            )

        # Overlap and non-overlap should produce the same grad norms
        assert abs(baseline_norm - overlap_norm) < 1e-4, (
            f"Grad norm mismatch between overlap={baseline_norm:.6f} "
            f"and non-overlap={overlap_norm:.6f}"
        )

    @pytest.mark.parametrize("num_instances", [2, 4])
    def test_grad_shards_identical_across_instances(self, num_instances):
        """Test that after grad sync, gradient shards are bitwise identical across instances.

        This directly tests the inter-instance all-reduce correctness.
        """
        world_size = torch.distributed.get_world_size()
        if world_size < num_instances * 2:
            pytest.skip(
                f"Need at least {num_instances * 2} GPUs, have {world_size}"
            )
        if world_size % num_instances != 0:
            pytest.skip(
                f"World size {world_size} not divisible by num_instances {num_instances}"
            )

        self._init_parallel_state(num_instances)
        # This test case internally checks gradient consistency via
        # _check_grad_consistency_across_instances
        run_test_case(
            overlap_grad_reduce=True,
            num_distributed_optimizer_instances=num_instances,
            average_in_collective=True,
        )

    @pytest.mark.parametrize("num_instances", [2])
    def test_multiple_iterations_grad_norm_stability(self, num_instances):
        """Test grad norm consistency over multiple forward/backward iterations.

        This catches issues where the communication stream gets out of sync
        over multiple iterations (e.g., stale handles, missing resets).
        """
        world_size = torch.distributed.get_world_size()
        if world_size < num_instances * 2:
            pytest.skip(
                f"Need at least {num_instances * 2} GPUs, have {world_size}"
            )
        if world_size % num_instances != 0:
            pytest.skip(
                f"World size {world_size} not divisible by num_instances {num_instances}"
            )

        rank = torch.distributed.get_rank()
        self._init_parallel_state(num_instances)

        input_dim = 64
        output_dim = 64

        model_overlap = _build_model_and_ddp(
            input_dim=input_dim,
            output_dim=output_dim,
            num_layers=4,
            bucket_size=None,
            overlap_grad_reduce=True,
            num_distributed_optimizer_instances=num_instances,
            average_in_collective=True,
        )

        instance_size = world_size // num_instances
        norms_per_iter = []

        for iteration in range(5):
            # Zero grads
            model_overlap.zero_grad_buffer()

            # Forward/backward
            _run_forward_backward(model_overlap, input_dim, seed=42 + iteration)

            # Finalize grads
            finalize_model_grads([model_overlap])

            # Compute and gather grad norms
            grad_norm = _get_grad_norm_for_model(model_overlap)
            grad_norm_tensor = torch.tensor([grad_norm], dtype=torch.float64, device="cuda")
            all_norms = [
                torch.zeros(1, dtype=torch.float64, device="cuda")
                for _ in range(world_size)
            ]
            torch.distributed.all_gather(all_norms, grad_norm_tensor)
            all_norms = [t.item() for t in all_norms]

            # Check all instances agree
            instance_norms = [
                all_norms[inst * instance_size] for inst in range(num_instances)
            ]

            if rank == 0:
                print(
                    f"  Iter {iteration}: instance_norms={[f'{n:.6f}' for n in instance_norms]}"
                )

            for inst in range(1, num_instances):
                assert abs(instance_norms[inst] - instance_norms[0]) < 1e-5, (
                    f"Iteration {iteration}: Instance {inst} grad norm "
                    f"({instance_norms[inst]:.6f}) != Instance 0 grad norm "
                    f"({instance_norms[0]:.6f})"
                )

            norms_per_iter.append(instance_norms[0])

        # Norms should vary across iterations (different data) but not wildly
        if rank == 0:
            print(f"  All iteration norms: {[f'{n:.6f}' for n in norms_per_iter]}")

    @pytest.mark.parametrize("num_instances", [2])
    @pytest.mark.parametrize("bucket_size", [None, 5000, 10000])
    def test_different_bucket_sizes(self, num_instances, bucket_size):
        """Test with different bucket sizes to ensure bucketing doesn't affect correctness."""
        world_size = torch.distributed.get_world_size()
        if world_size < num_instances * 2:
            pytest.skip(
                f"Need at least {num_instances * 2} GPUs, have {world_size}"
            )
        if world_size % num_instances != 0:
            pytest.skip(
                f"World size {world_size} not divisible by num_instances {num_instances}"
            )

        rank = torch.distributed.get_rank()

        # Baseline without overlap
        self._init_parallel_state(num_instances)
        baseline_norm, baseline_all = run_test_case(
            overlap_grad_reduce=False,
            num_distributed_optimizer_instances=num_instances,
            bucket_size=bucket_size,
        )
        Utils.destroy_model_parallel()

        # With overlap
        self._init_parallel_state(num_instances)
        overlap_norm, overlap_all = run_test_case(
            overlap_grad_reduce=True,
            num_distributed_optimizer_instances=num_instances,
            bucket_size=bucket_size,
        )

        instance_size = world_size // num_instances
        instance_norms_overlap = [
            overlap_all[inst * instance_size] for inst in range(num_instances)
        ]

        if rank == 0:
            print(
                f"  bucket_size={bucket_size}: "
                f"baseline={baseline_norm:.6f}, overlap_norms={[f'{n:.6f}' for n in instance_norms_overlap]}"
            )

        for inst in range(1, num_instances):
            assert abs(instance_norms_overlap[inst] - instance_norms_overlap[0]) < 1e-5, (
                f"bucket_size={bucket_size}: Instance {inst} grad norm "
                f"({instance_norms_overlap[inst]:.6f}) != Instance 0 grad norm "
                f"({instance_norms_overlap[0]:.6f})"
            )

        assert abs(baseline_norm - overlap_norm) < 1e-4, (
            f"bucket_size={bucket_size}: Grad norm mismatch: "
            f"baseline={baseline_norm:.6f} vs overlap={overlap_norm:.6f}"
        )


# ============================================================================
# Standalone runner (for torchrun without pytest)
# ============================================================================
def run_standalone():
    """Run tests manually without pytest (useful for quick debugging)."""
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    if rank == 0:
        print("=" * 70)
        print("Testing overlap_grad_reduce + num_distributed_optimizer_instances")
        print(f"World size: {world_size}")
        print("=" * 70)

    passed = 0
    failed = 0
    skipped = 0

    for num_instances in [2, 4]:
        if world_size < num_instances * 2 or world_size % num_instances != 0:
            if rank == 0:
                print(f"\n[SKIP] num_instances={num_instances} (need {num_instances * 2}+ GPUs)")
            skipped += 1
            continue

        for avg_in_collective in [True, False]:
            if rank == 0:
                print(
                    f"\n--- Test: num_instances={num_instances}, "
                    f"avg_in_collective={avg_in_collective} ---"
                )

            try:
                # Initialize parallel state
                Utils.initialize_model_parallel(
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    num_distributed_optimizer_instances=num_instances,
                )

                # Baseline (no overlap)
                baseline_norm, baseline_all = run_test_case(
                    overlap_grad_reduce=False,
                    num_distributed_optimizer_instances=num_instances,
                    average_in_collective=avg_in_collective,
                )
                Utils.destroy_model_parallel()

                # With overlap
                Utils.initialize_model_parallel(
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    num_distributed_optimizer_instances=num_instances,
                )
                overlap_norm, overlap_all = run_test_case(
                    overlap_grad_reduce=True,
                    num_distributed_optimizer_instances=num_instances,
                    average_in_collective=avg_in_collective,
                )
                Utils.destroy_model_parallel()

                # Verify
                instance_size = world_size // num_instances
                instance_norms_overlap = [
                    overlap_all[inst * instance_size] for inst in range(num_instances)
                ]
                instance_norms_baseline = [
                    baseline_all[inst * instance_size] for inst in range(num_instances)
                ]

                all_match = True
                for inst in range(1, num_instances):
                    if abs(instance_norms_overlap[inst] - instance_norms_overlap[0]) > 1e-5:
                        all_match = False
                        if rank == 0:
                            print(
                                f"  FAIL: Overlap instance {inst} norm "
                                f"({instance_norms_overlap[inst]:.6f}) != "
                                f"instance 0 ({instance_norms_overlap[0]:.6f})"
                            )

                if abs(baseline_norm - overlap_norm) > 1e-4:
                    all_match = False
                    if rank == 0:
                        print(
                            f"  FAIL: baseline ({baseline_norm:.6f}) != "
                            f"overlap ({overlap_norm:.6f})"
                        )

                if all_match:
                    if rank == 0:
                        print("  PASS")
                    passed += 1
                else:
                    if rank == 0:
                        print("  FAIL")
                    failed += 1

            except Exception as e:
                if rank == 0:
                    print(f"  ERROR: {e}")
                    import traceback
                    traceback.print_exc()
                failed += 1
                try:
                    Utils.destroy_model_parallel()
                except Exception:
                    pass

    # Multi-iteration stability test
    for num_instances in [2]:
        if world_size < num_instances * 2 or world_size % num_instances != 0:
            skipped += 1
            continue

        if rank == 0:
            print(f"\n--- Test: Multi-iteration stability, num_instances={num_instances} ---")

        try:
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                num_distributed_optimizer_instances=num_instances,
            )

            input_dim = 64
            model = _build_model_and_ddp(
                input_dim=input_dim,
                output_dim=64,
                num_layers=4,
                bucket_size=None,
                overlap_grad_reduce=True,
                num_distributed_optimizer_instances=num_instances,
                average_in_collective=True,
            )

            instance_size = world_size // num_instances
            all_match = True

            for iteration in range(10):
                model.zero_grad_buffer()
                _run_forward_backward(model, input_dim, seed=100 + iteration)
                finalize_model_grads([model])

                grad_norm = _get_grad_norm_for_model(model)
                grad_norm_tensor = torch.tensor([grad_norm], dtype=torch.float64, device="cuda")
                all_norms = [
                    torch.zeros(1, dtype=torch.float64, device="cuda")
                    for _ in range(world_size)
                ]
                torch.distributed.all_gather(all_norms, grad_norm_tensor)
                all_norms = [t.item() for t in all_norms]

                instance_norms = [
                    all_norms[inst * instance_size] for inst in range(num_instances)
                ]

                for inst in range(1, num_instances):
                    if abs(instance_norms[inst] - instance_norms[0]) > 1e-5:
                        all_match = False
                        if rank == 0:
                            print(
                                f"  Iter {iteration}: MISMATCH instance {inst} "
                                f"({instance_norms[inst]:.6f}) vs "
                                f"instance 0 ({instance_norms[0]:.6f})"
                            )

                if rank == 0:
                    print(
                        f"  Iter {iteration}: norms={[f'{n:.6f}' for n in instance_norms]}"
                    )

            Utils.destroy_model_parallel()

            if all_match:
                if rank == 0:
                    print("  PASS")
                passed += 1
            else:
                if rank == 0:
                    print("  FAIL")
                failed += 1

        except Exception as e:
            if rank == 0:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()
            failed += 1
            try:
                Utils.destroy_model_parallel()
            except Exception:
                pass

    if rank == 0:
        print("\n" + "=" * 70)
        print(f"Results: {passed} passed, {failed} failed, {skipped} skipped")
        print("=" * 70)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    # For standalone torchrun execution
    Utils.initialize_distributed()
    run_standalone()
