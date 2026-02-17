# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Utilities for transformer layers."""
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple, Union

import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedStateDict, StateDict
from megatron.core.jit import jit_fuser
from megatron.core.utils import (
    get_pg_rank,
    get_tensor_model_parallel_group_if_none,
    make_sharded_tensor_for_checkpoint,
    make_tp_sharded_tensor_for_checkpoint,
)

if TYPE_CHECKING:
    from megatron.core.transformer import TransformerConfig

# GPT logging
_GPT_LAYER_WISE_LOGGING_TRACKER = {}
_GPT_PARAM_LOGGING_TRACKER = {}
_GPT_LOGGING_ENABLED = False  # Global flag to control logging collection


def is_gpt_logging_enabled():
    """Check if GPT logging collection is enabled for current iteration."""
    global _GPT_LOGGING_ENABLED
    return _GPT_LOGGING_ENABLED


def set_gpt_logging_enabled(enabled: bool):
    """Enable or disable GPT logging collection for current iteration.
    
    Call this at the start of train_step based on iteration % log_interval == 0.
    This prevents collecting statistics on every micro batch, only on iterations
    where we actually need to log.
    """
    global _GPT_LOGGING_ENABLED
    _GPT_LOGGING_ENABLED = enabled


def get_gpt_layer_wise_logging_tracker():
    """Return the gpt layer wise tracker."""
    global _GPT_LAYER_WISE_LOGGING_TRACKER
    return _GPT_LAYER_WISE_LOGGING_TRACKER


def get_gpt_param_logging_tracker():
    """Return the gpt parameter logging tracker."""
    global _GPT_PARAM_LOGGING_TRACKER
    return _GPT_PARAM_LOGGING_TRACKER


def should_log_hidden_state(log_hidden_states: Optional[List[str]],
                            name: str) -> bool:
    """Check if a hidden state should be logged.

    Args:
        log_hidden_states: List of names to log, can include patterns like "attention::linear_q"
        name: The name to check, can be a simple name or a pattern like "attention::linear_q"

    Returns:
        True if the name should be logged
    """
    if log_hidden_states is None:
        return False
    # Check exact match
    if name in log_hidden_states:
        return True
    # Check if any pattern matches the name
    # Support both "attention::linear_q" and "linear_q" patterns
    for pattern in log_hidden_states:
        if pattern == name:
            return True
        # If pattern has "::", check if it matches the name
        if "::" in pattern:
            if pattern == name:
                return True
            # Extract the suffix after "::"
            pattern_suffix = pattern.split("::")[-1]
            if "::" in name:
                name_suffix = name.split("::")[-1]
                if pattern_suffix == name_suffix:
                    return True
        # If name has "::", check if pattern matches the suffix
        elif "::" in name:
            name_suffix = name.split("::")[-1]
            if pattern == name_suffix:
                return True
    return False


def save_to_hidden_states_tracker(
    name: str,
    hidden_states: torch.Tensor,
    layer_number: int,
    num_layers: int,
    reduce_group: torch.distributed.ProcessGroup = None,
    avg_group: torch.distributed.ProcessGroup = None,
):
    """Save the mean and std of hidden states for logging.
    Args:
        name (str): The name of the hidden states.
        hidden_states (torch.Tensor): The hidden states tensor.
        layer_number (int): Layer index of the loss.
        num_layers (int): The number of total layers.
        reduce_group (torch.distributed.ProcessGroup): The group for reducing the loss.
        avg_group (torch.distributed.ProcessGroup): The group for averaging the loss.
    """
    # Skip if logging is not enabled for current iteration (performance optimization)
    if not is_gpt_logging_enabled():
        return

    # Skip hidden states logging if layer_number is None.
    if layer_number is None:
        return

    tracker = get_gpt_layer_wise_logging_tracker()
    if name not in tracker:
        tracker[name] = {}
        tracker[name]["mean"] = torch.zeros(num_layers + 2,
                                            device=hidden_states.device)
        tracker[name]["std"] = torch.zeros(num_layers + 2,
                                           device=hidden_states.device)
        tracker[name]["rms"] = torch.zeros(num_layers + 2,
                                           device=hidden_states.device)
        tracker[name]["l1"] = torch.zeros(num_layers + 2,
                                          device=hidden_states.device)
        tracker[name]["absmax"] = torch.zeros(num_layers + 2,
                                              device=hidden_states.device)
        tracker[name]["num_micro_batches"] = torch.zeros(
            num_layers + 2, device=hidden_states.device)

    # Aggregate the values for the layer.
    d_hidden_states = hidden_states.detach()
    tracker[name]["mean"][layer_number] += d_hidden_states.mean()
    tracker[name]["std"][layer_number] += d_hidden_states.std(dim=-1).mean()
    # RMS: root mean square
    tracker[name]["rms"][layer_number] += torch.sqrt(
        (d_hidden_states**2).mean())
    # L1: mean absolute value (μP coord check standard metric)
    tracker[name]["l1"][layer_number] += d_hidden_states.abs().mean()
    # Absmax: max of absolute values (take max across micro-batches)
    current_absmax = d_hidden_states.abs().max()
    tracker[name]["absmax"][layer_number] = torch.max(
        tracker[name]["absmax"][layer_number], current_absmax)
    tracker[name]["num_micro_batches"][layer_number] += 1
    tracker[name]["reduce_group"] = reduce_group
    tracker[name]["avg_group"] = avg_group


def clear_hidden_states_tracker():
    """Clear the hidden states metrics."""
    tracker = get_gpt_layer_wise_logging_tracker()
    for name in tracker:
        tracker[name]["mean"].zero_()
        tracker[name]["std"].zero_()
        tracker[name]["rms"].zero_()
        tracker[name]["l1"].zero_()
        tracker[name]["absmax"].zero_()
        tracker[name]["num_micro_batches"].zero_()
        tracker[name]["reduce_group"] = None
        tracker[name]["avg_group"] = None


def reduce_hidden_states_tracker_across_ranks(
        value_names: Optional[List[str]] = None,
        track_names: Optional[List[str]] = None):
    """Collect and reduce the hidden states across ranks."""
    from megatron.core import parallel_state
    tracker = get_gpt_layer_wise_logging_tracker()
    if track_names is None:
        track_names = tracker.keys()
    if value_names is None:
        value_names = ['mean', 'std', 'rms', 'l1', 'absmax']
    for name in track_names:
        for value_name in value_names:
            if value_name not in tracker[name]:
                continue
            values = tracker[name][value_name]
            # For absmax, use MAX reduce operation
            if value_name == 'absmax':
                # Collect across PP using MAX.
                torch.distributed.all_reduce(
                    values,
                    group=parallel_state.get_pipeline_model_parallel_group(),
                    op=torch.distributed.ReduceOp.MAX)
                # Reduce across ranks using MAX.
                if tracker[name].get('reduce_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name].get('reduce_group'),
                        op=torch.distributed.ReduceOp.MAX)
                if tracker[name].get('avg_group') is not None:
                    torch.distributed.all_reduce(
                        values,
                        group=tracker[name]['avg_group'],
                        op=torch.distributed.ReduceOp.MAX)
            else:
                # Collect aux losses across PP.
                torch.distributed.all_reduce(
                    values,
                    group=parallel_state.get_pipeline_model_parallel_group())
                # Reduce aux losses across ranks.
                if tracker[name].get('reduce_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name].get('reduce_group'))
                if tracker[name].get('avg_group') is not None:
                    torch.distributed.all_reduce(values,
                                                 group=tracker[name]['avg_group'],
                                                 op=torch.distributed.ReduceOp.AVG)


def track_gpt_metrics(
    iteration: int,
    writer,
    wandb_writer=None,
    per_layer_logging=False,
    force_initialize: bool = False,
    track_names: Optional[List[str]] = None,
    num_layers: Optional[int] = None,
):
    """Track the GPT metrics for logging."""
    value_names = ["std", "mean", "rms", "l1", "absmax"]

    # hidden states logging
    tracker = get_gpt_layer_wise_logging_tracker()
    # Initialize the tracker if force_initialize is True
    if force_initialize:
        if track_names is not None:
            for key in track_names:
                if key not in tracker:
                    tracker[key] = {
                        vn: torch.zeros(num_layers + 2, device="cuda")
                        for vn in value_names
                    }
                    tracker[key]["num_micro_batches"] = torch.zeros(
                        num_layers + 2, device="cuda")
                    tracker[key]["reduce_group"] = None
                    tracker[key]["avg_group"] = None
    reduce_hidden_states_tracker_across_ranks(value_names, track_names)

    # only the last rank have a writer
    if writer is not None:
        value_tensors = {
            k: {
                vn: v[vn].float()
                for vn in value_names if vn in v
            }
            for k, v in tracker.items()
        }
        for name, tensor_dict in value_tensors.items():

            # currently when using add_scalars,
            # torch.utils.add_scalars makes each timer its own run, which
            # polutes the runs list, so we just add each as a scalar
            total_scale = tracker[name]['num_micro_batches'].sum()
            if total_scale == 0:
                continue  # Skip logging if no data was collected
            for vn, tensor in tensor_dict.items():
                # absmax is already the max value, no need to divide by scale
                if vn == 'absmax':
                    writer.add_scalar(f"hidden-states-{vn}/{name}",
                                      tensor.max(), iteration)
                else:
                    writer.add_scalar(f"hidden-states-{vn}/{name}",
                                      tensor.sum() / total_scale, iteration)
                if per_layer_logging:
                    for i, val in enumerate(tensor.tolist()):
                        layer_scale = tracker[name]['num_micro_batches'][
                            i].item()
                        if layer_scale == 0:
                            continue
                        # absmax doesn't need to be divided by layer_scale
                        if vn == 'absmax':
                            writer.add_scalar(f"hidden-states-{vn}/_layer_{i:02d}_{name}",
                                              val, iteration)
                        else:
                            writer.add_scalar(f"hidden-states-{vn}/_layer_{i:02d}_{name}",
                                              val / layer_scale, iteration)

            # W&B logging lacks support for logging multiple scalars simultaneously.
            # As a workaround, we log each scalar individually first, then we can create
            # a custom panel to manually group them to a single plot.
            if wandb_writer:
                for vn, tensor in tensor_dict.items():
                    # absmax is already the max value, no need to divide by scale
                    if vn == 'absmax':
                        wandb_writer.log(
                            {f"hidden-states-{vn}/{name}": tensor.max()},
                            iteration)
                    else:
                        wandb_writer.log(
                            {f"hidden-states-{vn}/{name}": tensor.sum() / total_scale},
                            iteration)
                    if per_layer_logging:
                        if vn == 'absmax':
                            wandb_writer.log(
                                {
                                    f"hidden-states-{vn}/_layer_{i:02d}_{name}": val
                                    for i, (val, nmb) in enumerate(
                                        zip(
                                            tensor.tolist(), tracker[name]
                                            ['num_micro_batches'].tolist()))
                                    if nmb > 0
                                },
                                iteration,
                            )
                        else:
                            wandb_writer.log(
                                {
                                    f"hidden-states-{vn}/_layer_{i:02d}_{name}": val / nmb
                                    for i, (val, nmb) in enumerate(
                                        zip(
                                            tensor.tolist(), tracker[name]
                                            ['num_micro_batches'].tolist()))
                                    if nmb > 0
                                },
                            iteration,
                        )

    clear_hidden_states_tracker()


def should_log_param(log_params: Optional[List[str]], name: str) -> bool:
    """Check if a parameter should be logged.

    Args:
        log_params: List of names to log, can include patterns like "attention::linear_qkv"
        name: The name to check, can be a simple name or a pattern like "attention::linear_qkv"

    Returns:
        True if the parameter should be logged
    """
    if log_params is None:
        return False
    # Check exact match
    if name in log_params:
        return True
    # Check if any pattern matches the name
    # Support both "attention::linear_qkv" and "linear_qkv" patterns
    for pattern in log_params:
        if pattern == name:
            return True
        # If pattern has "::", check if it matches the name
        if "::" in pattern:
            if pattern == name:
                return True
            # Extract the suffix after "::"
            pattern_suffix = pattern.split("::")[-1]
            if "::" in name:
                name_suffix = name.split("::")[-1]
                if pattern_suffix == name_suffix:
                    return True
        # If name has "::", check if pattern matches the suffix
        elif "::" in name:
            name_suffix = name.split("::")[-1]
            if pattern == name_suffix:
                return True
    return False


def save_to_param_tracker(
    name: str,
    param: torch.Tensor,
    layer_number: int,
    num_layers: int,
    reduce_group: torch.distributed.ProcessGroup = None,
    avg_group: torch.distributed.ProcessGroup = None,
):
    """Save the mean, std, rms, and absmax of parameters for logging.
    Args:
        name (str): The name of the parameter.
        param (torch.Tensor): The parameter tensor.
        layer_number (int): Layer index.
        num_layers (int): The number of total layers.
        reduce_group (torch.distributed.ProcessGroup): The group for reducing the stats.
        avg_group (torch.distributed.ProcessGroup): The group for averaging the stats.
    """
    # Skip if logging is not enabled for current iteration (performance optimization)
    if not is_gpt_logging_enabled():
        return

    # Skip parameter logging if layer_number is None.
    if layer_number is None:
        return

    tracker = get_gpt_param_logging_tracker()
    if name not in tracker:
        tracker[name] = {}
        tracker[name]["mean"] = torch.zeros(num_layers + 2,
                                            device=param.device)
        tracker[name]["std"] = torch.zeros(num_layers + 2, device=param.device)
        tracker[name]["rms"] = torch.zeros(num_layers + 2, device=param.device)
        tracker[name]["absmax"] = torch.zeros(num_layers + 2,
                                              device=param.device)
        tracker[name]["num_updates"] = torch.zeros(num_layers + 2,
                                                   device=param.device)

    # Aggregate the values for the layer.
    d_param = param.detach()
    tracker[name]["mean"][layer_number] += d_param.mean()
    tracker[name]["std"][layer_number] += d_param.std()
    # RMS: root mean square
    tracker[name]["rms"][layer_number] += torch.sqrt((d_param**2).mean())
    # absmax: absolute maximum (use torch.max to keep the max across microbatches)
    tracker[name]["absmax"][layer_number] = torch.max(
        tracker[name]["absmax"][layer_number], d_param.abs().max()
    )
    tracker[name]["num_updates"][layer_number] += 1
    tracker[name]["reduce_group"] = reduce_group
    tracker[name]["avg_group"] = avg_group


def clear_param_tracker():
    """Clear the parameter metrics."""
    tracker = get_gpt_param_logging_tracker()
    for name in tracker:
        tracker[name]["mean"].zero_()
        tracker[name]["std"].zero_()
        tracker[name]["rms"].zero_()
        tracker[name]["absmax"].zero_()
        tracker[name]["num_updates"].zero_()
        tracker[name]["reduce_group"] = None
        tracker[name]["avg_group"] = None


def reduce_param_tracker_across_ranks(value_names: Optional[List[str]] = None,
                                      track_names: Optional[List[str]] = None):
    """Collect and reduce the parameter stats across ranks."""
    from megatron.core import parallel_state
    tracker = get_gpt_param_logging_tracker()
    if track_names is None:
        track_names = tracker.keys()
    if value_names is None:
        value_names = ['mean', 'std', 'rms', 'absmax']
    for name in track_names:
        for value_name in value_names:
            if value_name not in tracker[name]:
                continue
            values = tracker[name][value_name]
            if value_name == 'absmax':
                # absmax uses MAX reduction everywhere (PP, reduce_group, avg_group)
                torch.distributed.all_reduce(
                    values,
                    group=parallel_state.get_pipeline_model_parallel_group(),
                    op=torch.distributed.ReduceOp.MAX)
                if tracker[name].get('reduce_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name].get('reduce_group'),
                        op=torch.distributed.ReduceOp.MAX)
                if tracker[name].get('avg_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name]['avg_group'],
                        op=torch.distributed.ReduceOp.MAX)
            else:
                # mean/std/rms use SUM across PP and reduce_group, AVG across avg_group
                torch.distributed.all_reduce(
                    values,
                    group=parallel_state.get_pipeline_model_parallel_group())
                if tracker[name].get('reduce_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name].get('reduce_group'))
                if tracker[name].get('avg_group') is not None:
                    torch.distributed.all_reduce(
                        values,
                        group=tracker[name]['avg_group'],
                        op=torch.distributed.ReduceOp.AVG)


def track_param_metrics(
    iteration: int,
    writer,
    wandb_writer=None,
    per_layer_logging=False,
    force_initialize: bool = False,
    track_names: Optional[List[str]] = None,
    num_layers: Optional[int] = None,
):
    """Track the parameter metrics for logging."""
    # Stats that are accumulated with += and need division by num_updates
    avg_value_names = ["mean", "std", "rms"]
    # Stats that use max-accumulation and should NOT be divided by num_updates
    max_value_names = ["absmax"]
    value_names = avg_value_names + max_value_names

    # parameter logging
    tracker = get_gpt_param_logging_tracker()
    # Initialize the tracker if force_initialize is True
    if force_initialize:
        if track_names is not None:
            for key in track_names:
                if key not in tracker:
                    tracker[key] = {
                        vn: torch.zeros(num_layers + 2, device="cuda")
                        for vn in value_names
                    }
                    tracker[key]["num_updates"] = torch.zeros(
                        num_layers + 2, device="cuda")
                    tracker[key]["reduce_group"] = None
                    tracker[key]["avg_group"] = None
    reduce_param_tracker_across_ranks(value_names, track_names)

    # only the last rank have a writer
    if writer is not None:
        value_tensors = {
            k: {
                vn: v[vn].float()
                for vn in value_names if vn in v
            }
            for k, v in tracker.items()
        }
        for name, tensor_dict in value_tensors.items():

            # currently when using add_scalars,
            # torch.utils.add_scalars makes each timer its own run, which
            # polutes the runs list, so we just add each as a scalar
            total_scale = tracker[name]['num_updates'].sum()
            if total_scale == 0:
                continue  # Skip logging if no data was collected
            for vn, tensor in tensor_dict.items():
                if vn in max_value_names:
                    # absmax: log the max across all layers (no averaging)
                    writer.add_scalar(f"param_{vn}/{name}",
                                      tensor.max().item(), iteration)
                    if per_layer_logging:
                        for i, val in enumerate(tensor.tolist()):
                            layer_scale = tracker[name]['num_updates'][i].item()
                            if layer_scale == 0:
                                continue
                            writer.add_scalar(
                                f"param_{vn}/_layer_{i:02d}_{name}",
                                val, iteration)
                else:
                    # mean/std/rms: average across microbatches
                    writer.add_scalar(f"param_{vn}/{name}",
                                      tensor.sum() / total_scale, iteration)
                    if per_layer_logging:
                        for i, val in enumerate(tensor.tolist()):
                            layer_scale = tracker[name]['num_updates'][i].item()
                            if layer_scale == 0:
                                continue
                            writer.add_scalar(
                                f"param_{vn}/_layer_{i:02d}_{name}",
                                val / layer_scale, iteration)

            # W&B logging lacks support for logging multiple scalars simultaneously.
            # As a workaround, we log each scalar individually first, then we can create
            # a custom panel to manually group them to a single plot.
            if wandb_writer:
                for vn, tensor in tensor_dict.items():
                    if vn in max_value_names:
                        wandb_writer.log(
                            {f"param_{vn}/{name}": tensor.max().item()},
                            iteration)
                        if per_layer_logging:
                            wandb_writer.log(
                                {
                                    f"param_{vn}/_layer_{i:02d}_{name}": val
                                    for i, (val, nmb) in enumerate(
                                        zip(tensor.tolist(), tracker[name]
                                            ['num_updates'].tolist()))
                                    if nmb > 0
                                },
                                iteration,
                            )
                    else:
                        wandb_writer.log(
                            {f"param_{vn}/{name}": tensor.sum() / total_scale},
                            iteration)
                        if per_layer_logging:
                            wandb_writer.log(
                                {
                                    f"param_{vn}/_layer_{i:02d}_{name}":
                                    val / nmb
                                    for i, (val, nmb) in enumerate(
                                        zip(tensor.tolist(), tracker[name]
                                            ['num_updates'].tolist()))
                                    if nmb > 0
                                },
                                iteration,
                            )

    clear_param_tracker()


# ============================================================
# Attention logits tracker (per-head max attention logits)
# ============================================================
_GPT_ATTN_LOGITS_TRACKER = {}


def get_gpt_attn_logits_tracker():
    """Return the gpt attention logits tracker."""
    global _GPT_ATTN_LOGITS_TRACKER
    return _GPT_ATTN_LOGITS_TRACKER


def save_to_attn_logits_tracker(
    name: str,
    max_logits: torch.Tensor,
    layer_number: int,
    num_layers: int,
    reduce_group: torch.distributed.ProcessGroup = None,
    avg_group: torch.distributed.ProcessGroup = None,
):
    """Save per-head max attention logits for logging.

    Args:
        name (str): The name of the attention logits entry (e.g. "attention::attn_logits").
        max_logits (torch.Tensor): Per-head max logits tensor, shape (batch_size, nheads).
        layer_number (int): Layer index (1-indexed).
        num_layers (int): The number of total layers.
        reduce_group: The group for reducing across ranks.
        avg_group: The group for averaging across ranks.
    """
    if not is_gpt_logging_enabled():
        return
    if layer_number is None:
        return

    tracker = get_gpt_attn_logits_tracker()
    if name not in tracker:
        tracker[name] = {}
        tracker[name]["max"] = torch.full(
            (num_layers + 2,), -float('inf'), device=max_logits.device)
        tracker[name]["mean"] = torch.zeros(
            num_layers + 2, device=max_logits.device)
        tracker[name]["num_micro_batches"] = torch.zeros(
            num_layers + 2, device=max_logits.device)

    d = max_logits.detach().float()
    # d shape: (batch_size, nheads)
    # max: the maximum attention logit across all batch elements and heads
    tracker[name]["max"][layer_number] = torch.max(
        tracker[name]["max"][layer_number], d.max())
    # mean: the average of per-head max logits across batch and heads
    tracker[name]["mean"][layer_number] += d.mean()
    tracker[name]["num_micro_batches"][layer_number] += 1
    tracker[name]["reduce_group"] = reduce_group
    tracker[name]["avg_group"] = avg_group


def clear_attn_logits_tracker():
    """Clear the attention logits metrics."""
    tracker = get_gpt_attn_logits_tracker()
    for name in tracker:
        tracker[name]["max"].fill_(-float('inf'))
        tracker[name]["mean"].zero_()
        tracker[name]["num_micro_batches"].zero_()
        tracker[name]["reduce_group"] = None
        tracker[name]["avg_group"] = None


def reduce_attn_logits_tracker_across_ranks(
        value_names: Optional[List[str]] = None):
    """Collect and reduce the attention logits stats across ranks."""
    from megatron.core import parallel_state
    tracker = get_gpt_attn_logits_tracker()
    if value_names is None:
        value_names = ['max', 'mean']
    for name in tracker:
        for value_name in value_names:
            if value_name not in tracker[name]:
                continue
            values = tracker[name][value_name]
            if value_name == 'max':
                # For max, use MAX reduce operation across all groups
                torch.distributed.all_reduce(
                    values,
                    group=parallel_state.get_pipeline_model_parallel_group(),
                    op=torch.distributed.ReduceOp.MAX)
                if tracker[name].get('reduce_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name].get('reduce_group'),
                        op=torch.distributed.ReduceOp.MAX)
                if tracker[name].get('avg_group') is not None:
                    torch.distributed.all_reduce(
                        values,
                        group=tracker[name]['avg_group'],
                        op=torch.distributed.ReduceOp.MAX)
            else:
                # For mean, use SUM then divide by count
                torch.distributed.all_reduce(
                    values,
                    group=parallel_state.get_pipeline_model_parallel_group())
                if tracker[name].get('reduce_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker[name].get('reduce_group'))
                if tracker[name].get('avg_group') is not None:
                    torch.distributed.all_reduce(
                        values,
                        group=tracker[name]['avg_group'],
                        op=torch.distributed.ReduceOp.AVG)


def track_attn_logits_metrics(
    iteration: int,
    writer,
    wandb_writer=None,
    per_layer_logging=False,
    force_initialize: bool = False,
    num_layers: Optional[int] = None,
):
    """Track the attention logits metrics for logging.

    Logs:
        attn-logits-max/attention::attn_logits: Max attention logit across all heads/batch (per layer)
        attn-logits-mean/attention::attn_logits: Mean of per-head max attention logits (per layer)
    """
    value_names = ["max", "mean"]
    name = "attention::attn_logits"

    tracker = get_gpt_attn_logits_tracker()
    # Initialize the tracker if force_initialize is True
    if force_initialize:
        if name not in tracker:
            tracker[name] = {
                "max": torch.full((num_layers + 2,), -float('inf'), device="cuda"),
                "mean": torch.zeros(num_layers + 2, device="cuda"),
                "num_micro_batches": torch.zeros(num_layers + 2, device="cuda"),
                "reduce_group": None,
                "avg_group": None,
            }
    reduce_attn_logits_tracker_across_ranks(value_names)

    # only the last rank have a writer
    if writer is not None:
        for vn in value_names:
            if name not in tracker or vn not in tracker[name]:
                continue
            tensor = tracker[name][vn].float()
            total_scale = tracker[name]['num_micro_batches'].sum()

            if vn == 'max':
                # max is already the max value, no need to divide by scale
                writer.add_scalar(f"attn-logits-{vn}/{name}",
                                  tensor.max(), iteration)
            else:
                if total_scale > 0:
                    writer.add_scalar(f"attn-logits-{vn}/{name}",
                                      tensor.sum() / total_scale, iteration)

            if per_layer_logging:
                for i, val in enumerate(tensor.tolist()):
                    layer_scale = tracker[name]['num_micro_batches'][i].item()
                    if layer_scale == 0:
                        continue
                    if vn == 'max':
                        writer.add_scalar(
                            f"attn-logits-{vn}/_layer_{i:02d}_{name}",
                            val, iteration)
                    else:
                        writer.add_scalar(
                            f"attn-logits-{vn}/_layer_{i:02d}_{name}",
                            val / layer_scale, iteration)

            # W&B logging
            if wandb_writer:
                if vn == 'max':
                    wandb_writer.log(
                        {f"attn-logits-{vn}/{name}": tensor.max()},
                        iteration)
                else:
                    if total_scale > 0:
                        wandb_writer.log(
                            {f"attn-logits-{vn}/{name}": tensor.sum() / total_scale},
                            iteration)
                if per_layer_logging:
                    if vn == 'max':
                        wandb_writer.log(
                            {
                                f"attn-logits-{vn}/_layer_{i:02d}_{name}": val
                                for i, (val, nmb) in enumerate(
                                    zip(tensor.tolist(),
                                        tracker[name]['num_micro_batches'].tolist()))
                                if nmb > 0
                            },
                            iteration,
                        )
                    else:
                        wandb_writer.log(
                            {
                                f"attn-logits-{vn}/_layer_{i:02d}_{name}": val / nmb
                                for i, (val, nmb) in enumerate(
                                    zip(tensor.tolist(),
                                        tracker[name]['num_micro_batches'].tolist()))
                                if nmb > 0
                            },
                            iteration,
                        )

    clear_attn_logits_tracker()


# ============================================================
# Output logits z-loss tracker (z-loss style logit statistics)
# ============================================================
_GPT_LOGITS_Z_TRACKER = {}


def get_gpt_logits_z_tracker():
    """Return the gpt logits z-loss tracker."""
    global _GPT_LOGITS_Z_TRACKER
    return _GPT_LOGITS_Z_TRACKER


def save_to_logits_z_tracker(
    logits: torch.Tensor,
):
    """Compute and save z-loss style statistics for output logits.

    Computes three cheap statistics on the output logits [s, b, V]:
      - z_loss:  mean(logsumexp(logits, dim=-1) ** 2)  -- the z-loss metric
      - logsumexp_mean: mean(logsumexp(logits, dim=-1)) -- avg log-partition
      - logits_absmax: max(|logits|)                    -- max absolute logit

    Memory-efficient: uses chunked logsumexp along seq dim to avoid
    materializing a full float32 copy of the logits tensor.
    Peak extra memory ~ _CHUNK * batch * vocab * 4 bytes (e.g. ~200 MB).
    Only runs on the last PP stage (where logits exist).
    """
    if not is_gpt_logging_enabled():
        return

    tracker = get_gpt_logits_z_tracker()
    d = logits.detach()  # keep original dtype (bf16), no copy

    # ---- absmax: O(1) extra memory (scalar reductions, no intermediate tensor) ----
    absmax_val = max(abs(d.max().item()), abs(d.min().item()))

    # ---- z-loss via chunked logsumexp ----
    # Process _CHUNK seq positions at a time to avoid OOM from full float32 copy.
    _CHUNK = 8
    seq_len = d.shape[0]
    z_sq_accum = 0.0
    z_accum = 0.0
    n_tokens = 0

    for s in range(0, seq_len, _CHUNK):
        chunk = d[s : s + _CHUNK]           # view in bf16, no copy
        log_z = torch.logsumexp(chunk.float(), dim=-1)  # [chunk, b] in fp32
        z_sq_accum += (log_z ** 2).sum().item()
        z_accum += log_z.sum().item()
        n_tokens += log_z.numel()
        del log_z

    # ---- accumulate into tracker ----
    if "z_loss_sum" not in tracker:
        tracker["z_loss_sum"] = torch.zeros(1, device=logits.device)
        tracker["logsumexp_mean_sum"] = torch.zeros(1, device=logits.device)
        tracker["logits_absmax"] = torch.zeros(1, device=logits.device)
        tracker["num_micro_batches"] = torch.zeros(1, device=logits.device)

    tracker["z_loss_sum"] += z_sq_accum / n_tokens
    tracker["logsumexp_mean_sum"] += z_accum / n_tokens
    tracker["logits_absmax"][0] = max(tracker["logits_absmax"].item(), absmax_val)
    tracker["num_micro_batches"] += 1


def clear_logits_z_tracker():
    """Clear the logits z-loss tracker."""
    tracker = get_gpt_logits_z_tracker()
    for key in list(tracker.keys()):
        if isinstance(tracker[key], torch.Tensor):
            tracker[key].zero_()


def reduce_logits_z_tracker_across_ranks():
    """Reduce logits z-loss stats across PP ranks.

    Only the last PP stage has data; use SUM for accumulated values
    and MAX for absmax so all ranks see the correct result.
    """
    from megatron.core import parallel_state
    tracker = get_gpt_logits_z_tracker()
    if "z_loss_sum" not in tracker:
        return
    # SUM across PP for accumulated stats (only last PP stage has non-zero)
    for key in ["z_loss_sum", "logsumexp_mean_sum", "num_micro_batches"]:
        torch.distributed.all_reduce(
            tracker[key],
            group=parallel_state.get_pipeline_model_parallel_group())
    # MAX across PP for absmax
    torch.distributed.all_reduce(
        tracker["logits_absmax"],
        group=parallel_state.get_pipeline_model_parallel_group(),
        op=torch.distributed.ReduceOp.MAX)


def track_logits_z_metrics(
    iteration: int,
    writer,
    wandb_writer=None,
):
    """Log z-loss style logit statistics to TensorBoard / W&B.

    Logged keys:
        logits-z/z_loss          -- mean(logsumexp^2), the z-loss value
        logits-z/logsumexp_mean  -- mean(logsumexp), avg log-partition
        logits-z/absmax          -- max |logit|
    """
    tracker = get_gpt_logits_z_tracker()
    # Initialize tracker on ranks that have no data (non-last PP stages)
    if "z_loss_sum" not in tracker:
        tracker["z_loss_sum"] = torch.zeros(1, device="cuda")
        tracker["logsumexp_mean_sum"] = torch.zeros(1, device="cuda")
        tracker["logits_absmax"] = torch.zeros(1, device="cuda")
        tracker["num_micro_batches"] = torch.zeros(1, device="cuda")

    reduce_logits_z_tracker_across_ranks()

    if writer is not None:
        n = tracker["num_micro_batches"].item()
        if n > 0:
            z_loss = (tracker["z_loss_sum"] / n).item()
            lse_mean = (tracker["logsumexp_mean_sum"] / n).item()
            absmax = tracker["logits_absmax"].item()

            writer.add_scalar("logits-z/z_loss", z_loss, iteration)
            writer.add_scalar("logits-z/logsumexp_mean", lse_mean, iteration)
            writer.add_scalar("logits-z/absmax", absmax, iteration)

            if wandb_writer:
                wandb_writer.log({
                    "logits-z/z_loss": z_loss,
                    "logits-z/logsumexp_mean": lse_mean,
                    "logits-z/absmax": absmax,
                }, iteration)

    clear_logits_z_tracker()


def get_linear_layer(rows, columns, init_method, perform_initialization=True):
    """Simple linear layer with weight initialization."""
    layer = torch.nn.Linear(rows, columns)
    if perform_initialization:  # Take from modelparallel config
        init_method(layer.weight)
    with torch.no_grad():
        layer.bias.zero_()
    return layer


def get_default_causal_mask(sq: int) -> torch.Tensor:
    """Return the causal upper triangular mask for softmax input."""
    return torch.triu(torch.ones(sq, sq, device="cuda"), diagonal=1).bool()


def get_sliding_window_causal_mask(sq, skv, window_size):
    """Create the equivalent attention mask for SWA in [sq, skv] shape"""
    m = torch.ones(sq, skv, dtype=torch.bool, device="cuda")
    mu = torch.triu(m, diagonal=skv - sq - window_size[0])
    ml = torch.tril(mu, diagonal=skv - sq + window_size[1])
    ml = ~ml

    return ml


# pylint: disable=missing-function-docstring
def attention_mask_func(attention_scores, attention_mask):
    attention_scores.masked_fill_(attention_mask, -10000.0)
    return attention_scores


@jit_fuser
def gelu_impl(x):
    """OpenAI's gelu implementation."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)))


# pylint: disable=missing-function-docstring
def openai_gelu(x):
    return gelu_impl(x)


# This is actually Python equivalent of torch.nn.functional.gelu(), also with
# type hints for ONNX exporter
# pylint: disable=missing-function-docstring
@jit_fuser
def erf_gelu(x):
    return (
        x * 0.5 * (torch.erf(x / 1.41421).to(dtype=x.dtype) + torch.ones_like(x).to(dtype=x.dtype))
    )


def make_sharded_tensors_for_checkpoint(
    state_dict: StateDict,
    prefix: str,
    tensor_parallel_layers_axis_map: Optional[Dict[str, int]] = None,
    sharded_offsets: Iterable[Tuple[int, int, int]] = (),
    extra_state_suffix: str = '_extra_state',
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """Wraps tensors from transformer layers with ShardedTensor or ShardedObject.

    For a given `state_dict`, wraps:
    - all _extra_states with ShardedObject
    - all tensors specified in tensor_parallel_layers_axis_map with TP and DP sharded ShardedTensor
    - other values with DP sharded ShardedTensor

    Args:
        state_dict (StateDict): state_dict to convert
        prefix (str): prefix appended to keys in final state dict
        tensor_parallel_layers_axis_map (Dict[str, int], optional): dict mapping layer
            names to the axis for TP sharding
        sharded_offsets (Iterable[Tuple[int, int, int]], optional): sharding already
            applied (e.g. PP related), passed along to ShardedTensor
        extra_state_suffix (str, default = '_extra_state'): layers with this
            suffix will be wrapped with ShardedObject instead of ShardedTensor.
        tp_group (Optional[torch.distributed.ProcessGroup], optional): tensor parallel group.
            If None, defaults to parallel_state.get_tensor_model_parallel_group()
        dp_cp_group (Optional[torch.distributed.ProcessGroup], optional): data parallel group
            with context parallel. If None, defaults to
            parallel_state.get_data_parallel_group(with_context_parallel=True)

    """

    if tensor_parallel_layers_axis_map is None:
        tensor_parallel_layers_axis_map = {}

    if tp_group is None and dp_cp_group is None:
        tp_group = get_tensor_model_parallel_group_if_none(tp_group)
        dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)

    sharded_state_dict = {}
    for layer_name in state_dict.keys():
        tensor = state_dict[layer_name]
        layer_key = f'{prefix}{layer_name}'

        if layer_name.endswith(extra_state_suffix):
            # Compute replica_id when groups are provided
            replica_id = (0, get_pg_rank(tp_group), get_pg_rank(dp_cp_group))

            sharded_state_dict[layer_key] = make_sharded_object_for_checkpoint(
                tensor, layer_key, sharded_offsets, replica_id=replica_id
            )

        elif layer_name in tensor_parallel_layers_axis_map:
            tp_axis = tensor_parallel_layers_axis_map[layer_name]
            sharded_state_dict[layer_key] = make_tp_sharded_tensor_for_checkpoint(
                tensor,
                layer_key,
                tp_axis,
                prepend_offsets=sharded_offsets,
                tp_group=tp_group,
                dp_cp_group=dp_cp_group,
            )

        else:
            sharded_state_dict[layer_key] = make_sharded_tensor_for_checkpoint(
                tensor,
                layer_key,
                prepend_offsets=sharded_offsets,
                tp_group=tp_group,
                dp_cp_group=dp_cp_group,
            )

    return sharded_state_dict


def make_sharded_object_for_checkpoint(
    obj: Any,
    key: str,
    sharded_offsets: Iterable[Tuple[int, int, int]] = (),
    replica_id: Union[None, int, Tuple[int, ...]] = None,
    **kwargs,
):
    """Helper for instantiating a non-sharded ShardedObject (replicated across TP and DP group).

    Args:
        obj (object): any object to be sharded
        key (str): unique identifier of the object
        sharded_offsets (Iterable[Tuple[int, int, int]]): offsets normally
            prepended to ShardedTensors, will be used as global offsets for
            ShardedObject
        replica_id (Union[None, int, Tuple[int, ...]]): replica id
    """
    if replica_id is None:
        replica_id = (
            0,
            parallel_state.get_tensor_model_parallel_rank(),
            parallel_state.get_data_parallel_rank(with_context_parallel=True),
        )

    return ShardedObject(key, obj, *_get_extra_state_offsets(sharded_offsets), replica_id, **kwargs)


def _get_extra_state_offsets(
    sharded_offsets: Iterable[Tuple[int, int, int]]
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Turns ShardedTensor offsets into offsets suitable for ShardedObject."""
    if sharded_offsets:
        sharded_offsets = sorted(sharded_offsets, key=itemgetter(0))  # sort by axis
        axis, extra_state_offset, extra_state_shape = zip(*sharded_offsets)
        assert list(axis) == list(
            range(len(axis))
        ), f'Expected contiguous axis for offsets: {sharded_offsets}'
    else:
        extra_state_shape = (1,)
        extra_state_offset = (0,)
    return extra_state_shape, extra_state_offset


def ensure_metadata_has_dp_cp_group(metadata: Optional[dict]) -> dict:
    """Ensure `metadata` is a dict containing `dp_cp_group` entry.

    If `metadata` is None, a new dict is returned with `dp_cp_group` set.
    If `metadata` is a dict and missing `dp_cp_group`, it is updated in-place.
    Otherwise, asserts that `dp_cp_group` exists.
    """
    if metadata is None:
        return {'dp_cp_group': parallel_state.get_data_parallel_group(with_context_parallel=True)}
    assert isinstance(metadata, dict), "metadata must be a dict with dp_cp_group as key"
    if 'dp_cp_group' not in metadata:
        metadata['dp_cp_group'] = parallel_state.get_data_parallel_group(with_context_parallel=True)
    return metadata


def sharded_state_dict_default(
    module: torch.nn.Module,
    prefix: str = '',
    sharded_offsets: Tuple[Tuple[int, int, int]] = (),
    metadata: Optional[dict] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> ShardedStateDict:
    """Provides implementation for sharded_state_dict method for non-MegatronModules.

    Tries to call `module.sharded_state_dict` when possible,
    otherwise uses regular state dict and assumes tensors are replicated across TP and DP.

    `keep_vars=True` is passed to module.state_dict so that optimizer states
    can be sharded later on.

    Args:
        module (torch.nn.Module): module which sharded state dict we want to obtain
        prefix (str): prefix for the state dict keys
        sharded_offsets (Tuple[Tuple[int, int, int]], optional): sharding already
            applied (e.g. PP related) by sup-modules. Passed along to ShardedTensor
        metadata (dict, optional): metadata passed to module sharded_state_dict method
        tp_group (Optional[torch.distributed.ProcessGroup], optional): tensor parallel group.
            If None, defaults to parallel_state.get_tensor_model_parallel_group()

    Returns:
        dict: dictionary of state dict keys mapped to ShardedTensors
    """

    # Guard for cases metadata is not provided
    metadata = ensure_metadata_has_dp_cp_group(metadata)

    if hasattr(module, 'sharded_state_dict'):
        module_sharded_sd = module.sharded_state_dict(
            prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
        )
    else:
        module_sd = module.state_dict(prefix='', keep_vars=True)
        module_sharded_sd = make_sharded_tensors_for_checkpoint(
            module_sd,
            prefix,
            {},
            sharded_offsets,
            tp_group=tp_group,
            dp_cp_group=metadata['dp_cp_group'],
        )
    return module_sharded_sd


# Initialize cache for sequence parallel modules
_sequence_parallel_attr_cache = None


def _init_sequence_parallel_cache(model, exclude_modules):
    """
    Initialize the cache of modules with sequence parallel attributes.
    Only needs to be called once, subsequent calls have no effect.

    Args:
        model: model to change sequence parallelism attributes
        exclude_modules: Modules to exclude from changing sequence parallelism
    """
    global _sequence_parallel_attr_cache
    model_id = id(model)
    if _sequence_parallel_attr_cache is not None and model_id in _sequence_parallel_attr_cache:
        return  # Cache already initialized

    # Attributes for sequence parallel
    sequence_parallel_attrs = [
        "sequence_parallel",
        "scatter_to_sequence_parallel",
        "reduce_scatter_embeddings",
    ]

    if model.position_embedding_type == "learned_absolute":
        sequence_parallel_attrs.remove("reduce_scatter_embeddings")

    # Initialize dictionary to hold attributes -> list of modules
    if _sequence_parallel_attr_cache is None:
        _sequence_parallel_attr_cache = {}
    _sequence_parallel_attr_cache[model_id] = {attr: [] for attr in sequence_parallel_attrs}

    # Get the model
    model_modules = model

    # Recursive function to find all modules with our target attributes
    def find_modules_with_attrs(module):
        if exclude_modules is None or module not in exclude_modules:
            # Check if this module has any of our target attributes
            for attr in sequence_parallel_attrs:
                if hasattr(module, attr):
                    _sequence_parallel_attr_cache[model_id][attr].append(module)

            # Check all children modules recursively
            for child in module._modules.values():
                if child is not None:
                    find_modules_with_attrs(child)

    # Start the search from each major component
    find_modules_with_attrs(model_modules)


def set_model_to_sequence_parallel(model, set_to=False, exclude_modules=None):
    """
    Set sequence parallel attributes for the model.

    Args:
        set_to: Value to set for sequence_parallel attributes
        exclude_modules: Modules to exclude from changing sequence parallelism
    """
    global _sequence_parallel_attr_cache
    model_id = id(model)

    # Initialize cache if needed
    if _sequence_parallel_attr_cache is None or model_id not in _sequence_parallel_attr_cache:
        _init_sequence_parallel_cache(model, exclude_modules)

    model.config.sequence_parallel = set_to

    # Set all cached attributes to desired value
    for attr, modules in _sequence_parallel_attr_cache[model_id].items():
        for module in modules:
            setattr(module, attr, set_to)


# Initialize cache for modules
cuda_graph_attr_cache = None


def init_cuda_graph_cache(model):
    """
    Initialize the cache of modules for cuda graphs
    """
    global cuda_graph_attr_cache
    model_id = id(model)
    if cuda_graph_attr_cache is not None and model_id in cuda_graph_attr_cache:
        return  # Cache already initialized

    cuda_graph_attrs = ["cuda_graph_impl", "flash_decode", "cudagraph_manager"]

    # Special case handling for activation recomputation
    if model.config.recompute_granularity is not None:
        cuda_graph_attrs.append("recompute_granularity")

    # Initialize dictionary to hold attributes -> list of modules
    if cuda_graph_attr_cache is None:
        cuda_graph_attr_cache = {}

    cuda_graph_attr_cache[model_id] = {attr: [] for attr in cuda_graph_attrs}

    # Get the model
    model_modules = model

    # Recursive function to find all modules with our target attributes
    def find_modules_with_attrs(module):
        # Check if this module has any of our target attributes
        for attr in ["cuda_graph_impl", "flash_decode"]:
            if hasattr(module, attr) and isinstance(getattr(module, attr), bool):
                cuda_graph_attr_cache[model_id][attr].append(module)

            # Check for config variables
            if hasattr(module, "config"):
                if hasattr(module.config, attr):
                    cuda_graph_attr_cache[model_id][attr].append(module.config)

        # Specific caching for cuda graph managers
        if hasattr(module, "cudagraph_manager"):
            cuda_graph_attr_cache[model_id]["cudagraph_manager"].append(
                [module, module.cudagraph_manager]
            )

        # Specific caching for recompute granularity
        if hasattr(module, "recompute_granularity"):
            cuda_graph_attr_cache[model_id]["recompute_granularity"].append(
                [module, module.recompute_granularity]
            )

        # Check all children modules recursively
        for child in module._modules.values():
            if child is not None:
                find_modules_with_attrs(child)

    # Start the search from each major component
    find_modules_with_attrs(model_modules)


def toggle_cuda_graphs(model, set_to="none", reset_cuda_graphs=True):
    """
    Toggle CUDA graph-related attributes for the model and its modules.

    Args:
        set_to (str): Value to set for CUDA graph-related attributes.
        reset_cuda_graphs (bool): If True, remake the CUDA graph;
            if False, use cached CUDA graph managers.
    """
    global cuda_graph_attr_cache
    model_id = id(model)

    # Initialize cache if needed
    if cuda_graph_attr_cache is None or model_id not in cuda_graph_attr_cache:
        init_cuda_graph_cache(model)

    assert set_to in ["none", "local"], f"Invalid CUDA graph implementation: {set_to}"
    model.config.cuda_graph_impl = set_to

    # Collect all modules that have any of the CUDA graph attributes
    for attribute, modules in cuda_graph_attr_cache[model_id].items():
        if attribute == "cuda_graph_impl":
            for module in modules:
                setattr(module, attribute, set_to)
        elif attribute == "recompute_granularity":
            for module in modules:
                if set_to == "local":
                    # If we are turning on cuda graphs we need to turn of activation recomputation
                    setattr(module[0], attribute, None)
                else:
                    # If we are turning off cuda graphs we can set it to the cached value
                    setattr(module[0], attribute, module[1])
        # Cuda Graph manager case
        elif attribute == "cudagraph_manager":
            for module in modules:
                if set_to == "local":
                    if reset_cuda_graphs:
                        from megatron.core.transformer.cuda_graphs import CudaGraphManager

                        # If we are resetting cuda graphs we create a new cuda graph manager
                        setattr(module[0], attribute, CudaGraphManager(model.config))
                    else:
                        # If we are not resetting cuda graphs we set it to its cached cuda graph
                        setattr(module[0], attribute, module[1])
                else:
                    for module in modules:
                        # If we are deleting the cuda graph, we delete its attribute
                        if hasattr(module[0], "cudagraph_manager"):
                            delattr(module[0], "cudagraph_manager")

    from megatron.core.transformer.cuda_graphs import delete_cuda_graphs

    # if we are resetting cuda graphs we need to reset all the state
    if reset_cuda_graphs and set_to == "none":
        delete_cuda_graphs()


# ============================================================
# Per-module grad RMS and update RMS (for μP coord check)
# ============================================================

# Mapping from parameter name patterns to simplified module names
# (matching the --log-params naming convention)
_PARAM_NAME_TO_MODULE = [
    ('self_attention.linear_qkv.weight', 'attention::linear_qkv'),
    ('self_attention.linear_qkv.layer_norm_weight', 'input_layernorm'),
    ('self_attention.linear_proj.weight', 'attention::o_proj'),
    ('mlp.linear_fc1.weight', 'mlp::linear_fc1'),
    ('mlp.linear_fc1.layer_norm_weight', 'pre_mlp_layernorm'),
    ('mlp.linear_fc2.weight', 'mlp::linear_fc2'),
    ('input_layernorm.weight', 'input_layernorm'),
    ('pre_mlp_layernorm.weight', 'pre_mlp_layernorm'),
    ('embedding.word_embeddings.weight', 'embedding'),
    ('output_layer.weight', 'lm_head'),
]


def _classify_param(name: str) -> Optional[Tuple[str, Optional[int]]]:
    """Classify a parameter name into (module_name, layer_number).

    Returns:
        Tuple of (module_name, layer_number) or None if not recognized.
        layer_number is None for non-layer params (embedding, lm_head).
    """
    for suffix, module_name in _PARAM_NAME_TO_MODULE:
        if suffix in name:
            # Try to extract layer number from name like "decoder.layers.5.xxx"
            layer_num = None
            parts = name.split('.')
            for i, part in enumerate(parts):
                if part == 'layers' and i + 1 < len(parts):
                    try:
                        layer_num = int(parts[i + 1])
                    except ValueError:
                        pass
                    break
            return module_name, layer_num
    return None


def compute_per_module_grad_rms(
    model: list,
    log_params: Optional[List[str]] = None,
    per_layer: bool = True,
) -> Dict[str, float]:
    """Compute per-module gradient RMS from model named parameters.

    Args:
        model: List of model chunks (as used in Megatron training loop).
        log_params: List of module names to log (same as --log-params).
                    If None, log all recognized modules.
        per_layer: If True, also include per-layer entries like
                   ``_layer_05_attention::linear_qkv`` in the output,
                   consistent with param_rms / hidden-states-rms logging.

    Returns:
        Dictionary mapping module names to their gradient RMS values.
        Includes both aggregated (``attention::linear_qkv``) and
        per-layer (``_layer_05_attention::linear_qkv``) entries.
    """
    from collections import defaultdict
    grad_rms_sums = defaultdict(float)
    grad_rms_counts = defaultdict(int)
    # per-layer storage: (module_name, layer_num) -> rms
    layer_rms: Dict[Tuple[str, int], float] = {}

    for model_chunk in model:
        for name, param in model_chunk.named_parameters():
            if not param.requires_grad:
                continue
            grad = getattr(param, 'main_grad', None)
            if grad is None:
                grad = param.grad
            if grad is None:
                continue

            result = _classify_param(name)
            if result is None:
                continue
            module_name, layer_num = result

            if log_params is not None and not should_log_param(log_params, module_name):
                continue

            rms = torch.sqrt((grad.detach().float() ** 2).mean()).item()
            grad_rms_sums[module_name] += rms
            grad_rms_counts[module_name] += 1

            if per_layer and layer_num is not None:
                layer_rms[(module_name, layer_num)] = rms

    result_dict = {
        name: grad_rms_sums[name] / grad_rms_counts[name]
        for name in grad_rms_sums
        if grad_rms_counts[name] > 0
    }

    # Add per-layer entries: _layer_05_attention::linear_qkv
    if per_layer:
        for (module_name, layer_num), rms in layer_rms.items():
            result_dict[f"_layer_{layer_num:02d}_{module_name}"] = rms

    return result_dict


def snapshot_model_params(
    model: list,
    log_params: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Snapshot model parameters for later update RMS computation.

    Only snapshots parameters that match log_params to minimize memory overhead.
    Returns a dict mapping param name to a cloned copy of param data.
    """
    snapshot = {}
    for model_chunk in model:
        for name, param in model_chunk.named_parameters():
            if not param.requires_grad:
                continue
            result = _classify_param(name)
            if result is None:
                continue
            module_name, _ = result
            if log_params is not None and not should_log_param(log_params, module_name):
                continue
            snapshot[name] = param.data.detach().clone()
    return snapshot


def compute_per_module_update_rms(
    model: list,
    old_params: Dict[str, torch.Tensor],
    log_params: Optional[List[str]] = None,
    per_layer: bool = True,
) -> Dict[str, float]:
    """Compute per-module update RMS by comparing current params to snapshot.

    Args:
        model: List of model chunks.
        old_params: Snapshot from snapshot_model_params() before optimizer step.
        log_params: List of module names to log.
        per_layer: If True, also include per-layer entries like
                   ``_layer_05_attention::linear_qkv`` in the output,
                   consistent with param_rms / hidden-states-rms logging.

    Returns:
        Dictionary mapping module names to their update RMS values.
        Includes both aggregated (``attention::linear_qkv``) and
        per-layer (``_layer_05_attention::linear_qkv``) entries.
    """
    from collections import defaultdict
    update_rms_sums = defaultdict(float)
    update_rms_counts = defaultdict(int)
    # per-layer storage: (module_name, layer_num) -> rms
    layer_rms: Dict[Tuple[str, int], float] = {}

    for model_chunk in model:
        for name, param in model_chunk.named_parameters():
            if name not in old_params:
                continue
            result = _classify_param(name)
            if result is None:
                continue
            module_name, layer_num = result
            if log_params is not None and not should_log_param(log_params, module_name):
                continue

            update = param.data.detach().float() - old_params[name].float()
            rms = torch.sqrt((update ** 2).mean()).item()
            update_rms_sums[module_name] += rms
            update_rms_counts[module_name] += 1

            if per_layer and layer_num is not None:
                layer_rms[(module_name, layer_num)] = rms

    result_dict = {
        name: update_rms_sums[name] / update_rms_counts[name]
        for name in update_rms_sums
        if update_rms_counts[name] > 0
    }

    # Add per-layer entries: _layer_05_attention::linear_qkv
    if per_layer:
        for (module_name, layer_num), rms in layer_rms.items():
            result_dict[f"_layer_{layer_num:02d}_{module_name}"] = rms

    return result_dict


def is_layer_window_attention(
    window_size: Optional[Tuple[int, int]], window_attn_skip_freq: int | list, layer_number: int
) -> bool:
    # layer_number is 1-indexed
    if not window_size:
        return False
    if window_attn_skip_freq is None:
        return True
    if isinstance(window_attn_skip_freq, int):
        return layer_number % window_attn_skip_freq != 0
    if isinstance(window_attn_skip_freq, list):
        return bool(window_attn_skip_freq[layer_number - 1])

    raise ValueError(
        f"Invalid `window_attn_skip_freq`: {type(window_attn_skip_freq)}, "
        f"{window_attn_skip_freq}"
    )
