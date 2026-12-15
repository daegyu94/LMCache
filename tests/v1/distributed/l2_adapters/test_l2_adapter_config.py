# SPDX-License-Identifier: Apache-2.0
"""Tests for L2 adapter configuration."""

# Standard
from dataclasses import replace
import argparse
import json
import re

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdaptersConfig,
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.distributed.l2_adapters.fault_inject_l2_adapter import (
    FaultInjectL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor


def test_l2_adapter_help_example_is_valid() -> None:
    """The JSON example shown in ``--help`` parses as an adapter config."""
    parser = argparse.ArgumentParser()
    add_l2_adapters_args(parser)

    match = re.search(
        r"e\.g\.\s+'(?P<spec>\{.*?\})'",
        parser.format_help(),
        flags=re.DOTALL,
    )
    assert match is not None

    args = parser.parse_args(
        [
            "--l2-adapter",
            match.group("spec"),
        ]
    )
    config = parse_args_to_l2_adapters_config(args)

    assert len(config.adapters) == 1


def test_wrapped_adapter_can_require_a_hugepage_l1() -> None:
    """A wrapped adapter can require any one of the configured L1s to use hugepages."""

    class HugepageAdapterConfig(MockL2AdapterConfig):
        def validate_l1_hugepages(self, use_hugepages: bool) -> None:
            if not use_hugepages:
                raise ValueError("adapter requires a hugepage L1")

    inner = HugepageAdapterConfig(max_size_gb=1, mock_bandwidth_gb=1)
    wrapper = FaultInjectL2AdapterConfig(
        inner_config=inner, rate=0, seed=0, gap_indices=()
    )
    adapters = L2AdaptersConfig([wrapper])
    config = parse_args(["--l1-size-gb", "1", "--eviction-policy", "LRU"])
    with pytest.raises(ValueError, match="adapter requires a hugepage L1"):
        replace(config, l2_adapter_config=adapters)

    plain = config.l1_manager_config
    huge = replace(
        plain,
        tag="huge",
        memory_config=replace(
            plain.memory_config, use_lazy=False, shm_name="", use_hugepages=True
        ),
    )
    replace(config, l1_manager_configs=[plain, huge], l2_adapter_config=adapters)


def _parse_adapter_specs(*specs: dict[str, object]) -> L2AdaptersConfig:
    """Parse adapter specs the way the server command line does."""
    parser = argparse.ArgumentParser()
    add_l2_adapters_args(parser)
    argv = [arg for spec in specs for arg in ("--l2-adapter", json.dumps(spec))]
    return parse_args_to_l2_adapters_config(parser.parse_args(argv))


def test_backend_name_defaults_to_the_adapter_type() -> None:
    """Without the key, the reported identity stays the type name."""
    mock = {"type": "mock", "max_size_gb": 1, "mock_bandwidth_gb": 1}
    plain, named = _parse_adapter_specs(mock, {**mock, "backend_name": "a"}).adapters

    assert L2AdapterDescriptor(0, plain).backend_name == "mock"
    assert L2AdapterDescriptor(1, named).backend_name == "a"
    assert L2AdapterDescriptor(1, named).type_name == "mock"


@pytest.mark.parametrize("name", ["", "  ", 3, ["a"]])
def test_backend_name_must_be_a_non_empty_string(name: object) -> None:
    """A bad name fails at startup instead of reaching the coordinator."""
    with pytest.raises(ValueError, match="backend_name"):
        _parse_adapter_specs(
            {
                "type": "mock",
                "max_size_gb": 1,
                "mock_bandwidth_gb": 1,
                "backend_name": name,
            }
        )
