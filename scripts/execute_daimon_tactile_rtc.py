"""Run one complete chunk per call to the site-specific Daimon robot adapter."""

import argparse
from importlib import import_module
import logging

from openpi_client.daimon_rtc_execution import execute_chunk
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from openpi.models_pytorch.daimon_gripper_repair import GripperRepair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="module:factory returning the robot driver context manager")
    parser.add_argument("--repair-checkpoint", required=True)
    parser.add_argument("--mm-per-raw-unit", type=float, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rtc-every", type=int, default=10)
    parser.add_argument(
        "--repair-contact",
        choices=("any", "both"),
        default="any",
        help="Run the repair head when either (any) or both fingers predict contact on the current step.",
    )
    parser.add_argument("--chunks", type=int, default=1)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    logging.basicConfig(level=logging.INFO, force=True)
    repair = GripperRepair.load(args.repair_checkpoint, args.device)
    policy = WebsocketClientPolicy(args.host, args.port)
    module, factory = args.adapter.split(":")
    with getattr(import_module(module), factory)() as robot:
        for _ in range(args.chunks):
            execute_chunk(
                policy,
                robot,
                repair,
                mm_per_raw_unit=args.mm_per_raw_unit,
                rtc_every=args.rtc_every,
                contact_mode=args.repair_contact,
            )


if __name__ == "__main__":
    main()
