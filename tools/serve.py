#!/usr/bin/env python3
"""Run the Hibana server for NemoChonk Nano. start.sh calls this with Hibana's own Python.

It calls serve() directly because the `hibana serve` command turns on relaxed
acceptance of drafted tokens by default. This recipe always checks them exactly.
"""
import os

from hibana.api.server import serve

serve(
    host=os.environ.get("HOST", "127.0.0.1"),
    port=int(os.environ.get("PORT", "8000")),
    target="nemochonk",
    proposer="mtp",
    spec=int(os.environ["HIBANA_SPEC"]),
    state_strategy="snapshots",
    max_batch=int(os.environ.get("MAX_BATCH", "12")),
    max_context=int(os.environ.get("MAX_CONTEXT", "1048576")),
)
