#!/usr/bin/env python3
"""Two extra speed tests: editing a file, and several users at once.

  bench_extra.py edit  OUT.json   four files, one small change each, the whole file written back
  bench_extra.py users OUT.json   4, 8 and 12 different requests started together

Speed is counted the same way as in eval_suite.py. The edit test also checks that
the requested change was made and that the rest of the file came back.
"""
import argparse
import concurrent.futures
import difflib
import json
import re
import statistics
import time

import httpx

from eval_suite import stream_chat

PY = '''"""Inventory service: in-memory stock with reservations."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta

log = logging.getLogger(__name__)

RESERVATION_TTL = timedelta(minutes=15)


class InventoryError(Exception):
    """Base class for inventory failures."""


class UnknownSku(InventoryError):
    pass


class OutOfStock(InventoryError):
    pass


@dataclass
class Reservation:
    order_id: str
    sku: str
    quantity: int
    expires_at: datetime


@dataclass
class Item:
    sku: str
    name: str
    on_hand: int
    reservations: dict[str, Reservation] = field(default_factory=dict)

    def available(self, now: datetime) -> int:
        held = sum(r.quantity for r in self.reservations.values() if r.expires_at > now)
        return self.on_hand - held


class Inventory:
    def __init__(self) -> None:
        self._items: dict[str, Item] = {}
        self._lock = threading.Lock()

    def add_item(self, sku: str, name: str, on_hand: int) -> None:
        if on_hand < 0:
            raise ValueError("on_hand must not be negative")
        with self._lock:
            self._items[sku] = Item(sku=sku, name=name, on_hand=on_hand)
        log.info("added %s (%s), %d on hand", sku, name, on_hand)

    def reserve(self, order_id: str, sku: str, quantity: int) -> Reservation:
        now = datetime.utcnow()
        with self._lock:
            item = self._get(sku)
            if item.available(now) < quantity:
                raise OutOfStock(f"{sku}: wanted {quantity}, have {item.available(now)}")
            reservation = Reservation(order_id, sku, quantity, now + RESERVATION_TTL)
            item.reservations[order_id] = reservation
        log.info("reserved %d of %s for %s", quantity, sku, order_id)
        return reservation

    def commit(self, order_id: str, sku: str) -> int:
        with self._lock:
            item = self._get(sku)
            reservation = item.reservations.pop(order_id, None)
            if reservation is None:
                raise InventoryError(f"{order_id} holds no reservation for {sku}")
            item.on_hand -= reservation.quantity
            return item.on_hand

    def release(self, order_id: str, sku: str) -> bool:
        with self._lock:
            return self._get(sku).reservations.pop(order_id, None) is not None

    def _get(self, sku: str) -> Item:
        try:
            return self._items[sku]
        except KeyError:
            raise UnknownSku(sku) from None
'''

YAML = '''services:
  web:
    image: registry.example.com/shop/web:2.14.0
    restart: unless-stopped
    ports:
      - "8080:8080"
    environment:
      DATABASE_URL: postgres://shop@db:5432/shop
      REDIS_URL: redis://cache:6379/0
      LOG_LEVEL: info
      SESSION_TTL_SECONDS: "3600"
    depends_on:
      db:
        condition: service_healthy
      cache:
        condition: service_started
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 15s
      timeout: 3s
      retries: 5
  worker:
    image: registry.example.com/shop/worker:2.14.0
    restart: unless-stopped
    command: ["python", "-m", "shop.worker", "--queues", "default,mail,reports"]
    environment:
      DATABASE_URL: postgres://shop@db:5432/shop
      REDIS_URL: redis://cache:6379/0
      LOG_LEVEL: info
      WORKER_CONCURRENCY: "4"
    depends_on:
      db:
        condition: service_healthy
      cache:
        condition: service_started
  db:
    image: postgres:16
    restart: unless-stopped
    environment:
      POSTGRES_USER: shop
      POSTGRES_DB: shop
      POSTGRES_HOST_AUTH_METHOD: trust
    volumes:
      - db-data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U shop"]
      interval: 10s
      timeout: 3s
      retries: 10
  cache:
    image: redis:7-alpine
    restart: unless-stopped
    command: ["redis-server", "--save", "", "--appendonly", "no"]
volumes:
  db-data:
'''

DOC = '''# Moving the office file server

This guide covers moving the shared office files from the old server to the new one. The move takes one evening. Nobody can save files while it runs, so tell everyone the date at least a week ahead.

## Before the move

1. Check that the new server has at least twice the space the files use today.
2. Make a full backup and restore three files from it to prove that it works.
3. Write down every folder that has special permissions, such as payroll and contracts.
4. Ask each team to close its files by 6 PM on the day of the move.

## The move

1. Set the old server to read-only so that nothing changes during the copy.
2. Copy the files with a tool that keeps dates and permissions.
3. Compare the number of files and the total size on both servers.
4. Point the office shortcut to the new server.
5. Open one file from each team's folder to check that it works.

## After the move

Keep the old server read-only for thirty days. If someone finds a missing file, copy it from there. Check the backup log every morning for the first week, because the first backups of a new server fail more often than later ones.

## If something goes wrong

Point the office shortcut back to the old server and make it writable again. Everyone can work as before within a few minutes. Write down what failed, fix it, and choose a new date. Do not try to repair the new server while people are waiting to work.
'''

JS = '''import { useEffect, useMemo, useState } from "react";
import { fetchOrders } from "../api/orders";
import { formatMoney } from "../lib/format";
import { Spinner } from "./Spinner";

const PAGE_SIZE = 25;

export function OrderTable({ customerId }) {
  const [orders, setOrders] = useState([]);
  const [status, setStatus] = useState("loading");
  const [page, setPage] = useState(0);
  const [query, setQuery] = useState("");

  useEffect(() => {
    let cancelled = false;
    setStatus("loading");
    fetchOrders(customerId)
      .then((rows) => {
        if (cancelled) return;
        setOrders(rows);
        setStatus("ready");
      })
      .catch(() => {
        if (!cancelled) setStatus("error");
      });
    return () => {
      cancelled = true;
    };
  }, [customerId]);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return orders;
    return orders.filter((o) => o.number.toLowerCase().includes(q) || o.city.toLowerCase().includes(q));
  }, [orders, query]);

  const pages = Math.max(1, Math.ceil(visible.length / PAGE_SIZE));
  const rows = visible.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);

  if (status === "loading") return <Spinner label="Loading orders" />;
  if (status === "error") return <p role="alert">Orders could not be loaded.</p>;

  return (
    <section>
      <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search orders" />
      <table>
        <thead>
          <tr>
            <th>Number</th>
            <th>City</th>
            <th>Total</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((o) => (
            <tr key={o.id}>
              <td>{o.number}</td>
              <td>{o.city}</td>
              <td>{formatMoney(o.total)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <button disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
      <button disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</button>
    </section>
  );
}
'''

# name, file, change, text that must be in the result
EDITS = [
    ("python", PY, "Change the reservation time from 15 minutes to 30 minutes, and make reserve() raise a ValueError "
                   "with the message \"quantity must be positive\" when quantity is below 1.",
     ["minutes=30", "quantity must be positive"]),
    ("yaml", YAML, "Update the web and worker images to 2.15.0 and set WORKER_CONCURRENCY to 8.",
     ["web:2.15.0", "worker:2.15.0", 'WORKER_CONCURRENCY: "8"']),
    ("document", DOC, "Change the old server's read-only period from thirty days to sixty days, and add a step 5 to "
                      "\"Before the move\": \"Print the emergency contact list.\"",
     ["sixty days", "Print the emergency contact list."]),
    ("react", JS, "Add a Date column after City that shows o.date, and change the page size to 50.",
     ["<th>Date</th>", "o.date", "PAGE_SIZE = 50"]),
]

USERS = [
    "Explain how a bicycle stays upright while it is moving, for a curious adult.",
    "Write a Python function that groups a list of dates by ISO week, with tests.",
    "A shop sells pens at 3 for $4 and notebooks at $2.50 each. Plan the cheapest way to buy 14 pens and 6 notebooks.",
    "Compare heat pumps and gas boilers for an older house in a cold climate.",
    "Write a Go HTTP middleware that limits each client to 10 requests a second.",
    "Describe the main causes of the 1929 stock market crash and how they interacted.",
    "Draft an onboarding plan for a new support engineer's first two weeks.",
    "Explain database isolation levels with one example of what can go wrong at each.",
    "Write a bash script that finds files larger than 1 GB and prints them sorted by size.",
    "Plan a five-day hiking trip for two beginners, with daily distances and a packing list.",
    "Prove that the square root of 3 is irrational, then explain the idea in plain words.",
    "Explain how vaccines train the immune system, including the role of memory cells.",
]


def edit(client, url, model, reps, seed):
    rows = []
    for rep in range(reps):
        for i, (name, text, change, wanted) in enumerate(EDITS):
            r = stream_chat(client, url, model, [{"role": "user", "content":
                            f"{change}\nReturn the complete file and nothing else.\n\n{text}"}],
                            max_tokens=4096, reasoning_effort="high", seed=seed + 10 * rep + i)
            out = re.sub(r"^```\w*\n|\n?```\s*$", "", r["content"].strip())
            kept = difflib.SequenceMatcher(None, text.splitlines(), out.splitlines(), autojunk=False).ratio()
            ok = all(w in out for w in wanted) and kept > 0.85
            rows.append({"name": name, "rep": rep, "tok": r["completion_tokens"], "ttft_ms": r["ttft_ms"],
                         "decode_tps": r["decode_tps"], "wall_s": r["wall_s"], "ok": ok, "kept": round(kept, 3)})
            print(f"  [edit {name} {rep}] tok={rows[-1]['tok']} decode={rows[-1]['decode_tps']} ok={ok} kept={kept:.3f}", flush=True)
    med = round(statistics.median(r["decode_tps"] for r in rows), 2)
    print(f"[edit] SUMMARY median={med} tok/s correct={sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)
    return {"median_tps": med, "correct": sum(r["ok"] for r in rows), "rows": rows}


def users(client, url, model, reps, seed):
    out = {}
    for n in (4, 8, 12):
        aggs, ttfts = [], []
        for rep in range(reps):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                rs = list(pool.map(lambda i: stream_chat(client, url, model, [{"role": "user", "content": USERS[i]}],
                                   max_tokens=512, reasoning_effort="high", seed=seed + 100 * rep + i), range(n)))
            aggs.append(round(sum(r["completion_tokens"] for r in rs) / (time.perf_counter() - t0), 1))
            ttfts += [r["ttft_ms"] for r in rs]
        out[n] = {"tok_s": aggs, "median_ttft_ms": statistics.median(ttfts), "max_ttft_ms": max(ttfts)}
        print(f"[users {n}] total tok/s {aggs}, first token median {out[n]['median_ttft_ms']:.0f} ms, max {max(ttfts):.0f} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["edit", "users"])
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="NemoChonk-Nano-95B")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=500)
    args = ap.parse_args()
    client = httpx.Client(limits=httpx.Limits(max_connections=32))
    result = {"edit": edit, "users": users}[args.mode](client, args.url, args.model, args.reps, args.seed)
    with open(args.out, "w") as f:
        json.dump({"mode": args.mode, "result": result}, f, indent=1)


if __name__ == "__main__":
    main()
