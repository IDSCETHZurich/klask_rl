"""Sys-ID Level 1 (2026-10-30): peg positions and goal flags from the rig play bags, for the throw segmentation.

Per bag one npz with
  board: (n, 9) header stamp (camera capture), status flags, left peg x y vx vy, right peg x y vx vy  (/board_state,
         camera tracker, image frame, metres; left = the robot)
  enc:   (m, 3) stamp, x, y of the robot's magnet (encoder FK): /left_player_encoder_state (stamped at each read) when
         the bag has it, else /left_player_magnet_position at its receive time
Runs on the host with a Python that has `rosbags` (conda env klaskrl):

    taskset -c 80-95 ~/miniconda3/envs/klaskrl/bin/python extract_pegs.py <out_dir> <bag_dir> [<bag_dir> ...]
"""
import os
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

# klask_interfaces/msg of the KLASK hardware (ROS) repository
MSGDIR = Path(os.environ.get("KLASK_INTERFACES_MSG", "klask_interfaces/msg"))


def typestore():
    ts = get_typestore(Stores.ROS2_HUMBLE)
    add = {}
    for name in ["ObjectState", "State", "StampedPolygon"]:
        add.update(get_types_from_msg((MSGDIR / f"{name}.msg").read_text(), f"klask_interfaces/msg/{name}"))
    ts.register(add)
    return ts


def extract(bag: Path, out: Path, ts):
    board, enc, mag = [], [], []
    with AnyReader([bag], default_typestore=ts) as r:
        topics = ("/board_state", "/left_player_encoder_state", "/left_player_magnet_position")
        conns = [c for c in r.connections if c.topic in topics]
        for c, t, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/board_state":
                st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                lp, rp = m.left_peg, m.right_peg
                board.append((st, int(m.status.data), lp.position.x, lp.position.y, lp.velocity.x, lp.velocity.y,
                              rp.position.x, rp.position.y, rp.velocity.x, rp.velocity.y))
            elif c.topic == "/left_player_encoder_state":
                st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                p = m.pose.pose.position
                enc.append((st, p.x, p.y))
            else:
                d = list(m.data)
                mag.append((t * 1e-9, d[0], d[1]))
    enc_src = "encoder_state" if len(enc) else "magnet_position"
    e = np.array(enc if len(enc) else mag, dtype=np.float64).reshape(-1, 3)
    b = np.array(board, dtype=np.float64).reshape(-1, 10)
    b = b[np.argsort(b[:, 0], kind="stable")]
    e = e[np.argsort(e[:, 0], kind="stable")]
    np.savez_compressed(out, board=b, enc=e, enc_src=enc_src)
    print(f"{bag.name}: board {len(b)}, robot magnet {len(e)} from {enc_src}", flush=True)


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = typestore()
    for b in sys.argv[2:]:
        bag = Path(b)
        out = out_dir / f"{bag.name}.npz"
        if out.exists():
            print(f"{bag.name}: exists", flush=True)
            continue
        extract(bag, out, ts)


if __name__ == "__main__":
    main()
