Standalone Linux gfx1100 feasibility test only. Build with assertions enabled:
hipcc -std=c++20 -O2 --offload-arch=gfx1100 test.hip -o test && ./test

Delta 2026-12-17: 2 banks x 4 planes x 8 chunks; test RSS 344632 -> 817688 -> 344600 KiB. VmLck zero with hipHostRegister, not proof of unpinned memory. Unsplit D2D failed on second step. Split Default and D2D passed. No inference measured.

Before integration: validate dimensions and aliases per device. Keep main/MTP fixed initially. Associate banks by actual session ownership. Reserve before restore, admission, speculation and extension; fence both devices before trim and preserve retained history. Bound every snapshot/save/restore and direct transfer (conversation_copy.hpp), not just kv_copy. Replace throwing teardown with safe failure handling. Check registration count limits and pressure at scale. Require real slot isolation, context, quality and latency tests.
