# Dell G15 5530 Hardware & Toolchain Baseline

- **Host OS**: Windows (MSVC host `x86_64-pc-windows-msvc`)
- **Rust Toolchain**: `rustc 1.98.1` / `cargo 1.98.1` (stable only)
- **GPU Observed (`nvidia-smi`)**:
  - Name: `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
  - Total VRAM: `6144 MiB` (`143 MiB` reserved, `~5770 MiB` free at idle; Darner-measured usable ceiling `5,233 MB`)
  - Max Memory Clock: `7001 MHz` (`14 Gbps` GDDR6)
  - Hard Governor Limit: `5,000 MB`
- **Compiler Env Note**: Global `CC=C:\Users\DELL\mingw64\bin\gcc.exe` and `CXX=C:\Users\DELL\mingw64\bin\g++.exe` are present in the user environment. Use `.\scripts\cargo-msvc.ps1` for all builds so Cargo invokes MSVC rather than MinGW.
